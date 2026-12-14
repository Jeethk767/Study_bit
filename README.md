# StudyPal

A multi-user study assistant: upload PDFs, then ask questions about them in a conversation.

This branch (`platform-v2`) is rebuilding the original Streamlit prototype (kept unchanged in
[`legacy/`](legacy/)) as a proper platform. **Current phase: backend and database.** The API
handles accounts, PDF uploads, background processing, conversations and chat history.
Document search and Groq answers come next; until then, chat replies with a placeholder.

| Layer | Technology |
|---|---|
| API | FastAPI, Pydantic v2 |
| Database | PostgreSQL 16, SQLAlchemy 2.x, Alembic |
| Auth | Argon2id password hashing, JWT bearer tokens |
| Background work | Ingestion worker on a PostgreSQL job queue |
| Vector store | ChromaDB (next phase) |
| Frontend | Streamlit (later phase) |

## Project layout

```
backend/
  app/
    main.py            app factory: wires config, database, storage, routes
    core/              settings, security (hashing + JWT), errors, middleware, logging
    db/                declarative base, engine and session factory
    models/            SQLAlchemy models: users, documents, chunks, ingestion jobs, conversations, messages
    schemas/           Pydantic request/response models
    repositories/      database queries; every user-owned lookup filters by owner
    services/          business logic: auth, documents, conversations, chat, answer + ingestion seams
    storage/           file storage interface + local-disk implementation
    vectorstore/       vector store interface (Chroma adapter arrives with retrieval)
    api/               dependencies and routes
    worker/            ingestion worker (python -m app.worker)
  alembic/             migrations
  tests/               pytest suite (runs against real PostgreSQL)
  scripts/smoke_test.py   end-to-end check against a running server
data/                  sample PDFs (used for testing)
legacy/                the original prototype, untouched
docker-compose.yml     postgres + migrate + api + worker
```

## Running locally

You need Python 3.12+ and PostgreSQL 16 (or Docker for the database only).

**1. Configure.** Copy the template and fill it in:

```bash
cp .env.example .env
python -c "import secrets; print(secrets.token_urlsafe(48))"   # paste into JWT_SECRET_KEY
```

**2. Create the database.** Either start just Postgres from the compose file:

```bash
docker compose up -d postgres
```

or create it in an existing PostgreSQL install (match the values in your `.env`):

```bash
psql -U postgres -c "CREATE ROLE studypal LOGIN PASSWORD 'choose-a-password';"
psql -U postgres -c "CREATE DATABASE studypal OWNER studypal;"
```

**3. Install and migrate.**

```bash
cd backend
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
alembic upgrade head
```

**4. Run the API and the worker** (two terminals, both in `backend/`):

```bash
uvicorn app.main:create_app --factory --reload --port 8000
python -m app.worker
```

Open http://localhost:8000/api/docs. Register, then click **Authorize** and log in with
your email as the username to try every endpoint from the browser.

### Everything in Docker

```bash
cp .env.example .env    # fill in POSTGRES_PASSWORD, DATABASE_URL and JWT_SECRET_KEY
docker compose up --build
```

Compose starts Postgres, runs the migrations once, then starts the API and the worker.
They share one uploads volume.

## Migrations

```bash
cd backend
alembic upgrade head                              # apply all migrations
alembic downgrade -1                              # undo the last one
alembic current                                   # show the database's revision
alembic revision --autogenerate -m "add x"        # after changing models; review the file before committing
alembic check                                     # fails if models and migrations disagree
```

Migrations read `DATABASE_URL` from the environment or `.env`; nothing is stored in `alembic.ini`.

## Tests

The suite runs against a real PostgreSQL database, which it wipes and rebuilds through the
migrations. Point it at a database used for nothing else:

```bash
createdb -U postgres -O studypal studypal_test
cd backend
TEST_DATABASE_URL=postgresql+psycopg://studypal:choose-a-password@localhost:5432/studypal_test pytest
```

The tests cover:
- the auth flow and token tampering
- upload validation (type, size, damaged, encrypted and duplicate files)
- the worker's success, retry, failure and crash-recovery paths
- deletion
- conversation and chat behaviour
- cross-user isolation
- migrations: upgrade, downgrade and no drift between models and migrations

With the API and worker running, the end-to-end check exercises every endpoint over HTTP:

```bash
python scripts/smoke_test.py --pdf "../data/class_12/biology/6. Evolution.pdf"
```

## API

All routes are under `/api`. Every one except register, login and health needs
`Authorization: Bearer <token>`.

| Method | Path | Purpose |
|---|---|---|
| POST | `/auth/register` | Create an account (JSON: `email`, `password`, optional `full_name`) |
| POST | `/auth/login` | Get a token (form fields: `username` = email, `password`) |
| GET | `/auth/me` | The current user |
| POST | `/documents/upload` | Upload a PDF (multipart `file`, optional `title`). Returns **202** with status `pending` |
| GET | `/documents` | Your documents, newest first (`?status=`, `limit`, `offset`) |
| GET | `/documents/{id}` | One document; poll this for `status` |
| DELETE | `/documents/{id}` | Delete the document, its file, chunks and vectors |
| GET | `/conversations` | Your conversations, most recently active first |
| POST | `/conversations` | Start one (optional `title`, `document_ids`) |
| DELETE | `/conversations/{id}` | Delete it and its messages |
| POST | `/chat` | Ask a question: `message`, plus `conversation_id` to continue or `document_ids` to start new |
| GET | `/chat/history/{conversation_id}` | Messages, oldest first (`limit`, `offset`) |
| GET | `/health`, `/health/ready` | Liveness; readiness of database, storage and vector store |

Errors always look like `{"error": {"code": "...", "message": "...", "details": ...}}`.
Another user's document or conversation returns **404**, never 403, so an ID reveals nothing.

### Upload rules

- **File type:** a `.pdf` name and a real PDF signature (`%PDF-`). The content-type header alone isn't trusted.
- **Size:** at most `MAX_UPLOAD_SIZE_MB` (25 by default). Oversized requests are refused before the body is read.
- **Contents:** no damaged, empty or password-protected PDFs, and at most `MAX_PDF_PAGES` pages.
- **Duplicates:** uploading the same file twice returns **409** with the existing document's ID.
- **Storage:** files are saved as `<user_id>/<document_id>.pdf`. The uploaded filename is kept only as metadata.

## How PostgreSQL and ChromaDB split the data

PostgreSQL is the system of record: users, documents, processing state, conversations,
messages, and the **text of every chunk with its page numbers**. That text is what keyword
(BM25) search and citations will read.

ChromaDB will hold only each chunk's **embedding**, stored under the same UUID as the
Postgres chunk, plus the IDs needed for filtering (`user_id`, `document_id`). It stores no
text. The two stores share keys rather than content, so nothing is duplicated without a
reason, and the vector index can always be rebuilt from Postgres.

Deleting a document removes its vectors first, then its database rows, then its file. A
failure at any step leaves nothing that points at missing data.

## Processing pipeline

An upload creates the document row and an ingestion job in the same transaction. The worker:
1. claims jobs with `SELECT … FOR UPDATE SKIP LOCKED`, so several workers can run safely;
2. sets the document to `processing` and runs the pipeline;
3. records `completed`, or retries with exponential backoff before marking it `failed`.

Jobs abandoned by a crashed worker are picked up again after `INGESTION_JOB_TIMEOUT_SECONDS`.

In this phase the pipeline only re-verifies the stored PDF. The retrieval phase replaces it
with parse → chunk → embed, without changing the API or the worker.

## Roadmap

1. ~~Backend, database, auth, uploads, conversations~~ (this branch)
2. Ingestion: page-aware parsing, token-aware chunking, embeddings into ChromaDB
3. Retrieval: dense + BM25, Reciprocal Rank Fusion, cross-encoder reranking
4. Answers: Groq generation with page citations and insufficient-context handling; optional YouTube plugin
5. Evaluation: Recall@K, MRR, faithfulness
6. Streamlit frontend
