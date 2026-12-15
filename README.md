# StudyPal

A multi-user study assistant: upload PDFs, then ask questions about them in a conversation.

This rebuilds the original Streamlit prototype (kept unchanged in [`legacy/`](legacy/)) as a
proper platform. **Done so far:** accounts, PDF uploads, conversations and chat history (phase 1),
real document processing: each PDF is split into page-numbered passages and embedded into
ChromaDB (phase 2), hybrid search over them (phase 3), cited answers from Groq that say so when
the documents don't cover a question (phase 4), an evaluation suite that measures all of it
(phase 5), and a Streamlit web app (phase 6).

| Layer | Technology |
|---|---|
| API | FastAPI, Pydantic v2 |
| Database | PostgreSQL 16, SQLAlchemy 2.x, Alembic |
| Auth | Argon2id password hashing, JWT bearer tokens |
| Background work | Ingestion worker on a PostgreSQL job queue |
| PDF parsing | PyMuPDF |
| Embeddings | Hugging Face `sentence-transformers/all-mpnet-base-v2` (PyTorch) |
| Vector store | ChromaDB |
| Search | Dense + BM25, Reciprocal Rank Fusion, cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`) |
| Answers | Groq (`openai/gpt-oss-120b`) via LangChain, with validated page citations |
| Frontend | Streamlit (talks to the API over HTTP only) |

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
    services/          business logic: auth, documents, conversations, chat
      ingestion/       parser (PDF → pages), chunker (pages → passages), embedder, pipeline
      retrieval/       BM25, rank fusion + MMR, reranker, retriever (the search strategies)
      generation/      Groq chat model, prompts, citation checking
      answer_service.py  rewrite → search → relevance check → answer → validate citations
      video_service.py   optional YouTube suggestions
    evaluation/        question set loader, metrics, LLM judge, runner (python -m app.evaluation)
    storage/           file storage interface + local-disk implementation
    vectorstore/       vector store interface + ChromaDB adapter
    api/               dependencies and routes
    worker/            ingestion worker (python -m app.worker)
  alembic/             migrations
  tests/               pytest suite (runs against real PostgreSQL)
  scripts/smoke_test.py   end-to-end check against a running server
frontend/
  app.py               Streamlit entry: login gate and navigation
  app_pages/           Chat, Library, Search, Log in
  studypal_ui/         API client, session handling, page views, display helpers
  tests/               page tests (Streamlit AppTest with a fake API)
data/                  sample PDFs (used for testing)
legacy/                the original prototype, untouched
eval/                  labelled question set, evaluation guide, saved reports
docker/chroma/         ChromaDB server image (same version as the backend's client)
docker-compose.yml     postgres + chroma + migrate + api + worker
```

## Running locally

You need Python 3.12+ and PostgreSQL 16 (or Docker for the database only).

**1. Configure.** Copy the template and fill it in:

```bash
cp .env.example .env
python -c "import secrets; print(secrets.token_urlsafe(48))"   # paste into JWT_SECRET_KEY
```

**2. Start the database and the vector store.** With Docker Desktop running:

```bash
docker compose up -d postgres chroma
docker compose ps          # wait until both say "healthy"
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

**4. Run the API and the worker** in two terminals. In *each* terminal, first go to `backend/`
and activate the virtual environment (`source .venv/bin/activate`, or `.venv\Scripts\activate`
on Windows); a new terminal tab doesn't inherit it.

```bash
uvicorn app.main:create_app --factory --port 8000          # terminal 1
python -m app.worker                                        # terminal 2
```

Add `--reload --reload-dir app` to the uvicorn command if you're editing code; `--reload-dir`
stops it restarting whenever files inside `.venv` change.

The worker's **first start downloads the embedding model** (about 420 MB) from Hugging Face
into your cache, and the API's **first search** downloads the reranker (about 90 MB) and loads
both models, so it takes a few seconds; later searches are fast. Keep `EMBEDDING_DEVICE=cpu` on a
Mac: PyTorch's Apple GPU backend (`mps`) depends on the macOS version and has crashed or returned
invalid scores in testing, while the CPU is reliable and fast enough for these small models.

**5. Run the web app** in a third terminal (any Python environment with the frontend's
requirements; the backend's `.venv` works after `pip install -r ../frontend/requirements.txt`):

```bash
cd frontend
streamlit run app.py          # opens http://localhost:8501
```

It talks to the API at `API_BASE_URL` (default `http://localhost:8000`). Create an account,
upload PDFs in **Library**, then ask about them in **Chat**; **Search** shows what each search
strategy finds.

The API's interactive docs are at http://localhost:8000 (redirects to `/api/docs`).

### Everything in Docker

```bash
cp .env.example .env    # fill in POSTGRES_PASSWORD, DATABASE_URL and JWT_SECRET_KEY
docker compose up --build
```

Compose starts Postgres and ChromaDB, runs the migrations once, then starts the API, the
worker and the web app (http://localhost:8501). They share one uploads volume; the embedding model is cached in a `models` volume.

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

Tests use a small stand-in embedder (`HashingEmbedder`), so they need no model download.
The ChromaDB integration tests run when a Chroma server is reachable (otherwise they're
skipped): start it with `docker compose up -d chroma`, then run `pytest` as above
(`CHROMA_TEST_PORT` overrides the default port 8001).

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
| GET | `/documents/{id}` | One document; poll this for `status`. Includes `chunk_count` once processed |
| GET | `/documents/{id}/chunks` | The passages it was split into, with page numbers (`limit`, `offset`) |
| DELETE | `/documents/{id}` | Delete the document, its file, chunks and vectors |
| POST | `/search` | Find the passages that best match a query (`query`, optional `document_ids`, `top_k`, `strategy`) |
| GET | `/conversations` | Your conversations, most recently active first |
| POST | `/conversations` | Start one (optional `title`, `document_ids`) |
| DELETE | `/conversations/{id}` | Delete it and its messages |
| POST | `/chat` | Ask a question: `message`, plus `conversation_id` to continue or `document_ids` to start new. Returns the cited answer and its `status` |
| GET | `/chat/history/{conversation_id}` | Messages, oldest first (`limit`, `offset`) |
| GET | `/chat/messages/{id}/videos` | YouTube suggestions for an answer (optional plugin; `enabled: false` when off) |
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

ChromaDB holds only each chunk's **embedding**, stored under the same UUID as the Postgres
chunk, plus the IDs needed for filtering (`owner_id`, `document_id`). It stores no text. The
two stores share keys rather than content, so nothing is duplicated without a reason, and
the vector index can always be rebuilt from Postgres. There is one Chroma collection per
embedding model, so changing models never mixes incompatible vectors.

Deleting a document removes its vectors first, then its database rows, then its file. A
failure at any step leaves nothing that points at missing data.

## Processing pipeline

An upload creates the document row and an ingestion job in the same transaction. The worker
claims jobs with `SELECT … FOR UPDATE SKIP LOCKED` (so several workers can run safely), sets
the document to `processing`, and runs the pipeline:

1. **Parse** (PyMuPDF): text page by page. Running headers, footers and page numbers that
   repeat at the top or bottom of many pages are removed; sentences that layout split across
   blocks or pages are re-joined. A PDF with no text layer (scanned) fails with a clear message.
2. **Chunk**: passages of up to `CHUNK_SIZE_TOKENS` (300) tokens, measured with the embedding
   model's own tokenizer so nothing is cut off when embedded, overlapping by
   `CHUNK_OVERLAP_TOKENS` (50). Each chunk records the pages it spans.
3. **Embed** with `all-mpnet-base-v2` and write the vectors to ChromaDB.
4. **Save** the chunks to Postgres and mark the document `completed`, recording the model and
   chunking settings used, and how many pages had no text.

Failures are retried with exponential backoff before the document is marked `failed`;
jobs abandoned by a crashed worker are picked up again after `INGESTION_JOB_TIMEOUT_SECONDS`.
Re-processing a document replaces its chunks and vectors rather than adding duplicates.

PyMuPDF is AGPL-licensed: fine for personal and open-source use. For a closed commercial
product, swap the parser for another `PdfParser` implementation (e.g. pypdf).

## Search

`POST /api/search` runs one of five strategies (default `hybrid_rerank`, or pass `strategy`):

| Strategy | What it does |
|---|---|
| `dense` | Embedding similarity in ChromaDB: finds passages with the same meaning in different words |
| `dense_mmr` | Dense, diversified with Maximal Marginal Relevance (the original prototype's behaviour) |
| `bm25` | Keyword search (Okapi BM25 with stemming) over chunk text in Postgres: catches exact terms, names and numbers |
| `hybrid` | Dense and BM25 combined with Reciprocal Rank Fusion, `1 / (60 + rank)` summed over both lists |
| `hybrid_rerank` | Hybrid, then the top 20 re-ordered by a cross-encoder that reads the query and passage together |

If the reranker misbehaves on your machine, run `python scripts/check_models.py` from `backend/`:
it tests the embedder and the reranker in several configurations and reports which give valid
scores. On macOS 14 with PyTorch 2.15 the PyTorch reranker returned NaN and crashed, while the
same model on ONNX Runtime works: set `RERANKER_BACKEND=onnx`. If the reranker ever fails,
search falls back to the `hybrid` order (and reports `strategy: hybrid`) rather than erroring.

Every result shows its position at each stage (`dense_rank`, `bm25_rank`, `fused_rank`,
`rerank_score`) and the response includes per-stage timings, so you can see what each step
contributed. Searches only ever cover the caller's own processed documents: the owner filter
is applied inside ChromaDB and again when passages are loaded from Postgres, and vectors
without a matching chunk row are ignored.

## Answers

`POST /api/chat` answers from your documents only:

1. **Rewrite** a follow-up ("which organisms are part of it?") into a standalone question using
   the conversation so far, so search knows what "it" means.
2. **Search** the conversation's documents (all your documents if none are attached) with the
   default `hybrid_rerank` strategy, taking the top `ANSWER_TOP_K` passages.
3. **Relevance check:** if the best passage's reranker score is below `ANSWER_MIN_RELEVANCE`,
   reply that the documents don't cover it, without calling the model at all.
4. **Generate** with Groq. The model sees numbered passages with their titles and pages and must
   cite every statement as `[n]`, or reply `INSUFFICIENT_CONTEXT` if the passages don't contain
   the answer.
5. **Validate citations:** markers that don't match a passage (a model can invent `[7]` when
   given five) are removed. Each remaining one is stored with its document title and pages.

Every assistant message has a `status`: `answered`, or `insufficient_context` when the
documents don't contain the answer. Citations keep the document title and pages even if the
document is later deleted. Each answer also stores the model, token usage, latency and a
retrieval trace (every passage considered, with its rank at each stage) for debugging and for
the evaluation phase.

Without `GROQ_API_KEY`, everything else works and chat returns 503 explaining what's missing.

**YouTube suggestions** (optional, `YOUTUBE_ENABLED=true` plus `YOUTUBE_API_KEY`): uses the
official YouTube Data API with the answer's standalone question. The prototype's scraper
library is unmaintained, so it was dropped. Suggestions are fetched separately from the answer,
so they can never slow it down, and stored per answer to save API quota.

## Evaluation

`python -m app.evaluation` (from `backend/`) scores StudyPal on a labelled set of 68 questions
about the sample chapters (58 answerable, 10 not): Hit@K, Recall@K and MRR for every search
strategy, the best relevance threshold, and answer faithfulness (LLM judge), citation accuracy
and refusals. See [`eval/README.md`](eval/README.md).

### Results (December 2026)

Embeddings `all-mpnet-base-v2`, reranker `ms-marco-MiniLM-L-6-v2` (ONNX Runtime), 300-token
chunks, answers by `openai/gpt-oss-120b`, judged by `qwen/qwen3.8-27b`.

**Retrieval** (58 answerable questions):

| Strategy | Hit@1 | Hit@3 | MRR |
|---|---|---|---|
| `dense` (embeddings only) | 74.1% | 94.8% | 0.846 |
| `dense_mmr` (the original prototype) | 74.1% | 86.2% | 0.813 |
| `bm25` (keywords only) | 87.9% | 100.0% | 0.937 |
| `hybrid` (dense + BM25, RRF) | **89.7%** | **100.0%** | **0.945** |
| `hybrid_rerank` (+ cross-encoder) | **89.7%** | 98.3% | 0.941 |

Fusing keyword and embedding search puts the right page first for 89.7% of questions, against
74.1% for embeddings alone (the prototype's approach ranks lowest overall). On this set the
cross-encoder doesn't improve ranking further; its value is a calibrated relevance score.

**Answers and refusals:**

| Metric | Result |
|---|---|
| Faithfulness: claims supported by the cited passages | 89.0% (45 answers judged) |
| Citation accuracy: citations pointing at a correct page | 93.0% |
| Answers without any citation | 0 |
| Unanswerable questions refused | 100% (10 of 10) |
| Answerable questions wrongly refused | 4.3% |

The relevance threshold was tuned from these runs: the initial guess (0.05) wrongly refused 12%
of answerable questions; 0.005 refuses every unanswerable question while wrongly refusing 3.4%.

**Caveats.** The set is small (68 questions, two chapters), so differences of a few points can
be noise. Factual textbook questions share many terms with the text, which favours keyword
search. Faithfulness is judged by an LLM, which can itself be wrong. 11 of the 68 answers hit the
Groq free tier's daily request limit, so the answer metrics cover 57 questions (the retrieval
metrics cover all 58 answerable ones). Full report: `eval/results/`.

## Web app

A Streamlit app (`frontend/`) with three pages:

- **Chat:** conversations in the sidebar; pick which documents a new conversation covers (or
  all); answers show numbered sources you can expand to read the cited passage and its pages; a
  clear notice when the documents don't cover a question; optional related videos.
- **Library:** upload PDFs; status updates live while they're processed; view a document's
  passages; delete with confirmation.
- **Search:** run any of the five strategies and see each result's rank at every stage.

It holds no data itself: everything goes through the API with the user's token, kept in the
Streamlit session (an expired token returns the user to the login page). Its tests run the real
pages with Streamlit's AppTest against a fake API (`cd frontend && pytest`), and the backend
suite drives the frontend's API client against the real API.

## Roadmap

1. ~~Backend, database, auth, uploads, conversations~~
2. ~~Ingestion: page-aware parsing, token-aware chunking, embeddings into ChromaDB~~
3. ~~Retrieval: dense + BM25, Reciprocal Rank Fusion, cross-encoder reranking~~
4. ~~Answers: Groq generation with page citations and insufficient-context handling; optional YouTube plugin~~
5. ~~Evaluation: Recall@K, MRR, faithfulness~~
6. ~~Streamlit frontend~~
