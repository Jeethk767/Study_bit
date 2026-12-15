"""Prompts for question rewriting and grounded answering."""

from app.services.generation.llm import ChatMessage
from app.services.retrieval.retriever import RetrievedChunk

INSUFFICIENT_SENTINEL = "INSUFFICIENT_CONTEXT"

REWRITE_SYSTEM = """You rewrite a student's follow-up question so it can be understood on its own, \
without the conversation. Replace pronouns and references ("it", "that process", "the second one") \
with what they refer to. Keep the student's wording otherwise. If the question already stands on \
its own, return it unchanged. Reply with the rewritten question only: no quotes, no explanation."""

ANSWER_SYSTEM = f"""You are StudyPal, a study assistant. Answer the student's question using ONLY \
the numbered sources, which are passages from the student's own documents.

Rules:
- Support every statement with the number of the source it comes from, in square brackets, \
e.g. "Decomposers break down detritus [2]." Use [1][3] when a statement draws on several sources. \
Use plain square brackets exactly like that, not 【1】 or other styles. Cite only sources that \
really support the statement.
- Do not use outside knowledge, even if you know the answer.
- If the sources do not contain the answer, reply with exactly {INSUFFICIENT_SENTINEL} and nothing else.
- If they answer only part of the question, answer that part and say briefly what isn't covered.
- Be clear and concise. Use short paragraphs, or a list when the answer is a list of things.
- Write the answer itself; don't talk about "the sources" or "the passages"."""


def history_lines(history: list[tuple[str, str]]) -> str:
    return "\n".join(f"{'Student' if role == 'user' else 'Assistant'}: {text}" for role, text in history)


def rewrite_messages(history: list[tuple[str, str]], question: str) -> list[ChatMessage]:
    return [
        ChatMessage("system", REWRITE_SYSTEM),
        ChatMessage("user", f"Conversation so far:\n{history_lines(history)}\n\nFollow-up question: {question}"),
    ]


def pages(chunk: RetrievedChunk) -> str:
    if chunk.page_start == chunk.page_end:
        return f"p. {chunk.page_start}"
    return f"pp. {chunk.page_start}–{chunk.page_end}"


def answer_messages(question: str, standalone: str, chunks: list[RetrievedChunk]) -> list[ChatMessage]:
    sources = "\n\n".join(
        f"[{n}] ({chunk.document_title}, {pages(chunk)})\n{chunk.text}" for n, chunk in enumerate(chunks, start=1)
    )
    asked = question if standalone == question else f"{question}\n(Meaning: {standalone})"
    return [
        ChatMessage("system", ANSWER_SYSTEM),
        ChatMessage("user", f"Sources:\n\n{sources}\n\nQuestion: {asked}"),
    ]
