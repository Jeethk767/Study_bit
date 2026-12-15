"""Chat model interface, with Groq (through LangChain) as the implementation.

Everything else talks to the `ChatModel` protocol, so tests use a scripted fake and another
provider could be swapped in by adding one class here.
"""

import logging
import re
from dataclasses import dataclass
from typing import Literal, Protocol

from app.core.config import Settings

logger = logging.getLogger(__name__)

Role = Literal["system", "user", "assistant"]


class LLMError(Exception):
    """The model provider failed (unreachable, rate-limited, bad key, ...)."""


@dataclass(frozen=True)
class ChatMessage:
    role: Role
    content: str


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class ChatModel(Protocol):
    @property
    def model_name(self) -> str: ...

    def complete(self, messages: list[ChatMessage], *, max_tokens: int | None = None) -> LLMResponse: ...


class GroqChatModel:
    """Groq's hosted models via `langchain-groq`'s ChatGroq."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 1500,
        timeout: float = 60.0,
        max_retries: int = 2,
    ):
        from langchain_groq import ChatGroq

        self._model_name = model
        options: dict = {}
        if model.startswith("openai/gpt-oss"):
            # Reasoning models spend output tokens thinking before they answer; keep that short
            # so the answer isn't starved of tokens and responses stay fast.
            options["reasoning_effort"] = "low"
        self._client = ChatGroq(
            api_key=api_key,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            max_retries=max_retries,  # retries rate limits and server errors with backoff
            **options,
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    def complete(self, messages: list[ChatMessage], *, max_tokens: int | None = None) -> LLMResponse:
        client = self._client.bind(max_tokens=max_tokens) if max_tokens else self._client
        try:
            reply = client.invoke([(m.role, m.content) for m in messages])
        except Exception as exc:  # groq SDK errors: auth, rate limit, timeout, connection
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc
        usage = getattr(reply, "usage_metadata", None) or {}
        text = reply.content if isinstance(reply.content, str) else str(reply.content)
        return LLMResponse(
            text=text,
            model=self._model_name,
            prompt_tokens=usage.get("input_tokens"),
            completion_tokens=usage.get("output_tokens"),
        )


class ExtractiveChatModel:
    """FOR TESTS AND OFFLINE DEVELOPMENT ONLY: no network, no real language model.

    Answers by quoting the opening of the source that shares the most words with the question,
    with its citation marker; replies INSUFFICIENT_CONTEXT when no source shares any. Question
    rewriting returns the question unchanged. Lets the whole answer pipeline run without Groq.
    """

    _SOURCE = re.compile(r"\[(\d+)\] \([^\n]*\)\n(.*?)(?=\n\n\[\d+\] \(|\n\nQuestion: )", re.S)

    @property
    def model_name(self) -> str:
        return "extractive-stand-in"

    def complete(self, messages: list[ChatMessage], *, max_tokens: int | None = None) -> LLMResponse:
        from app.services.retrieval.bm25 import analyze

        prompt = messages[-1].content
        if "Question: " not in prompt:  # question rewriting
            question = prompt.rsplit("Follow-up question: ", 1)[-1]
            return LLMResponse(question.strip(), self.model_name)
        question = prompt.rsplit("Question: ", 1)[1]
        terms = set(analyze(question))
        best, best_overlap = None, 0
        for number, text in self._SOURCE.findall(prompt):
            overlap = len(terms & set(analyze(text)))
            if overlap > best_overlap:
                best, best_overlap = (number, text), overlap
        if best is None:
            return LLMResponse("INSUFFICIENT_CONTEXT", self.model_name)
        sentences = re.split(r"(?<=[.!?])\s+", best[1].strip())
        return LLMResponse(f"{' '.join(sentences[:2])} [{best[0]}]", self.model_name)


def build_chat_models(settings: Settings) -> tuple[ChatModel | None, ChatModel | None]:
    """(answer model, question-rewriting model). None when no GROQ_API_KEY is set: the API
    still runs, and chat explains that answer generation isn't configured."""
    if settings.llm_provider == "extractive":
        logger.warning("Using the extractive stand-in model: for tests/offline development only")
        model = ExtractiveChatModel()
        return model, model
    if settings.groq_api_key is None:
        logger.warning("GROQ_API_KEY is not set: chat answers are disabled")
        return None, None
    common = {
        "api_key": settings.groq_api_key.get_secret_value(),
        "temperature": settings.llm_temperature,
        "timeout": settings.llm_timeout_seconds,
        "max_retries": settings.llm_max_retries,
    }
    answer = GroqChatModel(model=settings.llm_model, max_tokens=settings.llm_max_tokens, **common)
    rewrite_name = settings.llm_rewrite_model or settings.llm_model
    rewrite = (
        answer if rewrite_name == settings.llm_model else GroqChatModel(model=rewrite_name, max_tokens=300, **common)
    )
    return answer, rewrite
