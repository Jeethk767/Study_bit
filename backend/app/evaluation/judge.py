"""Faithfulness: is every statement in an answer supported by the passages it was given?

An LLM judge splits the answer into atomic claims and marks each one supported or not by the
passages. Faithfulness = supported claims / all claims. Use a different model from the one
that wrote the answers where possible, so the judge isn't grading its own work.
"""

import json
import re
from dataclasses import dataclass, field

from app.services.generation.llm import ChatMessage, ChatModel, LLMError

JUDGE_SYSTEM = """You check whether an answer is supported by the source passages it was given.

Split the ANSWER into short, atomic factual claims (ignore citation markers like [1] and \
phrases such as "the text says"). For each claim decide whether the SOURCES state it or \
directly imply it. Do not use outside knowledge: a claim that is true in general but not in \
the sources is unsupported.

Reply with JSON only, no other text:
{"claims": [{"claim": "...", "supported": true}, ...]}"""


@dataclass
class Judgement:
    claims: list[dict] = field(default_factory=list)
    error: str | None = None

    @property
    def score(self) -> float | None:
        if self.error or not self.claims:
            return None
        return sum(1 for c in self.claims if c.get("supported") is True) / len(self.claims)


def parse_judgement(text: str) -> Judgement:
    # Reasoning models (e.g. Qwen) may think aloud in <think>…</think> first; that text can
    # contain braces that aren't the answer, so drop it before looking for the JSON.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    text = re.sub(r"^.*</think>", "", text, flags=re.S | re.I)  # an unclosed opening tag was cut off
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return Judgement(error="judge returned no JSON")
    try:
        data = json.loads(match.group(0))
        claims = [
            {"claim": str(c.get("claim", "")), "supported": c.get("supported") is True}
            for c in data.get("claims", [])
            if isinstance(c, dict)
        ]
    except (json.JSONDecodeError, AttributeError) as exc:
        return Judgement(error=f"unreadable judge JSON: {exc}")
    return Judgement(claims=claims)


class FaithfulnessJudge:
    def __init__(self, model: ChatModel):
        self.model = model

    def judge(self, question: str, answer: str, passages: list[str]) -> Judgement:
        sources = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(passages, start=1))
        prompt = f"SOURCES:\n\n{sources}\n\nQUESTION: {question}\n\nANSWER: {answer}"
        try:
            reply = self.model.complete([ChatMessage("system", JUDGE_SYSTEM), ChatMessage("user", prompt)])
        except LLMError as exc:
            return Judgement(error=f"judge call failed: {exc}")
        return parse_judgement(reply.text)
