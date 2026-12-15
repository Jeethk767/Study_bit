"""The labelled question set (JSONL, one question per line).

Relevance is labelled by (document, page), not by chunk: chunk IDs change whenever chunking
settings change, but pages don't, so the same dataset can compare any chunking or strategy.
"""

import json
from pathlib import Path

from pydantic import BaseModel, Field, model_validator


class RelevantPages(BaseModel):
    document: str = Field(description="The PDF's file name, e.g. '12. Ecosystem.pdf'")
    pages: list[int] = Field(min_length=1)


class EvalItem(BaseModel):
    id: str
    question: str
    answerable: bool
    relevant: list[RelevantPages] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    reference_answer: str | None = None

    @model_validator(mode="after")
    def _relevance_matches_answerability(self) -> "EvalItem":
        if self.answerable and not self.relevant:
            raise ValueError(f"{self.id}: an answerable question needs relevant pages")
        if not self.answerable and self.relevant:
            raise ValueError(f"{self.id}: an unanswerable question can't have relevant pages")
        return self

    @property
    def documents(self) -> set[str]:
        return {r.document for r in self.relevant}

    def relevant_pages(self) -> set[tuple[str, int]]:
        return {(r.document, page) for r in self.relevant for page in r.pages}


def load_dataset(path: Path) -> list[EvalItem]:
    items = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                items.append(EvalItem.model_validate(json.loads(line)))
            except Exception as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    ids = [i.id for i in items]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"Duplicate question ids: {sorted(duplicates)}")
    return items
