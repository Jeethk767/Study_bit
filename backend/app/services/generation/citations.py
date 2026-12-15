"""Checking the citation markers in a generated answer."""

import re

# [1]  [1, 3]  [1,2,3]  (also tolerates "[1; 3]")
_MARKER_GROUP = re.compile(r"\[(\s*\d+\s*(?:[,;]\s*\d+\s*)*)\]")


# Some models (OpenAI's gpt-oss among them) cite with full-width lenticular brackets, often
# with a suffix: 【1】, 【1, 2】, 【1†source】. Rewrite those as [1] / [1, 2] first.
_WIDE_MARKER = re.compile(r"[【［]\s*(\d+(?:\s*[,;]\s*\d+)*)\s*(?:†[^】］]*)?[】］]")
_DAGGER_SUFFIX = re.compile(r"\[(\s*\d+(?:\s*[,;]\s*\d+)*)\s*†[^\]]*\]")


def normalize_markers(text: str) -> str:
    text = _WIDE_MARKER.sub(lambda m: f"[{m.group(1)}]", text)
    return _DAGGER_SUFFIX.sub(lambda m: f"[{m.group(1)}]", text)


def validate_citations(text: str, source_count: int) -> tuple[str, list[int]]:
    """Keep only markers that point at a real source (1..source_count).

    Returns the answer with invalid markers removed, and the sorted source numbers it cites.
    A model can invent "[7]" when only five sources were given; that must never turn into a
    citation of something the student can't check.
    """
    used: set[int] = set()

    def keep_valid(match: re.Match[str]) -> str:
        numbers = [int(n) for n in re.split(r"[,;]", match.group(1))]
        valid = [n for n in dict.fromkeys(numbers) if 1 <= n <= source_count]
        used.update(valid)
        return "".join(f"[{n}]" for n in valid)

    cleaned = _MARKER_GROUP.sub(keep_valid, normalize_markers(text))
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)  # space left where a marker was removed
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return cleaned, sorted(used)
