"""Check that the embedding model and the reranker produce sane numbers on this machine.

    python scripts/check_models.py

Prints library versions, then runs the embedder and several reranker configurations on a
question with one relevant and one irrelevant passage. A healthy setup gives finite numbers,
with the relevant passage scoring clearly higher.
"""

import math
import platform
import sys
import warnings

warnings.filterwarnings("ignore")

import sentence_transformers  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402

EMBEDDER = "sentence-transformers/all-mpnet-base-v2"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
QUESTION = "what does the detritus food chain begin with"
RELEVANT = "The detritus food chain (DFC) begins with dead organic matter. It is made up of decomposers."
IRRELEVANT = "The human heart has four chambers."


def verdict(scores: list[float]) -> str:
    if not all(math.isfinite(s) for s in scores):
        return "BROKEN (NaN/inf)"
    return "ok" if scores[0] > scores[1] else "WRONG ORDER"


def main() -> None:
    print(f"python {sys.version.split()[0]} | {platform.platform()}")
    print(
        f"torch {torch.__version__} | transformers {transformers.__version__} | "
        f"sentence-transformers {sentence_transformers.__version__}\n"
    )

    from sentence_transformers import CrossEncoder, SentenceTransformer

    print("Embedder (cpu):")
    try:
        model = SentenceTransformer(EMBEDDER, device="cpu")
        q, rel, irr = model.encode([QUESTION, RELEVANT, IRRELEVANT], normalize_embeddings=True)
        sims = [float(q @ rel), float(q @ irr)]
        print(f"  similarities {sims[0]:.3f} vs {sims[1]:.3f}  → {verdict(sims)}")
    except Exception as exc:
        print(f"  FAILED: {type(exc).__name__}: {exc}")

    variants = {
        "default, batch of 2": ({}, True),
        "default, one pair at a time": ({}, False),
        "eager attention, batch of 2": ({"attn_implementation": "eager"}, True),
        "float32 + eager attention, batch of 2": (
            {"attn_implementation": "eager", "dtype": torch.float32},
            True,
        ),
    }
    pairs = [(QUESTION, RELEVANT), (QUESTION, IRRELEVANT)]
    print("\nReranker (cpu), raw logits:")
    for name, (model_kwargs, batched) in variants.items():
        try:
            reranker = CrossEncoder(RERANKER, device="cpu", model_kwargs=model_kwargs)
            identity = torch.nn.Identity()
            if batched:
                scores = [float(x) for x in reranker.predict(pairs, activation_fn=identity)]
            else:
                scores = [float(reranker.predict([p], activation_fn=identity)[0]) for p in pairs]
            print(f"  {name:40s} {scores[0]:8.3f} {scores[1]:8.3f}  → {verdict(scores)}")
        except Exception as exc:
            print(f"  {name:40s} FAILED: {type(exc).__name__}: {str(exc)[:120]}")


if __name__ == "__main__":
    main()
