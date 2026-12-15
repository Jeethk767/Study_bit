"""Check that the embedding model and the reranker produce sane numbers on this machine.

    python scripts/check_models.py

Prints library versions, then runs the embedder and several reranker configurations on a
question with one relevant and one irrelevant passage. Each configuration runs in its own
process, so one that crashes (e.g. "bus error") can't stop the others from being tested.
A healthy configuration gives finite numbers, with the relevant passage scoring higher.
"""

import json
import math
import platform
import subprocess
import sys

EMBEDDER = "sentence-transformers/all-mpnet-base-v2"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
QUESTION = "what does the detritus food chain begin with"
RELEVANT = "The detritus food chain (DFC) begins with dead organic matter. It is made up of decomposers."
IRRELEVANT = "The human heart has four chambers."

CHECKS = {
    "embedder (torch, cpu)": "embedder",
    "reranker torch, batch of 2": "torch_batch",
    "reranker torch, one pair at a time": "torch_single",
    "reranker torch, eager attention": "torch_eager",
    "reranker ONNX Runtime (RERANKER_BACKEND=onnx)": "onnx",
}


def run_check(kind: str) -> list[float]:
    """Runs inside a child process; returns two scores (relevant, irrelevant)."""
    import warnings

    warnings.filterwarnings("ignore")
    pairs = [(QUESTION, RELEVANT), (QUESTION, IRRELEVANT)]
    if kind == "embedder":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(EMBEDDER, device="cpu")
        q, rel, irr = model.encode([QUESTION, RELEVANT, IRRELEVANT], normalize_embeddings=True)
        return [float(q @ rel), float(q @ irr)]
    if kind == "onnx":
        sys.path.insert(0, ".")
        from app.services.retrieval.reranker import OnnxCrossEncoderReranker

        probabilities = OnnxCrossEncoderReranker(RERANKER).score(QUESTION, [RELEVANT, IRRELEVANT])
        return [math.log(p / (1 - p)) if 0 < p < 1 else p for p in probabilities]  # back to logits
    import torch
    from sentence_transformers import CrossEncoder

    kwargs = {"attn_implementation": "eager"} if kind == "torch_eager" else {}
    model = CrossEncoder(RERANKER, device="cpu", model_kwargs=kwargs)
    identity = torch.nn.Identity()
    if kind == "torch_single":
        return [float(model.predict([p], activation_fn=identity)[0]) for p in pairs]
    return [float(x) for x in model.predict(pairs, activation_fn=identity)]


def verdict(scores: list[float]) -> str:
    if not all(math.isfinite(s) for s in scores):
        return "BROKEN (NaN/inf)"
    return "ok" if scores[0] > scores[1] else "WRONG ORDER"


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        print(json.dumps(run_check(sys.argv[2])))
        return

    import sentence_transformers
    import torch
    import transformers

    print(f"python {sys.version.split()[0]} | {platform.platform()}")
    print(
        f"torch {torch.__version__} | transformers {transformers.__version__} | "
        f"sentence-transformers {sentence_transformers.__version__}\n"
    )
    print("First run downloads the models; this can take a minute.\n")
    for label, kind in CHECKS.items():
        proc = subprocess.run([sys.executable, __file__, "--child", kind], capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            reason = "crashed" if proc.returncode < 0 else "failed"
            last = (proc.stderr.strip().splitlines() or ["(no message)"])[-1][:110]
            print(f"  {label:48s} {reason.upper()}: {last}")
            continue
        scores = json.loads(proc.stdout.strip().splitlines()[-1])
        print(f"  {label:48s} {scores[0]:8.3f} {scores[1]:8.3f}  → {verdict(scores)}")


if __name__ == "__main__":
    main()
