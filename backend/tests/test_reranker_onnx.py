"""The ONNX Runtime reranker must score exactly like the PyTorch model it was exported from.

Builds a tiny BERT cross-encoder locally (no download), exports it to ONNX, and compares.
"""

import math
import os

import pytest

pytest.importorskip("onnx")  # needed only to export the test model

import torch  # noqa: E402
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast  # noqa: E402

from app.services.retrieval.reranker import OnnxCrossEncoderReranker, sigmoid  # noqa: E402

WORDS = (
    "[PAD] [UNK] [CLS] [SEP] [MASK] the detritus food chain begins with dead organic matter human heart "
    "has four chambers what does"
).split()


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    folder = tmp_path_factory.mktemp("tiny-cross-encoder")
    (folder / "vocab.txt").write_text("\n".join(WORDS))
    tokenizer = BertTokenizerFast(vocab_file=str(folder / "vocab.txt"))
    tokenizer.save_pretrained(folder)
    torch.manual_seed(0)
    config = BertConfig(
        vocab_size=len(WORDS),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        num_labels=1,
    )
    model = BertForSequenceClassification(config).eval()
    os.makedirs(folder / "onnx")
    sample = tokenizer(["what does"], ["the heart"], return_tensors="pt")
    names = ["input_ids", "attention_mask", "token_type_ids"]
    torch.onnx.export(
        model,
        tuple(sample[n] for n in names),
        str(folder / "onnx" / "model.onnx"),
        input_names=names,
        output_names=["logits"],
        dynamic_axes={**{n: {0: "batch", 1: "seq"} for n in names}, "logits": {0: "batch"}},
        dynamo=False,
        opset_version=17,
    )
    return str(folder), model, tokenizer


def test_onnx_scores_match_pytorch(tiny_model):
    folder, model, tokenizer = tiny_model
    query = "what does the detritus food chain begin with"
    passages = ["the detritus food chain begins with dead organic matter", "the human heart has four chambers", "dead"]
    onnx_scores = OnnxCrossEncoderReranker(folder, batch_size=2).score(query, passages)  # batches of mixed length
    with torch.no_grad():
        encoded = tokenizer([query] * 3, passages, padding=True, truncation=True, return_tensors="pt")
        expected = [sigmoid(float(x)) for x in model(**encoded).logits[:, 0]]
    assert all(math.isfinite(s) for s in onnx_scores)
    assert onnx_scores == pytest.approx(expected, abs=1e-5)


def test_onnx_reranker_handles_empty_input(tiny_model):
    assert OnnxCrossEncoderReranker(tiny_model[0]).score("q", []) == []
