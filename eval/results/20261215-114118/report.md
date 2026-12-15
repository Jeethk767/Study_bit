# Evaluation: ncert_biology.jsonl

_Generated 2026-12-15 11:41 UTC_

## Setup

| Setting | Value |
|---|---|
| embedding_model | sentence-transformers/all-mpnet-base-v2 |
| reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| reranker_backend | onnx |
| chunk_size_tokens | 300 |
| chunk_overlap_tokens | 50 |
| answer_strategy | hybrid_rerank |
| answer_top_k | 5 |
| answer_min_relevance | 0.05 |
| llm_model | openai/gpt-oss-120b |
| judge_model | llama-3.3-70b-versatile |

## Retrieval (20 answerable questions, top 10 passages)

| Strategy | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | Avg latency |
|---|---|---|---|---|---|---|---|---|---|---|
| `dense` (embedding similarity only) | 80.0% | 100.0% | 100.0% | 100.0% | 75.0% | 100.0% | 100.0% | 100.0% | 0.883 | 411 ms |
| `dense_mmr` (dense + MMR diversity (the original prototype)) | 80.0% | 100.0% | 100.0% | 100.0% | 75.0% | 97.5% | 97.5% | 100.0% | 0.883 | 74 ms |
| `bm25` (keyword search only) | 80.0% | 100.0% | 100.0% | 100.0% | 75.0% | 97.5% | 100.0% | 100.0% | 0.900 | 4 ms |
| `hybrid` (dense + BM25, Reciprocal Rank Fusion) | 85.0% | 100.0% | 100.0% | 100.0% | 80.0% | 100.0% | 100.0% | 100.0% | 0.925 | 83 ms |
| `hybrid_rerank` (hybrid + cross-encoder reranking) | 90.0% | 100.0% | 100.0% | 100.0% | 85.0% | 97.5% | 100.0% | 100.0% | 0.950 | 825 ms |

Hit@K: questions with a relevant passage in the top K. Recall@K: share of the labelled pages covered by the top K. MRR: mean of 1/rank of the first relevant passage.

## Relevance threshold (hybrid_rerank)

Refusing when the best reranker score is below the threshold. "Unanswerable" is the positive class.

| Threshold | Refusal precision | Refusal recall | Answerable wrongly refused | F1 |
|---|---|---|---|---|
| 0.0 | 0.0% | 0.0% | 0.0% | 0.000 |
| 0.001 | 0.0% | 0.0% | 0.0% | 0.000 |
| 0.005 | 0.0% | 0.0% | 0.0% | 0.000 |
| 0.01 | 0.0% | 0.0% | 0.0% | 0.000 |
| 0.02 | 0.0% | 0.0% | 0.0% | 0.000 |
| 0.05 | 0.0% | 0.0% | 10.0% | 0.000 |
| 0.1 | 0.0% | 0.0% | 10.0% | 0.000 |
| 0.2 | 0.0% | 0.0% | 10.0% | 0.000 |
| 0.3 | 0.0% | 0.0% | 15.0% | 0.000 |
| 0.5 | 0.0% | 0.0% | 30.0% | 0.000 |
| 0.7 | 0.0% | 0.0% | 30.0% | 0.000 |
| 0.9 | 0.0% | 0.0% | 45.0% | 0.000 |

**Recommended `ANSWER_MIN_RELEVANCE=0.0`** (best F1 while wrongly refusing at most 5% of answerable questions; currently 0.05).

## Answers (20 questions, model `openai/gpt-oss-120b`, judge `llama-3.3-70b-versatile`)

| Metric | Value |
|---|---|
| Faithfulness (supported claims, 0 judged answers) | – |
| Citation accuracy (citations pointing at a labelled page) | 77.5% |
| Answered without any citation | 0 |
| Unanswerable questions correctly refused (refusal recall) | 0.0% |
| Refusals that were correct (refusal precision) | 0.0% |
| Answerable questions wrongly refused | 10.5% |
| Errors | 1 |
| Average latency | 8539 ms |
