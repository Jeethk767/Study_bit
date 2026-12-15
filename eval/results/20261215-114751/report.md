# Evaluation: ncert_biology.jsonl

_Generated 2026-12-15 11:47 UTC_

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
| answer_min_relevance | 0.005 |
| llm_model | openai/gpt-oss-120b |
| judge_model | llama-3.3-70b-versatile |

## Retrieval (17 answerable questions, top 10 passages)

| Strategy | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | Avg latency |
|---|---|---|---|---|---|---|---|---|---|---|
| `dense` (embedding similarity only) | 82.3% | 100.0% | 100.0% | 100.0% | 76.5% | 100.0% | 100.0% | 100.0% | 0.902 | 617 ms |
| `dense_mmr` (dense + MMR diversity (the original prototype)) | 82.3% | 100.0% | 100.0% | 100.0% | 76.5% | 97.1% | 97.1% | 100.0% | 0.902 | 72 ms |
| `bm25` (keyword search only) | 76.5% | 100.0% | 100.0% | 100.0% | 70.6% | 97.1% | 100.0% | 100.0% | 0.882 | 4 ms |
| `hybrid` (dense + BM25, Reciprocal Rank Fusion) | 88.2% | 100.0% | 100.0% | 100.0% | 82.3% | 100.0% | 100.0% | 100.0% | 0.941 | 78 ms |
| `hybrid_rerank` (hybrid + cross-encoder reranking) | 88.2% | 100.0% | 100.0% | 100.0% | 82.3% | 97.1% | 100.0% | 100.0% | 0.941 | 867 ms |

Hit@K: questions with a relevant passage in the top K. Recall@K: share of the labelled pages covered by the top K. MRR: mean of 1/rank of the first relevant passage.

## Relevance threshold (hybrid_rerank)

Refusing when the best reranker score is below the threshold. "Unanswerable" is the positive class.

| Threshold | Refusal precision | Refusal recall | Answerable wrongly refused | F1 |
|---|---|---|---|---|
| 0.0 | 0.0% | 0.0% | 0.0% | 0.000 |
| 0.001 | 100.0% | 100.0% | 0.0% | 1.000 |
| 0.005 | 100.0% | 100.0% | 0.0% | 1.000 |
| 0.01 | 100.0% | 100.0% | 0.0% | 1.000 |
| 0.02 | 100.0% | 100.0% | 0.0% | 1.000 |
| 0.05 | 60.0% | 100.0% | 11.8% | 0.750 |
| 0.1 | 60.0% | 100.0% | 11.8% | 0.750 |
| 0.2 | 60.0% | 100.0% | 11.8% | 0.750 |
| 0.3 | 60.0% | 100.0% | 11.8% | 0.750 |
| 0.5 | 37.5% | 100.0% | 29.4% | 0.545 |
| 0.7 | 37.5% | 100.0% | 29.4% | 0.545 |
| 0.9 | 27.3% | 100.0% | 47.1% | 0.429 |

**Recommended `ANSWER_MIN_RELEVANCE=0.001`** (best F1 while wrongly refusing at most 5% of answerable questions; currently 0.005).

## Answers (20 questions, model `openai/gpt-oss-120b`, judge `llama-3.3-70b-versatile`)

| Metric | Value |
|---|---|
| Faithfulness (supported claims, 0 judged answers) | – |
| Citation accuracy (citations pointing at a labelled page) | 81.4% |
| Answered without any citation | 0 |
| Unanswerable questions correctly refused (refusal recall) | 100.0% |
| Refusals that were correct (refusal precision) | 100.0% |
| Answerable questions wrongly refused | 0.0% |
| Answers that failed (e.g. rate limits) | 0 |
| Judge calls that failed | 17 |
| Average latency | 4615 ms |

**First judge error:** `judge call failed: NotFoundError: Error code: 404 - {'error': {'message': 'The model `llama-3.3-70b-versatile` does not exist or you do not have access to it.', 'type': 'invalid_request_error', 'code': 'model_not_found'}}`
