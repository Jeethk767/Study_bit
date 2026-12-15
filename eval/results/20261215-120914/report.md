# Evaluation: ncert_biology.jsonl

_Generated 2026-12-15 12:09 UTC_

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
| judge_model | qwen/qwen3.8-27b |

## Retrieval (58 answerable questions, top 10 passages)

| Strategy | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | Avg latency |
|---|---|---|---|---|---|---|---|---|---|---|
| `dense` (embedding similarity only) | 74.1% | 94.8% | 98.3% | 100.0% | 70.7% | 94.8% | 98.3% | 100.0% | 0.846 | 158 ms |
| `dense_mmr` (dense + MMR diversity (the original prototype)) | 74.1% | 86.2% | 96.5% | 100.0% | 70.7% | 82.8% | 95.7% | 100.0% | 0.813 | 76 ms |
| `bm25` (keyword search only) | 87.9% | 100.0% | 100.0% | 100.0% | 86.2% | 99.1% | 100.0% | 100.0% | 0.937 | 3 ms |
| `hybrid` (dense + BM25, Reciprocal Rank Fusion) | 89.7% | 100.0% | 100.0% | 100.0% | 86.2% | 100.0% | 100.0% | 100.0% | 0.945 | 53 ms |
| `hybrid_rerank` (hybrid + cross-encoder reranking) | 89.7% | 98.3% | 100.0% | 100.0% | 86.2% | 97.4% | 100.0% | 100.0% | 0.941 | 790 ms |

Hit@K: questions with a relevant passage in the top K. Recall@K: share of the labelled pages covered by the top K. MRR: mean of 1/rank of the first relevant passage.

## Relevance threshold (hybrid_rerank)

Refusing when the best reranker score is below the threshold. "Unanswerable" is the positive class.

| Threshold | Refusal precision | Refusal recall | Answerable wrongly refused | F1 |
|---|---|---|---|---|
| 0.0 | 0.0% | 0.0% | 0.0% | 0.000 |
| 0.001 | 83.3% | 100.0% | 3.4% | 0.909 |
| 0.005 | 83.3% | 100.0% | 3.4% | 0.909 |
| 0.01 | 83.3% | 100.0% | 3.4% | 0.909 |
| 0.02 | 83.3% | 100.0% | 3.4% | 0.909 |
| 0.05 | 58.8% | 100.0% | 12.1% | 0.741 |
| 0.1 | 58.8% | 100.0% | 12.1% | 0.741 |
| 0.2 | 52.6% | 100.0% | 15.5% | 0.690 |
| 0.3 | 47.6% | 100.0% | 19.0% | 0.645 |
| 0.5 | 40.0% | 100.0% | 25.9% | 0.571 |
| 0.7 | 35.7% | 100.0% | 31.0% | 0.526 |
| 0.9 | 29.4% | 100.0% | 41.4% | 0.455 |

**Recommended `ANSWER_MIN_RELEVANCE=0.001`** (best F1 while wrongly refusing at most 5% of answerable questions; currently 0.005).

## Answers (68 questions, model `openai/gpt-oss-120b`, judge `qwen/qwen3.8-27b`)

| Metric | Value |
|---|---|
| Faithfulness (supported claims, 45 judged answers) | 89.0% |
| Citation accuracy (citations pointing at a labelled page) | 93.0% |
| Answered without any citation | 0 |
| Unanswerable questions correctly refused (refusal recall) | 100.0% |
| Refusals that were correct (refusal precision) | 83.3% |
| Answerable questions wrongly refused | 4.3% |
| Answers that failed (e.g. rate limits) | 11 |
| Judge calls that failed | 0 |
| Average latency | 4479 ms |

**First answer error:** `RateLimitError: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-120b` in organization `org_01m8p059tje6nrrxa746sxmwzs` service tier `on_demand` on requests per day (RPD): Limit 100, Used 100, Requested 1. Please try again in 14m24s. Need more tokens? Upgrade to `
