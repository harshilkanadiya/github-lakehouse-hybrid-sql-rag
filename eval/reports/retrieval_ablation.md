# Retrieval ablation (20 labelled questions, top 5)

Generated 2026-12-30T07:21:32+00:00 by `python -m eval.run_retrieval_ablation`.

| Retrieval configuration | Recall@5 exact | MRR@5 exact | Recall@5 paraphrased | MRR@5 paraphrased | p50 latency | p95 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense only (bge-small, pgvector HNSW) | 0.875 | 0.900 | 0.800 | 0.742 | 25 ms | 30 ms |
| Sparse only (BM25 in Postgres) | 0.950 | 0.950 | 0.650 | 0.617 | 141 ms | 188 ms |
| Hybrid (dense + BM25, RRF) | 1.000 | 1.000 | 0.900 | 0.746 | 171 ms | 228 ms |
| Hybrid + cross-encoder rerank | 1.000 | 1.000 | 0.850 | 0.792 | 4696 ms | 6123 ms |

*Exact*: the question uses the issue's own words (error text, option names). *Paraphrased*: the same problem in everyday words. Latency is for the paraphrased run (warm, CPU only).

## Abstention threshold

Best cut-off on the top reranker score: **0.1014** (answerable questions kept: 95%, unanswerable refused: 90%).

- Answerable scores: [0.0158, 0.0646, 0.1161, 0.122, 0.1486, 0.2307, 0.2396, 0.3068, 0.4311, 0.5649, 0.572, 0.5902, 0.826, 0.832, 0.946, 0.9533, 0.9696, 0.9744, 0.9805, 0.984, 0.9866, 0.9878, 0.992, 0.9926, 0.9938, 0.9967, 0.998, 0.9984, 0.9985, 0.9987, 0.9988, 0.9992, 0.9992, 0.9992, 0.9993, 0.9993, 0.9993, 0.9997, 0.9999, 0.9999]
- Unanswerable scores: [0.0, 0.0003, 0.0048, 0.0071, 0.0117, 0.0147, 0.0291, 0.0546, 0.0866, 0.5925]

## Misses of the best configuration

- `rag-02` (paraphrased) recall 0.50: wanted ['issue:apache/airflow#45519', 'issue:apache/airflow#42136'], got ['issue:apache/airflow#27348', 'issue:apache/airflow#42136', 'issue:apache/airflow#45516']
- `rag-05` (paraphrased) recall 0.50: wanted ['issue:dbt-labs/dbt-core#11202', 'issue:dbt-labs/dbt-core#10185'], got ['issue:dbt-labs/dbt-core#10185', 'issue:dbt-labs/dbt-core#8872', 'issue:dbt-labs/dbt-core#11186']
- `rag-07` (paraphrased) recall 0.00: wanted ['issue:duckdb/duckdb#12494'], got ['issue:duckdb/duckdb#15640', 'issue:duckdb/duckdb#15601', 'issue:duckdb/duckdb#15526', 'issue:duckdb/duckdb#13500']
- `rag-18` (paraphrased) recall 0.00: wanted ['issue:vllm-project/vllm#11763', 'issue:vllm-project/vllm#11756'], got ['issue:vllm-project/vllm#11484', 'issue:vllm-project/vllm#8291', 'issue:vllm-project/vllm#8225', 'issue:vllm-project/vllm#8307']
