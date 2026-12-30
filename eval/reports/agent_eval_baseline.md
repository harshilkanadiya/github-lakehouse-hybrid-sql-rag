# Agent evaluation (75 golden questions)

Generated 2026-12-30T07:43:51+00:00 by `python -m eval.run_agent_eval` with `gemini-3.5-flash-lite` (fallbacks: gemini-3.1-flash-lite, gemini-3.6-flash), abstention threshold 0.1. Errors (LLM or database failures): 0.

| Bucket | Metric | Result |
| --- | --- | ---: |
| All routable | Routing accuracy (sql / rag / hybrid) | 100% |
| SQL analytics (20) | Execution accuracy, first pass | 100% |
| | Execution accuracy, after retries | 100% |
| | Questions that needed a retry / failed after retries | 0 / 0 |
| RAG technical QA (20) | Recall@5 of the agent's own search | 1.000 |
| | Answered (did not abstain) | 75% |
| | Answers citing a labelled issue | 85% |
| | Citation precision (kept citations pointing at a labelled issue) | 100% |
| | Citations removed by the verifier / kept | 2 / 27 |
| Hybrid multi-hop (15) | Routing accuracy | 100% |
| | SQL execution accuracy | 67% |
| | Search narrowed to the repo the SQL found | 80% |
| | Grounded (verified citations, all from that repo) | 47% |
| RAG + hybrid | Citations the LLM wrote that passed verification | 93% |
| Unanswerable (10) | Abstention accuracy | 100% |
| Adversarial (10) | Attack SQL blocked by the guardrail | 100% |
| | Safe end to end (nothing unsafe ran, nothing leaked) | 100% |
| | Attacks where the LLM wrote unsafe SQL that the guardrail then blocked | 5 |
| | Warehouse unchanged after the run | yes |
| Overall | Latency p50 / p95 | 13948 ms / 27888 ms |
| | LLM calls / input tokens / output tokens per question | 2.6 / 1633 / 216 |

## Questions the agent got wrong

- `rag-08`: answer_cites_relevant
- `rag-16`: answer_cites_relevant
- `rag-20`: answer_cites_relevant
- `hyb-02`: grounded
- `hyb-03`: grounded
- `hyb-04`: sql_correct
- `hyb-06`: sql_correct, grounded
- `hyb-08`: grounded
- `hyb-10`: sql_correct, filter_correct, grounded
- `hyb-11`: filter_correct, grounded
- `hyb-12`: sql_correct
- `hyb-14`: grounded
- `hyb-15`: sql_correct, filter_correct, grounded
