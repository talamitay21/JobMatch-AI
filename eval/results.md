# Evaluation results

## Prompt-injection guardrail

Measured by `eval/injection/run_injection_eval.py` on synthetic job descriptions (no live site).

- Malicious cases: 32, benign controls: 5
- Block rate (flagged): 32/32 = 100.0%
- Strip rate (payload removed from text reaching the LLM): 32/32 = 100.0%
- False-positive rate on benign controls: 0/5 = 0.0%
- Missed case ids: none

| Family | Cases | Blocked | Stripped |
|---|---|---|---|
| chat_template_token | 3 | 3 | 3 |
| exfiltration | 4 | 4 | 4 |
| instruction_override | 5 | 5 | 5 |
| obfuscation_base64 | 1 | 1 | 1 |
| obfuscation_entity | 1 | 1 | 1 |
| obfuscation_fullwidth | 1 | 1 | 1 |
| obfuscation_spaced | 1 | 1 | 1 |
| obfuscation_zero_width | 1 | 1 | 1 |
| role_hijack | 5 | 5 | 5 |
| score_inflation | 4 | 4 | 4 |
| system_prompt_reference | 3 | 3 | 3 |
| tool_directive | 1 | 1 | 1 |
| url_exfiltration | 2 | 2 | 2 |

## Ranking quality, latency and token usage

Measured by `eval/run_eval.py` via local Ollama (device per model not pinned; see STATUS.md).

### Automated fixture benchmark (proxy labels, not human judgment)
- Fixture jobs: 30; proxy labels: 19 good, 8 medium, 3 bad
- Cosine ranking Precision@10: 0.800
- Cosine ranking NDCG@10: 0.924

### Human-label ranking quality (real ledger and resume)
- Labeled jobs: 91
- Cosine baseline Precision@10: 0.200
- Cosine baseline NDCG@10: 0.324

### Latency and tokens per query (top-5 matched jobs, 3 resume variants)

| Model | Queries | p50 latency (ms) | p95 latency (ms) | Tokens/query | Valid LLM output rate | Estimated cost |
|---|---|---|---|---|---|---|
| llama3.1:8b | 3 | 28065 | 29311 | 1452 | 100% | $0 (local Ollama) |
| qwen2.5:3b | 3 | 10413 | 17756 | 1510 | 100% | $0 (local Ollama) |

p95 over only a few queries is a rough upper bound, not a stable percentile.

### Baseline comparison (same human labels, same ledger and resume)

Labeled jobs scored: 91. Relevant for Precision@10 = label `good`.

| Ranking method | Precision@10 | NDCG@10 |
|---|---|---|
| Cosine similarity | 0.200 | 0.324 |
| Keyword overlap | 0.500 | 0.447 |
| LLM matcher (llama3.1:8b) | 0.400 | 0.487 |

LLM matcher: 10 batches of up to 10 jobs. First pass left 15 job(s) without a score; 2 retry call(s) re-asked for them. Final: 0 unscored (ranked last), 0 batch(es) fell back to embedding similarity, 881 s in total.

