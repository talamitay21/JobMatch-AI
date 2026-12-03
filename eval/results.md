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

### Human-label ranking quality
Awaiting labels in eval/labeled_jobs_template.csv (fit_label column is empty).

### Latency and tokens per query (top-5 matched jobs, 3 resume variants)

| Model | Queries | p50 latency (ms) | p95 latency (ms) | Tokens/query | Valid LLM output rate | Estimated cost |
|---|---|---|---|---|---|---|
| llama3.1:8b | 3 | 27871 | 43772 | 1412 | 100% | $0 (local Ollama) |
| qwen2.5:3b | 3 | 23548 | 46867 | 2702 | 67% | $0 (local Ollama) |

p95 over only a few queries is a rough upper bound, not a stable percentile.
