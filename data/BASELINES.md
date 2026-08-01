# Baseline study — which file is the result

## Canonical

**`baselines_all3.json`** — the only complete three-way comparison. This is the
file the report quotes.

| | B1 llm_only | B2 rag_single | B3 agentic |
|---|---|---|---|
| n | 54 | 54 | 54 |
| accuracy | 0.759 | 0.759 | 1.000 |
| macro-F1 | 0.716 | 0.673 | 1.000 |

Model `openai/gpt-oss-120b` via Groq, identical 54-case stratified subsample,
108 calls, zero errors.

## Supporting

**`baseline_results_llama70b.json`** — B1 only, `llama-3.3-70b-versatile`, n=65.
A second-model sanity check, not a headline result: the arm is badly skewed
(APPROVE predicted 30 times against a support of 5) and the sample is small.
Reported because it was run and because the direction agrees.

## Superseded — `baselines_superseded/`

Every file in that directory was produced **before** the rate-limit backoff fix
and contains truncated arms. Do not quote them.

| file | B1 | B2 | B3 |
|---|---|---|---|
| `baseline_results.json` | 182 | **1** | 255 |
| `baselines_55.json` | 12 | **0** | 54 |
| `baselines_120b.json` | 7 | **0** | 54 |
| `baselines_b2.json` | — | 54 | 54 |

### Why they are kept rather than deleted

They are the evidence for the defect written up in the report. Groq returns HTTP
429 with a retry hint in the body (`Please try again in 55.522s`); the backoff
ladder of 2/4/8s ignored it, so on a tokens-per-minute limit every attempt
expired inside the same blocked minute, `complete()` returned `None`, and the
case was scored as producing no valid prediction.

The B2 column above is what that looks like from the outside: an arm that never
got measured, because B1 consumed the daily budget first and B2's calls then
failed in a way indistinguishable from the model refusing to answer. The
comparison table would have shown the *model* as unreliable when the
unreliability was in the harness.

`baselines_b2.json` is the first run after the fix (B2 alone, to guarantee it got
the budget). It is superseded by `baselines_all3.json`, which covers the same
cases plus B1.

See `llm.py` — `_retry_after_seconds()` / `_sleep_for_attempt()` — and the
backoff tests in `tests/test_llm_assist.py`.
