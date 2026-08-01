# Prior Authorization Automation Agent System

A five-agent pipeline that reads a patient's FHIR record, retrieves the coverage
criteria that actually govern the requested service, evaluates each criterion
against the evidence, and returns **APPROVE / DENY / PEND** with a per-criterion
justification tied back to the policy text that settled it.

Patient data is **100% synthetic** throughout. Coverage policies come in two
flavours — synthetic (controlled) and authentic CMS documents (generalisation
check). See [Data strategy](#data-strategy-synthetic-first-real-cms-later).

---

## Architecture

Five agents, wired with LangGraph. The compiled topology (`src/pa_system/graph/workflow.py`):

```
START → retrieve → validate → code → decide ─┬─(PEND)→ pend_review → explain → END
                                             ├─(APPROVE/DENY)──────→ explain → END
                                             └─(error)─────────────────────────→ END
```

| Agent | Module | Job |
|---|---|---|
| Policy Retrieval | `agents/policy_retrieval.py` | CPT routing + semantic retrieval over the chunked policy corpus |
| Clinical Validation | `agents/clinical_validation.py` | checks the record's evidence against each criterion |
| Medical Coding | `agents/medical_coding.py` | ICD-10 / CPT normalisation and coverage-set membership |
| Decision | `agents/decision.py` | three-valued criterion logic → outcome + precedence rule |
| Explanation | `agents/explanation.py` | human-readable rationale, LLM rephrase behind a guard |

The only conditional edge is after `decide`. If a node errors, downstream nodes
no-op and the run drains to `END` carrying a structured diagnostic, so the API
can surface a safe 500 rather than a half-built result.

**Three design properties worth knowing before reading the code:**

- **Three-valued logic, not boolean.** A criterion is `MET`, `UNMET`, or
  `INDETERMINATE`. PEND is a first-class outcome produced by genuine
  indeterminacy — not a confidence threshold. `core/criteria_logic.py` also
  supports `any_of` / `all_of` criterion groups.
- **The LLM is optional and never authoritative.** With `LLM_PROVIDER=none` the
  entire graph is rules-only, deterministic, and free. The LLM rephrases
  explanations; `agents/explanation_guard.py` verifies the rephrase preserves
  the decision and rejects it if not. Rejected rephrases are surfaced, not hidden.
- **`pipeline.py` is a reference chain, not the production path.** The API runs
  the compiled graph. The manual chain survives only because
  `test_pipeline_e2e.py::test_graph_and_manual_chain_agree` asserts the two agree
  on every case.

---

## Layout

```
src/pa_system/
├── agents/     five agents + criteria rules + explanation guard
├── graph/      LangGraph state, nodes, compiled workflow
├── rag/        chunker, embedder, Chroma store, hybrid routing, CMS loader
├── fhir/       FHIR bundle → typed evidence extractor
├── core/       config, contracts, criteria logic, LLM adapters, policy index
├── eval/       metrics, baselines, calibration, dataset, LLM cache
└── api/        FastAPI app + schemas
scripts/        generators, index build, eval/baseline/calibration runners, demo
ui/app.py       Streamlit demo (rendering layer only — no clinical logic)
tests/          21 modules, 350 tests
data/
├── policies/           3 synthetic LCD/NCD-style policies
├── policies_real/      3 authentic CMS documents (LCD-L33822, LCD-L37848, NCD-220-2)
├── fhir/               7 hand-authored demo cases + retrieval_labels.json
├── fhir_eval/          255 generated cases (synthetic-policy arm)
├── fhir_eval_real/     98 generated cases (real-CMS arm)
└── BASELINES.md        which baseline file is canonical, and why the others are kept
```

---

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate    # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt && pip install -e ".[dev]"
cp .env.example .env                                  # LLM key optional — see below
python scripts/check_env.py                           # verifies interpreter, deps, data, key
```

Build the vector index once (re-run when policies change):

```bash
python scripts/build_index.py                                                   # synthetic corpus
python scripts/build_index.py --policies data/policies_real --collection cms_policies_real
```

Then run any of:

```bash
python scripts/demo.py                       # narrated walkthrough — the viva demo
python scripts/run_graph.py                  # all 7 demo cases through the compiled graph
python scripts/run_retrieval.py              # hybrid-vs-semantic retrieval ablation
python scripts/run_eval.py                   # decision metrics over the 255-case corpus
uvicorn pa_system.api.main:app --reload      # GET /health /cases /cases/{id}, POST /authorize
pip install -e ".[ui]" && streamlit run ui/app.py
```

`LLM_PROVIDER=none` makes every one of those deterministic and free. Set
`gemini`, or `openai` with `OPENAI_BASE_URL` pointed at any OpenAI-compatible
endpoint (Groq, OpenRouter) — the baseline study used Groq because the Gemini
free tier's 20 requests/day cannot complete a 510-call comparison.

Tests: `pytest` (350 pass, ~11s, no network, no API key).

---

## Results

Every number below is reproducible from this repo with the command shown.

### Decision layer, rules-only

```bash
LLM_PROVIDER=none python scripts/run_eval.py
LLM_PROVIDER=none python scripts/run_eval.py --data data/fhir_eval_real \
    --policies data/policies_real --collection cms_policies_real
```

| arm | n | accuracy | macro-F1 | κ | majority-class baseline |
|---|---|---|---|---|---|
| synthetic policies | 255 | 1.000 | 1.000 | 1.000 | 0.498 |
| authentic CMS policies | 98 | 1.000 | 1.000 | 1.000 | 0.663 |

**Read this honestly.** A perfect score here is not evidence the system is
perfect. Case labels are derived from the same criterion semantics the decision
layer implements, and retrieval is held constant — so this measures *the decision
layer in isolation*, and confirms the rules are internally consistent rather than
that they are clinically right. `run_eval.py` prints that caveat itself. The
informative result is the comparison below, where the alternatives see identical
inputs.

### Baseline comparison (`data/BASELINES.md`)

`openai/gpt-oss-120b` via Groq, identical 54-case stratified subsample:

| | B1 llm_only | B2 rag_single | B3 agentic |
|---|---|---|---|
| accuracy | 0.759 | 0.759 | 1.000 |
| macro-F1 | 0.716 | 0.673 | 1.000 |

Read `data/BASELINES.md` before quoting any baseline file — four earlier runs in
`data/baselines_superseded/` contain truncated arms caused by a rate-limit
backoff defect, and are kept as the evidence for that write-up, not as results.

### Retrieval ablation

```bash
python scripts/run_retrieval.py --quiet
```

| mode | routing | recall@4 | MRR | completeness |
|---|---|---|---|---|
| hybrid (CPT routing + semantic) | 7/7 | 5/7 | 0.32 | 100% |
| pure semantic | 7/7 | 2/7 | 0.21 | 100% |

n = 7 labelled cases. Quote the fractions, not percentages — the script refuses
to let you forget this and prints the warning itself.

### Calibration

`Decision.evidence_completeness` measured **AUROC = 0.472** against decision
correctness — indistinguishable from chance. It is therefore labelled an
*evidence* measure everywhere it appears, never a confidence or a probability,
and the UI says so on screen. AUROC ≈ 0.5 cannot be repaired by recalibration.
Reproduce with `python scripts/run_calibration.py`.

---

## Data strategy: synthetic-first, real-CMS-later

Two kinds of data with two different legal statuses. The distinction matters for
the defense.

### Policies (LCD / NCD) — can be real, public data

CMS Local and National Coverage Determinations are public US government
documents (published at https://www.cms.gov/medicare-coverage-database). They
are not patient data and carry no restriction blocking research use. The project
uses a two-stage corpus:

1. **Synthetic policies first.** Clean, numbered-criterion documents, so any
   retrieval failure is attributable to the code rather than to messy input, and
   each case maps to a known criterion for clean ground truth.
2. **Authentic CMS documents second.** `data/policies_real/` holds three real
   coverage documents, indexed into their own Chroma collection. The retrieval
   agent is agnostic to a chunk's source, so the swap needed no architectural
   change — only re-running chunk/embed/index and passing `--policies` /
   `--collection`. `scripts/ingest_real_policies.py` ingests them and *reports
   what degrades*.

This staged approach is a deliberate methodological choice: isolate variables on
clean data, then validate generalisation on authentic data.

### Patient records (FHIR) — must stay synthetic

Real records are PHI under HIPAA and cannot be processed for a student project
without IRB approval, data-use agreements, and a covered-entity relationship.
Synthetic FHIR is a requirement, not a convenience, and remains synthetic
throughout. When the abstract says "all experiments utilize synthetic healthcare
data," it refers principally to this patient side.

| Data type | Real version usable? | Status in this project |
|---|---|---|
| CMS policies (LCD/NCD) | Yes — public gov data | Both: synthetic corpus + 3 authentic documents |
| Patient records (FHIR) | No — HIPAA-protected | Synthetic only, throughout |

---

## Known limitations

- **Nested conditional logic is flagged, not resolved.** Policies containing
  "if A then B unless C" are detected in `agents/policy_retrieval.py` and
  annotated, but evaluated with flat criterion logic. Interpreting the nesting
  is out of scope.
- **Oversize policies escalate rather than degrade.** Above
  `max_criteria_inline` (12) a policy is flagged for hierarchical /
  human-in-the-loop handling instead of dumping a large criteria list downstream.
- **`evidence_completeness` does not discriminate correctness** (AUROC 0.472).
  It is reported as an evidence measure only.
- **Retrieval ground truth is 7 cases.** Large enough to show the hybrid-vs-
  semantic gap, too small for a percentage to carry meaning.
- **The perfect decision scores are an internal-consistency result**, not a
  clinical validation, for the reason given above.

## Ethics and scope

Advisory only. Every outcome carries a per-criterion justification and the
policy provision that drove it, and genuine uncertainty routes to PEND for human
review rather than being forced into a decision — the failure mode the design
targets. No component is intended to issue a final coverage determination
without a human in the loop.

Setup detail, cross-platform notes, and the venv/dependency troubleshooting
history live in [SETUP.md](SETUP.md).
