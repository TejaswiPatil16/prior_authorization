# Prior Authorization Automation Agent System — Phase 1: Synthetic Data

This is the synthetic data layer for the dissertation project. Everything here
is **100% synthetic** — no real patient information and no copied CMS text.

## What's in here

```
pa_system/
├── scripts/
│   ├── generate_policies.py   # makes synthetic CMS-style coverage policies
│   └── generate_fhir.py       # makes synthetic FHIR R4 patient records
└── data/
    ├── policies/              # 3 conditional, rule-based policy .txt files
    │   ├── LCD-PA-001.txt      (Lumbar Spinal Fusion)
    │   ├── LCD-PA-002.txt      (Lumbar MRI)
    │   ├── NCD-PA-003.txt      (Continuous Glucose Monitor)
    │   └── policy_index.json
    └── fhir/                  # 7 synthetic patient cases (FHIR Bundles)
        ├── CASE-001.json ... CASE-007.json
        └── cases_index.json   # includes EXPECTED outcome = your ground truth
```

## How to run (on your laptop)

```bash
cd pa_system/scripts
python3 generate_policies.py
python3 generate_fhir.py
```

No dependencies needed for this phase — pure standard-library Python.

## Why the data looks like this

- **Policies** are written with a numbered "COVERAGE CRITERIA" section. Each
  criterion is self-contained. This is deliberate: in Phase 2 the Policy
  Retrieval Agent uses *semantic chunking*, and clean criterion boundaries make
  retrieval far more accurate (dissertation sec 2.3.1 / 4.2).

- **FHIR records** are simplified Bundles holding only the resources the agents
  read: Patient, Condition (ICD-10), Procedure (CPT), MedicationRequest,
  Observation, Encounter.

- The 7 cases are engineered to cover all three decisions so you can demo every
  path: 3 APPROVE, 2 DENY, 2 PEND. The `expected_outcome` field in
  `cases_index.json` is your **ground truth** for computing accuracy /
  precision / recall / F1 during evaluation (dissertation sec 4.8).

## The three-way outcome logic (recap)

| Outcome  | Meaning                                                |
|----------|--------------------------------------------------------|
| APPROVE  | All required criteria are satisfied by the evidence    |
| DENY     | A required criterion is clearly unmet                  |
| PEND     | Evidence is missing/indeterminate — needs human review |

## Next phase

Phase 2 builds the **Policy Retrieval Agent (RAG)**:
1. chunk the policies semantically (one criterion per chunk)
2. embed chunks locally with `sentence-transformers` (free, runs on 8GB)
3. store vectors in ChromaDB (free, local)
4. retrieve the right criteria for a given request

Recommended stack (all free for your volume):
- Embeddings: `sentence-transformers` (all-MiniLM-L6-v2) — local, no API
- Vector DB: `chromadb` — local
- LLM: Google Gemini Flash free tier (swappable adapter)
- Orchestration: LangGraph · API: FastAPI

## Data strategy: synthetic-first, real-CMS-later

This project uses two kinds of data with two different legal/practical statuses.
Understanding the distinction matters for the dissertation defense.

### Policies (LCD / NCD) — CAN be real, public data

CMS Local and National Coverage Determinations are **public US government
documents** (published at https://www.cms.gov/medicare-coverage-database, ref
[13]). They are not patient data and carry no restriction that blocks research
use. The project therefore plans a two-stage policy corpus:

1. **Synthetic policies first (current phase).** Clean, controlled, numbered-
   criterion documents. Used to build and debug the RAG pipeline so that any
   retrieval failure is attributable to the code, not to messy input. They also
   provide controlled ground truth: each synthetic patient case maps to a known
   criterion, giving clean APPROVE/DENY/PEND labels for evaluation.

2. **Real CMS LCD/NCD documents later.** Once the pipeline works end-to-end on
   synthetic policies, a small set of authentic CMS coverage documents is
   swapped into the corpus to show the system generalises to real, inconsistently
   formatted coverage language. The retrieval agent is agnostic to the source of
   a chunk, so this swap requires no architectural change — only re-running the
   chunk/embed/index step on the new documents.

This staged approach is a deliberate methodological choice (mirrors the staged-
testing lesson in dissertation sec 3.5): isolate variables on clean data, then
validate generalisation on authentic data.

### Patient records (FHIR) — MUST stay synthetic

Real patient records are protected health information under HIPAA and cannot be
obtained or processed for a student project without IRB approval, data-use
agreements, and a covered-entity relationship. Synthetic FHIR data is therefore
**not a convenience but a requirement**, and it remains synthetic throughout the
project (dissertation sec 4.5, 4.6). When the abstract states "all experiments
utilize synthetic healthcare data," it refers principally to this patient side.

### Summary

| Data type | Real version usable? | Plan in this project |
|-----------|----------------------|----------------------|
| CMS policies (LCD/NCD) | Yes — public gov data | Synthetic first, then swap in real CMS docs |
| Patient records (FHIR) | No — HIPAA-protected   | Synthetic only, throughout |
