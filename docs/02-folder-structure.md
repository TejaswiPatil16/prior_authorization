# 02 — Folder Structure: Every File Explained (§2)

← [01 Overview](01-overview-architecture.md) | Next → [03-code-flow.md](03-code-flow.md)

For each file: **Purpose · Why it exists · If removed · Depends on · Called by · Calls.**

---

## Top-level

### `requirements.txt`
- **Purpose:** pinned list of Python dependencies.
- **Why:** reproducibility — anyone rebuilds the *exact* environment; pins avoid
  "works on my machine."
- **If removed:** no reliable install; versions drift and break (e.g. chromadb
  0.5.x API differs from 0.4.x).
- **Depends on / Calls:** nothing (declarative). **Used by:** `pip`, `check_env.py` (indirectly).

### `README.md`, `SETUP.md`
- **Purpose:** human docs — data strategy and environment setup.
- **If removed:** onboarding pain only; no runtime effect.

### `.env` / `.env.example`
- **Purpose:** secret + override configuration (API keys, provider). `.env` is
  gitignored; `.env.example` is the committed template.
- **Why:** keep secrets out of source; `config.py` reads them.
- **If removed:** `config.py` falls back to defaults (provider=gemini, empty key)
  — fine for this phase (no LLM calls yet). **Read by:** `core/config.py`.

### `.gitignore`
- **Purpose:** keep `.env`, `__pycache__`, venv, and `data/chroma` out of git.
- **If removed:** risk of committing secrets and huge binary index files.

---

## `data/` — inputs and the built index

### `data/policies/LCD-PA-001.txt`, `LCD-PA-002.txt`, `NCD-PA-003.txt`
- **Purpose:** the synthetic coverage policies (the "rulebook").
- **Why they exist:** clean, controlled input so any retrieval failure is the
  code's fault, not messy data. Structure (ALL-CAPS headings, `Criterion N:`) is
  deliberate — the chunker keys off it.
- **If removed:** the loader finds nothing → empty index → retrieval returns
  nothing.
- **Produced by:** `scripts/generate_policies.py`. **Read by:** `loaders.py`.

### `data/policies/policy_index.json`
- **Purpose:** catalog of policies (id, title, cpt_codes, covered_icd10, file).
- **Why:** single source of truth so code never scans the folder; the **router**
  matches CPT→policy from here.
- **If removed:** `SyntheticTxtLoader.load()` and `routing._policy_index()` both
  break (FileNotFound / empty routing).
- **Produced by:** `generate_policies.py`. **Read by:** `loaders.py`, `routing.py`.

### `data/fhir/CASE-001.json … CASE-007.json`
- **Purpose:** synthetic patient records (FHIR Bundles) — the "charts."
- **Why:** patient data must stay synthetic (HIPAA). Engineered to hit all three
  outcomes (3 APPROVE, 2 DENY, 2 PEND).
- **If removed:** `request_from_case` cannot build a query.
- **Produced by:** `generate_fhir.py`. **Read by:** `policy_retrieval.request_from_case`.

### `data/fhir/cases_index.json`
- **Purpose:** catalog of cases + `expected_outcome` (ground truth for the *final*
  decision) + the requested CPT.
- **Read by:** `request_from_case` (to find the file + CPT), `run_retrieval.py`,
  `demo.py`.

### `data/fhir/retrieval_labels.json`
- **Purpose:** ground truth **for retrieval** — which provision *should* decide
  each case (`determining_section`, `determining_criteria`).
- **Why separate from cases_index:** retrieval correctness (did we surface the
  right rule?) is a different question from decision correctness (approve/deny).
  Keeping it separate lets a real-CMS test set drop in unchanged.
- **Read by:** `evaluation.py`.

### `data/chroma/…`
- **Purpose:** ChromaDB's persisted vector index (SQLite + HNSW binaries).
- **Why:** so query time just loads it; no re-embedding per query.
- **If removed:** retrieval returns empty until you re-run `build_index.py`.
- **Written by:** `vector_store.add_chunks` via `build_index.py`. **Read by:**
  every `vector_store.query/get_chunks`.

---

## `src/pa_system/` — the importable package

### `core/config.py`
- **Purpose:** all tunable settings in one Pydantic `Settings` object.
- **If removed:** nothing can import `settings` → total breakage. It's the root
  dependency.
- **Depends on:** `pydantic-settings`, `.env`. **Called by:** almost everything.
- Line-by-line: [04-line-by-line-core.md](04-line-by-line-core.md#config).

### `core/contracts.py`
- **Purpose:** all data shapes (Pydantic models): `RawPolicy`, `PolicyChunk`,
  `RetrievedChunk`, `PolicyCandidate`, `PARequest`, `RetrievalResult`.
- **Why:** typed contracts between components; validation at boundaries.
- **If removed:** every module that imports these types breaks; no validation.
- **Called by:** loaders, chunker, vector_store, routing, agent, evaluation.
- Line-by-line: [04-line-by-line-core.md](04-line-by-line-core.md#contracts).

### `rag/loaders.py` — **LOAD**
- **Purpose:** turn source files into `RawPolicy`. The **ingestion seam**.
- **If removed:** no way to get policies into the pipeline.
- **Depends on:** `config`, `contracts`. **Called by:** `build_index.py`,
  `run_retrieval.py`, `demo.py`, tests. **Calls:** filesystem, `json`.

### `rag/chunker.py` — **CHUNK**
- **Purpose:** split a `RawPolicy` into `PolicyChunk`s (one criterion each).
- **If removed:** you'd embed whole documents → retrieval becomes coarse and
  criteria can't be cited individually.
- **Depends on:** `config`, `contracts`, `re`. **Called by:** `build_index.py`,
  `demo.py`, tests. **Calls:** its own strategy classes.

### `rag/embedder.py` — **EMBED**
- **Purpose:** text → 384-dim unit vectors via `all-MiniLM-L6-v2`.
- **If removed:** no vectors → nothing to index or search.
- **Depends on:** `sentence-transformers` (lazy), `config`. **Called by:**
  `build_index.py`, `policy_retrieval.retrieve`, `demo.py`, tests.

### `rag/vector_store.py` — **INDEX + SEARCH**
- **Purpose:** wrap ChromaDB: add chunks, vector `query`, metadata `get_chunks`.
- **If removed:** nowhere to store/search vectors.
- **Depends on:** `chromadb`, `config`, `contracts`. **Called by:** `build_index`,
  `routing`, `policy_retrieval`, `run_retrieval` (sanity check), `demo`, tests.

### `rag/routing.py` — **ROUTE**
- **Purpose:** decide which policy governs a request (tiered CPT→semantic).
- **If removed:** the agent can't scope retrieval; you'd search all policies
  blindly and lose the deterministic CPT tier.
- **Depends on:** `config`, `contracts`, `vector_store`, `policy_index.json`.
  **Called by:** `policy_retrieval.retrieve`, tests.

### `rag/evaluation.py` — **EVAL**
- **Purpose:** compute retrieval metrics vs `retrieval_labels.json`.
- **If removed:** no way to measure quality; the ablation and dissertation
  numbers vanish. Not needed for retrieval to *run*.
- **Depends on:** `config`, `policy_retrieval`. **Called by:** `run_retrieval.py`,
  `demo.py`.

### `agents/policy_retrieval.py` — **AGENT 1 (orchestrator)**
- **Purpose:** tie routing + Stage A + Stage B into `retrieve()`; build requests
  from FHIR with `request_from_case()`.
- **If removed:** there is no agent — the whole point of the phase.
- **Depends on:** `config`, `contracts`, `routing`, `vector_store`, `embedder`.
  **Called by:** `run_retrieval.py`, `demo.py`, `evaluation.py`, tests.

### `__init__.py` files
- **Purpose:** mark folders as Python packages so `import pa_system.rag...` works.
- **If removed:** import errors (in modern Python namespace packages sometimes
  work, but the project assumes regular packages).

---

## `scripts/` — entry points you run

| File | Purpose | Calls |
|------|---------|-------|
| `generate_policies.py` | write synthetic policies + index | filesystem, `json` |
| `generate_fhir.py` | write synthetic FHIR cases + indexes | filesystem, `json`, `datetime` |
| `check_env.py` | "doctor": verify Python/packages/data/keys | `importlib`, `config` |
| `build_index.py` | LOAD→CHUNK→EMBED→INDEX (run once) | loaders, chunker, embedder, vector_store |
| `run_retrieval.py` | run agent on all cases + metrics | agent, evaluation, loaders, vector_store |
| `demo.py` | narrated presenter walkthrough | agent, evaluation, chunker, embedder, vector_store, loaders |

All scripts start by inserting `src/` on `sys.path` so `pa_system` imports work
when run from the project root. **If that line is removed:** `ModuleNotFoundError:
pa_system`.

## `tests/`

| File | Purpose |
|------|---------|
| `test_chunker.py` | pure-logic tests: synthetic + messy-CMS chunking |
| `test_retrieval.py` | routing + retrieval; **skips** if model unavailable |
| `__init__.py` | package marker for tests |

---

## Viva Summary
- **Dependency spine:** `config` ← `contracts` ← `rag/*` ← `agents/*` ← `scripts/*`.
- `data/` holds inputs (policies, fhir) + the built `chroma/` index + three JSON
  catalogs (`policy_index`, `cases_index`, `retrieval_labels`) each with a
  distinct reader.
- The **loader is the seam**: swapping real CMS data touches only it.
- Removing any one `rag/*` module breaks one pipeline stage; removing `config`
  or `contracts` breaks everything.

## Likely Viva Questions
1. *Why three separate JSON index files?* → different concerns: policy catalog,
   case catalog + decision truth, retrieval truth.
2. *What breaks if `policy_index.json` is deleted?* → loader and router both.
3. *Why `__init__.py` files?* → mark packages for imports.
4. *Why is `data/chroma` gitignored?* → large regenerable binaries; rebuildable
   from source via `build_index.py`.
5. *Which single file do you change to use real CMS docs?* → `loaders.py`.
