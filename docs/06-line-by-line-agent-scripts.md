# 06 — Line-by-Line: Agent, Scripts, Tests (§4, §5)

← [05 RAG](05-line-by-line-rag.md) | Next → [07-parameters.md](07-parameters.md)

---
## `agents/policy_retrieval.py` — Agent 1 (the orchestrator)

```python
import json
from pathlib import Path
from pa_system.core.config import settings
from pa_system.core.contracts import PARequest, RetrievalResult
from pa_system.rag import routing, vector_store
from pa_system.rag.embedder import embed_query
```
- Imports the pieces it orchestrates. **Note it imports abstractions** (routing,
  vector_store, embed_query), not their internals — clean layering.

### `request_from_case(case_id)`
```python
def request_from_case(case_id: str) -> PARequest:
    fhir_dir = Path(settings.fhir_dir)
    cases = json.loads((fhir_dir / "cases_index.json").read_text(encoding="utf-8"))
    case = next(c for c in cases if c["case_id"] == case_id)
    bundle = json.loads((fhir_dir / case["file"]).read_text(encoding="utf-8"))
```
- Load the case catalog; **`next(gen)`** grabs the first matching case (raises
  `StopIteration` if none — an implicit "not found"). Load that case's FHIR bundle.

```python
    diagnoses, icd10 = [], []
    for entry in bundle.get("entry", []):
        r = entry.get("resource", {})
        if r.get("resourceType") == "Condition":
            coding = r.get("code", {}).get("coding", [{}])[0]
            if coding.get("display"): diagnoses.append(coding["display"])
            if coding.get("code"):    icd10.append(coding["code"])
```
- **Walk the FHIR Bundle's `entry` list**, keep only `Condition` (diagnosis)
  resources, pull the first `coding`'s `display` (human text) and `code` (ICD-10).
- **`.get(..., [{}])[0]`** — defensive: default to a list with one empty dict so
  `[0]` never `IndexError`s and `.get` on it is safe.
- **Why only Conditions:** the query text is built from the service + diagnoses;
  other resources (evidence) are for the *decision* agent, not retrieval.

```python
    service = case["requested_service"]["display"]
    dx = "; ".join(diagnoses) if diagnoses else "none documented"
    return PARequest(case_id=case_id, cpts=[case["requested_service"]["cpt"]],
        requested_service=service, icd10=icd10,
        clinical_text=f"{service}. Diagnoses: {dx}.")
```
- Build the `PARequest`. **`clinical_text`** = `"<service>. Diagnoses: <dx>."` —
  **deterministic, no LLM**. This is the string that gets embedded.
- **Why deterministic:** reproducible, free, debuggable; an LLM summary can
  replace it later via the same field without changing anything downstream.
- **Interview:** *Why build the query from FHIR by hand instead of an LLM?* →
  Phase-2 wants a controlled, reproducible query; the interface (`clinical_text`)
  is stable so an LLM can slot in later.

### `retrieve(request, mode, top_k)` — the pipeline
```python
def retrieve(request, mode=None, top_k=None):
    mode = mode or settings.retrieval_mode
    top_k = top_k or settings.top_k
    collection = vector_store.get_collection()
    query_vec = embed_query(request.clinical_text)
```
- Resolve defaults (`or` short-circuit). Open the collection. **Embed the query
  once** — reused by routing (semantic) and Stage B. *(Efficiency + consistency.)*

```python
    candidates, method = routing.route(request, collection, query_vec, mode=mode)
    candidate_ids = [c.policy_id for c in candidates]
```
- Route → candidate policies + which tier fired.

```python
    where = {"policy_id": {"$in": candidate_ids}} if candidate_ids else None
    if where and len(candidate_ids) == 1:
        where = {"policy_id": candidate_ids[0]}
    top_matches = vector_store.query(collection, query_vec, top_k, where=where)
```
- **Stage B (grounding):** semantic top-k **scoped to the candidate policies**
  (`$in` filter). The single-candidate branch uses the simpler `{key: value}`
  form (Chroma prefers it; avoids a needless `$in`).
- **Why scope:** searching only inside the governing policy yields cleaner
  ranking than across all policies.

```python
    applicable_criteria, applicable_provisions, oversize, notes = [], [], [], []
    for pid in candidate_ids:
        criteria = vector_store.get_chunks(collection, pid, sections=["criterion"])
        provisions = vector_store.get_chunks(collection, pid, sections=["criterion", "exclusion", "documentation"])
        applicable_criteria.extend(criteria)
        applicable_provisions.extend(provisions)
```
- **Stage A (completeness):** for each candidate, fetch **all** criteria and all
  provisions (criteria + exclusions + documentation) — deterministic, no ranking.
- **Why two fetches:** `applicable_criteria` (just rules) is convenient for the
  decision agent; `applicable_provisions` adds exclusions/docs (DENY/PEND levers).

```python
        if len(criteria) > settings.max_criteria_inline:
            oversize.append(pid)
            notes.append(f"{pid}: {len(criteria)} criteria exceed inline limit "
                         f"({settings.max_criteria_inline}) — needs hierarchical/HITL handling.")
        if any(c.has_conditional_logic for c in provisions):
            notes.append(f"{pid}: conditional logic detected (if/unless/and-or) — "
                         f"flat criteria evaluation may be insufficient.")
```
- **Scale guard:** flag policies with too many criteria (don't dump a huge blob
  downstream). **Conditional flag:** warn that nested "if/unless/and-or" logic is
  present but **only flagged, not resolved** here (a Phase-3 job).
- **Why flag not fix:** honest scope boundary; the decision agent must interpret
  conditional structure.

```python
    return RetrievalResult(request=request, candidate_policies=candidates,
        routing_method=method, applicable_criteria=applicable_criteria,
        applicable_provisions=applicable_provisions, top_matches=top_matches,
        oversize_policies=oversize, notes=notes)
```
- Package everything; **return, do not decide.** That discipline is the point of
  the phase.

---
## `scripts/build_index.py` (block-level)

```python
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
```
- **The bootstrap every script uses:** put `src/` on the import path so
  `pa_system` imports work when run from the project root. **If removed:**
  `ModuleNotFoundError: pa_system`.
- **Interview:** *Why manipulate `sys.path`?* → the package lives under `src/`
  (src-layout); this makes it importable without installing the package.

```python
def main():
    policies = SyntheticTxtLoader().load()
    all_chunks = []
    for raw in policies:
        chunks = chunk_policy(raw)
        crit = sum(c.section == "criterion" for c in chunks)
        all_chunks.extend(chunks)
        ...print counts...
    if not all_chunks:
        return 1
    embeddings = embed_texts([c.embedding_text() for c in all_chunks])
    collection = vector_store.reset_collection()
    vector_store.add_chunks(collection, all_chunks, embeddings)
    return 0
```
- **LOAD → CHUNK (+count criteria) → EMBED (`embedding_text`, not bare text) →
  reset → INDEX.** `sum(bool)` counts criteria. `return 1/0` = process exit code.
- **Why `embedding_text()`:** embeds the policy-prefixed text (see
  [contracts](04-line-by-line-core.md)). **Why `reset_collection`:** idempotent
  rebuild.
- `sys.exit(main())` propagates the exit code (CI can gate on it).

---
## `scripts/run_retrieval.py` (block-level)
- **Arg parsing:** `--mode hybrid|semantic|both`, `--quiet`.
- **Sanity gate:** if `get_collection().count()==0` → tell user to build first.
- **`show_case`:** prints query, routing (`method → candidates`), top-k with
  scores, applicable criteria, notes.
- **`show_metrics`:** calls `evaluation.evaluate(mode)` and prints the 4 numbers.
- **Default runs both modes** → the hybrid-vs-semantic **ablation** side by side.

## `scripts/demo.py` (block-level)
- Same engine + a narrated "beats" wrapper with terminal colors
  (`_enable()` turns ANSI on cross-platform, off when piped).
- **`MESSY_POLICY`** constant = a deliberately messy real-CMS-style snippet
  (numbered + lettered + bullets + "unless") used in `beat_real_cms` to *prove*
  the chunker survives real structure.
- **`beat_grounding_not_deciding`** shows CASE-002 (DENY) and CASE-003 (PEND) get
  **identical retrieval** — the headline argument that retrieval ≠ deciding.

## `scripts/check_env.py` (block-level)
- Prints **PASS/WARN/FAIL** for: Python ≥3.10, data present, config loads, API
  key set (WARN if not — fine this phase), and each package importable.
- `results` dict tallies counts; **exit code 1** if any FAIL (CI gate).
- **Why WARN vs FAIL:** WARN = needed only in later phases (e.g. Gemini key);
  FAIL = blocks now.

## `scripts/generate_policies.py` / `generate_fhir.py`
- Pure standard-library writers of the synthetic corpus. Key points for viva:
  - **`generate_fhir.py`** uses a **fixed `TODAY = date(2026,6,1)`** so
    `months_ago(n)` dates are **reproducible** (no flaky "current date" data).
  - Helper builders (`patient`, `condition`, `procedure`, …) emit minimal **FHIR
    resources**; `bundle()` wraps them as `{"entry":[{"resource": r}, ...]}`.
  - The 7 cases are **hand-engineered** to hit 3 APPROVE / 2 DENY / 2 PEND and
    each writes its `expected_outcome` = the **ground truth**.
  - **CASE-002 vs CASE-003:** same diagnosis/imaging; 002 has a "2 months
    therapy" observation (clear violation → DENY), 003 has *no* therapy record
    (missing → PEND). Retrieval identical; evidence differs.

---
## `tests/` (block-level)

### `test_chunker.py`
- `test_synthetic_policy_yields_discrete_criteria` — LCD-PA-001 → **exactly 4
  criteria** + exclusion + documentation; criteria numbered 1–4 (not one blob).
- `test_messy_real_cms_snippet_does_not_collapse` — the messy snippet → **3
  numbered criteria** (not 1 blob, not exploded per bullet), criterion 1 keeps its
  lettered sub-items, criterion 2's "unless" sets `has_conditional_logic`,
  exclusion captured. **This is the chunker's real-CMS proof.**

### `test_retrieval.py`
- **Fixture `built_index`** builds a fresh index once; **`pytest.skip`** if the
  model/Chroma can't load (offline first run) — the suite stays green without a
  network.
- `test_cpt_routing_is_deterministic` — pure: CPT `22612` exists under a policy.
- `test_case002_routes_and_retrieves_criterion2` — CASE-002 → `cpt_exact` →
  `LCD-PA-001`; all 4 criteria (incl. deciding #2) present.
- `test_semantic_mode_still_finds_a_policy` — semantic mode returns ≥1 candidate.
- **Interview:** *Why skip instead of fail on missing model?* → environment
  independence; a network/model gap isn't a code defect.

---
## Viva Summary
- The agent is a **thin orchestrator**: embed once → route → Stage B (scoped
  top-k) → Stage A (all provisions) → flags → package. **No LLM, no decision.**
- Scripts share the `sys.path` bootstrap and return exit codes.
- Tests prove chunking correctness (incl. messy CMS) and routing/retrieval, and
  **skip gracefully** when the model is unavailable.

## Likely Viva Questions
1. *Why embed the query only once?* → reused by routing + Stage B; efficiency +
   consistency.
2. *Why scope Stage B to candidates?* → cleaner ranking within the governing policy.
3. *Why does the agent flag but not resolve conditional logic?* → scope boundary;
   the decision agent handles it.
4. *Why fixed `TODAY` in the FHIR generator?* → reproducible relative dates.
5. *Why do retrieval tests skip offline?* → separate environment failure from code
   failure.
