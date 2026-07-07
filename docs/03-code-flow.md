# 03 — Complete Code Flow (§3)

← [02 Folder Structure](02-folder-structure.md) | Next → [04-line-by-line-core.md](04-line-by-line-core.md)

---

## 3.1 Entry points

There is no single `main()`. There are **four entry scripts**, each a distinct
journey. For a viva, know that **`build_index.py` must run before any query**.

```mermaid
flowchart TD
    START([You run a script]) --> Q{which script?}
    Q -->|check_env.py| CE[verify environment<br/>PASS/WARN/FAIL]
    Q -->|generate_*.py| GEN[write synthetic data files]
    Q -->|build_index.py| BLD[LOAD → CHUNK → EMBED → INDEX]
    Q -->|run_retrieval.py / demo.py| RUN[per-case retrieve + metrics]

    BLD --> IDX[(ChromaDB persisted)]
    RUN -->|reads| IDX
    GEN -->|writes| DATA[(data/ files)]
    BLD -->|reads| DATA
    RUN -->|reads| DATA
```

## 3.2 BUILD flow — `build_index.py :: main()`

```mermaid
flowchart LR
    A[SyntheticTxtLoader.load] -->|list RawPolicy| B[chunk_policy per policy]
    B -->|list PolicyChunk| C["embed_texts(embedding_text of each chunk)"]
    C -->|list vectors| D[reset_collection]
    D --> E[add_chunks]
    E --> F[(persisted index)]
```

**Function call sequence:**
1. `SyntheticTxtLoader().load()` → `list[RawPolicy]`
2. loop → `chunk_policy(raw)` → `AutoChunkStrategy.chunk()` →
   `MarkerChunkStrategy.chunk()` (falls back to `RecursiveChunkStrategy` only if
   no criteria found)
3. `embed_texts([c.embedding_text() for c in all_chunks])` →
   `get_model().encode(...)`
4. `vector_store.reset_collection()` → fresh Chroma collection
5. `vector_store.add_chunks(collection, chunks, embeddings)` → persisted

## 3.3 QUERY flow — `policy_retrieval.retrieve()`

```mermaid
flowchart TD
    RC[request_from_case case_id] -->|PARequest| RET[retrieve]
    RET --> EQ[embed_query clinical_text]
    EQ --> RO[routing.route]
    RO -->|candidates, method| SB[Stage B: vector_store.query top_k where=candidates]
    RO --> SA[Stage A loop: get_chunks criterion / +exclusion+documentation]
    SA --> GUARD{criteria > max_criteria_inline?}
    GUARD -->|yes| OS[append oversize + note]
    GUARD -->|no| CONT[continue]
    SA --> COND{any has_conditional_logic?}
    COND -->|yes| NOTE[append conditional note]
    SB --> PKG[RetrievalResult]
    SA --> PKG
    OS --> PKG
    NOTE --> PKG
```

## 3.4 Per-function reference (When called · Who calls · Why · In · Out · Side effects · Exceptions)

### `request_from_case(case_id)` — `agents/policy_retrieval.py`
- **When/Who:** at query time, by `evaluate`, `run_retrieval.show_case`,
  `demo._show_case`, tests.
- **Why:** convert a FHIR chart into a `PARequest` deterministically (no LLM).
- **In:** `case_id: str`. **Out:** `PARequest`.
- **Side effects:** reads `cases_index.json` and one `CASE-*.json` from disk.
- **Exceptions:** `StopIteration` if `case_id` not in the index;
  `FileNotFoundError` if files missing; `KeyError` on malformed JSON.

### `retrieve(request, mode, top_k)` — `agents/policy_retrieval.py`
- **When/Who:** the core query; called by `evaluate`, scripts, tests.
- **Why:** orchestrate routing + Stage A + Stage B.
- **In:** `PARequest`, optional `mode`, optional `top_k`. **Out:** `RetrievalResult`.
- **Side effects:** opens Chroma collection; runs the embedding model.
- **Exceptions:** propagates model/Chroma errors; empty index → empty results
  (Stage B) but no crash.

### `route(request, collection, query_vec, mode)` — `rag/routing.py`
- **When/Who:** inside `retrieve`.
- **Why:** pick governing policy; tiered for reliability.
- **In:** request, collection, query vector, mode. **Out:**
  `(list[PolicyCandidate], method_str)`.
- **Side effects:** reads `policy_index.json`; may run a vector query (semantic tier).
- **Exceptions:** none raised deliberately; missing index file → `[]`.

### `embed_query(text)` / `embed_texts(texts)` — `rag/embedder.py`
- **When/Who:** query time (`retrieve`, `route` semantic) and build time
  (`build_index`, `demo`, tests).
- **Why:** convert text to vectors with the *same* model both sides.
- **In:** string / list of strings. **Out:** vector / list of vectors.
- **Side effects:** first call downloads (~80MB) & loads the model, then caches.
- **Exceptions:** network/model-load error on first offline run (tests *skip* on this).

### `vector_store.query(collection, query_vec, top_k, where)`
- **Why:** nearest-neighbour semantic search (Stage B / semantic routing).
- **In:** collection, vector, k, optional metadata filter. **Out:**
  `list[RetrievedChunk]` (score = 1 − distance).
- **Exceptions:** Chroma raises if collection missing; empty collection → empty lists.

### `vector_store.get_chunks(collection, policy_id, sections)`
- **Why:** deterministic completeness fetch (Stage A) — *no* vector search.
- **In:** collection, policy id, optional section filter. **Out:**
  sorted `list[PolicyChunk]`.

### `chunk_policy(raw, strategy)` → strategy `.chunk(raw)`
- **Why:** produce citable one-criterion chunks. **In:** `RawPolicy`. **Out:**
  `list[PolicyChunk]`. **Side effects:** none (pure).

### `evaluate(mode, labels_path, top_k)` — `rag/evaluation.py`
- **Why:** score retrieval vs ground truth. **In:** mode, optional paths.
  **Out:** dict of metrics + per-case. **Side effects:** runs `retrieve` for
  every labelled case (so it hits the model + Chroma repeatedly).

<a id="full-trace"></a>
## 3.5 Full line-level trace — CASE-002 (DENY)

| Step | Call | Concrete value |
|------|------|----------------|
| 0 | `request_from_case("CASE-002")` | reads `CASE-002.json`; CPT `22612`; one Condition "Spondylolisthesis, lumbar region" |
| | builds `PARequest` | `clinical_text = "Lumbar spinal fusion. Diagnoses: Spondylolisthesis, lumbar region."` |
| 1 | `embed_query(clinical_text)` | 384-float unit vector `Q` |
| 2 | `route(...)` | `policy_index.json`: only `LCD-PA-001` lists CPT `22612` → `len(matches)==1` → **cpt_exact**, candidate `LCD-PA-001` score 1.0 |
| 3 | Stage B `query(Q, k=4, where={"policy_id":"LCD-PA-001"})` | 4 nearest chunks of LCD-PA-001 with scores; diagnosis criterion often ranks first |
| 4 | Stage A `get_chunks(..., ["criterion"])` and `[..., "exclusion","documentation"]` | Criteria 1,2,3,4 + Exclusion + Documentation. 4 ≤ 12 → not oversize; no conditional flag on this clean policy → no note |
| 5 | build `RetrievalResult` | candidates=[LCD-PA-001], method="cpt_exact", top_matches=4, applicable_criteria=4, provisions=6, notes=[] |
| 6 | *(future)* Decision Agent | reads Criterion 2 (≥6 months therapy) vs chart's 2 months → **DENY** |

**Contrast CASE-003 (PEND):** identical retrieval, but chart has *no* therapy
record → future agent can't evaluate Criterion 2 → PEND. *Same retrieval,
different evidence.* This proves "retrieval ≠ deciding."

---

## Viva Summary
- Four entry scripts; **build before query**.
- BUILD = load→chunk→embed→index; QUERY = embed→route→(Stage B + Stage A)→package.
- `retrieve()` is the orchestrator; it makes **no decision**.
- The CASE-002 vs CASE-003 trace is the money example.

## Likely Viva Questions
1. *What is the entry point?* → No single one; the relevant script. Build index
   first.
2. *Walk me through one request.* → Use the CASE-002 table above.
3. *Where is the query vector reused?* → Embedded once in `retrieve`; used by both
   routing (semantic tier) and Stage B.
4. *What exception if a case id is wrong?* → `StopIteration` from
   `next(... if c["case_id"]==case_id)`.
