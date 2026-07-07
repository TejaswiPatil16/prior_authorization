# 13 — Revision Notes & Final Cheat Sheet (§24, §25)

← [12 Viva Questions](12-viva-questions.md) | [Back to Index](00-INDEX.md)

---
## §24 — Timed revision plans

### ⏱️ 5-minute revision (the absolute core)
- **What:** a RAG **retriever** for medical **prior authorization**; finds the
  exact coverage criteria for a request, cited — does **not** decide.
- **Flow:** BUILD = load→chunk→embed→index. QUERY = embed→route→**Stage B
  (grounding top-k)** + **Stage A (completeness: all provisions)**→package.
- **Signature ideas:** (1) one criterion per chunk; (2) hybrid routing (CPT-exact
  → semantic fallback); (3) two-stage grounding+completeness; (4) cosine on
  normalized MiniLM vectors in ChromaDB; (5) three outcomes APPROVE/DENY/PEND.
- **Money example:** CASE-002 (DENY) and CASE-003 (PEND) retrieve **identically**;
  only evidence differs → proves retrieval ≠ deciding.

### ⏱️ 15-minute revision (add the mechanics)
- **Files:** `config` (settings), `contracts` (6 models), `loaders` (seam),
  `chunker` (Strategy+Factory), `embedder` (cached MiniLM), `vector_store`
  (Chroma facade), `routing` (tiers), `evaluation` (metrics), `policy_retrieval`
  (orchestrator).
- **Chunker:** section-split → **TOP marker starts a chunk, SUB attaches** →
  criteria + exclusions + documentation; Auto = marker→recursive fallback.
- **Vector store:** `hnsw:space=cosine`; metadata scalars only (`-1`/`""`/comma-
  join); `query` (search) vs `get_chunks` (deterministic completeness);
  `score = 1 − distance`.
- **Metrics:** routing_accuracy, recall@k, MRR, completeness_cover;
  recall<100% + completeness=100% explained by top-k ranking vs exhaustive fetch.
- **Invariant:** same embedder + normalization for query and chunks.

### ⏱️ 30-minute revision (add the "why" you'll be grilled on)
- **Why RAG not fine-tune:** private/changing policies, citations, cost,
  hallucination control; re-index on change.
- **Why hybrid:** CPT is exact/explainable/higher-recall; ablation
  (`retrieval_mode="semantic"`) quantifies its value.
- **Why two stages:** ranking can miss a required criterion; Stage A guarantees
  none is dropped.
- **Why `embedding_text` prefix:** disambiguation + recall + self-describing.
- **Why `default_factory=list`:** shared-mutable-default bug.
- **Why `lru_cache` model:** load once (~80MB); huge latency saving.
- **Absent params:** no temperature/top_p/max_tokens (no LLM yet); no
  chunk_overlap (semantic chunking never splits a rule); no score_threshold
  (completeness backstops).
- **Patterns:** Strategy, Factory, Template, effective-Singleton, Adapter/
  Repository, Dependency Injection, DTO, Seam.
- **Security:** secrets in `.env`; synthetic PHI (HIPAA); local-only (no egress).

### ⏱️ 1-hour revision (full depth)
- Do the 30-min set, then read **[05 RAG line-by-line](05-line-by-line-rag.md)**
  and **[12 Q&A](12-viva-questions.md)** A+D groups in full. Re-trace CASE-002 from
  [03](03-code-flow.md#full-trace) out loud without looking. Then quiz yourself on:
  scenarios ([11](11-scenarios-optimization.md)) — chunk size ×2, k=20, swap
  embeddings, delete Chroma, no governing policy. Finish by naming, for each of the
  ~20 files, its purpose + what breaks if removed ([02](02-folder-structure.md)).

---
## §25 — One-page cheat sheet

### The whole flow (one screen)
```
BUILD (once):  policies/*.txt
   → loaders.SyntheticTxtLoader.load()        → list[RawPolicy]
   → chunker.chunk_policy() [Auto→Marker]      → list[PolicyChunk]  (1 criterion/chunk)
   → embedder.embed_texts(embedding_text)      → 384-d unit vectors
   → vector_store.reset_collection + add_chunks→ ChromaDB (cosine, persisted)

QUERY (per request): CASE-*.json
   → request_from_case()                       → PARequest(clinical_text)
   → embedder.embed_query()                    → query_vec (once, reused)
   → routing.route()  [cpt_exact→cpt_multi→semantic]
   → vector_store.query(where=candidates)      → top_matches  (STAGE B = grounding)
   → vector_store.get_chunks(sections=...)     → provisions   (STAGE A = completeness)
   → RetrievalResult(candidates, top_matches, provisions, notes)   [NO decision]
```

### Key functions
| Function | File | Role |
|----------|------|------|
| `chunk_policy` | chunker | text → one-criterion chunks |
| `embed_query`/`embed_texts` | embedder | text → normalized vectors |
| `get_collection`/`query`/`get_chunks`/`add_chunks` | vector_store | Chroma facade |
| `route` | routing | tiered policy selection |
| `request_from_case` | policy_retrieval | FHIR → PARequest |
| `retrieve` | policy_retrieval | orchestrator (Stage A+B) |
| `evaluate` | evaluation | metrics vs labels |

### Key classes
`RawPolicy` (pre-chunk) · `PolicyChunk` (`chunk_id/label/embedding_text`) ·
`RetrievedChunk` (chunk+score) · `PolicyCandidate` (policy+tier) · `PARequest`
(input) · `RetrievalResult` (output: completeness+grounding+notes).

### Key parameters
`top_k=4` · `chunk_max_chars=600` / `chunk_min_chars=200` (recursive only) ·
`max_criteria_inline=12` · `retrieval_mode=hybrid` · `chunk_strategy=auto` ·
`embedding_model=all-MiniLM-L6-v2 (384-d)` · `hnsw:space=cosine`.

### Key formulas
- Cosine: `cos(θ) = A·B / (‖A‖‖B‖)`; normalized ⇒ `= A·B`. Range [−1,1].
- Score from Chroma: `score = 1 − distance`.
- MRR: `mean(1/rank)`; recall@k: `hits_in_topk / n`.

### Architecture summary (one line)
Local, free, offline **retriever**: MiniLM embeddings → ChromaDB (cosine) →
hybrid CPT+semantic routing → two-stage (grounding + completeness) → structured,
cited `RetrievalResult`; LLM decision is a **future** agent.

### Common viva questions (rapid-fire)
- RAG vs fine-tune? · cosine vs Euclidean? · why two stages? · DENY vs PEND? ·
  why prefix `embedding_text`? · why `default_factory=list`? · why no
  chunk_overlap? · what must you do if you change the embedding model? · which
  file swaps in real data? · is this a full RAG system?

### Common mistakes (avoid in the viva)
- Saying it "decides" — it **retrieves**. · Saying it calls an LLM — **not yet**. ·
  Forgetting the **same-embedder invariant**. · Claiming Euclidean — it's
  **cosine**. · Forgetting **`build_index` before query**. · Confusing
  `applicable_criteria` (rules) vs `applicable_provisions` (+exclusions/docs).

### Key definitions (30-second recall)
- **Embedding:** meaning as a vector. **Chunk:** one retrievable idea (a
  criterion). **Grounding:** ranked relevant provisions (Stage B). **Completeness:**
  all provisions (Stage A). **Provenance:** where a chunk came from (for citation).
  **Ablation:** turn a feature off to measure its value (hybrid vs semantic).
  **Seam:** the single swap point for real data (`loaders.py`).

---
## You're ready when you can, cold:
1. Draw the BUILD + QUERY flow from memory.
2. Trace CASE-002 and contrast CASE-003.
3. Justify every design choice with a "why."
4. Name each file's job and what breaks without it.
5. Answer "is this full RAG?" honestly (no — it's the retriever).

← [Back to Index](00-INDEX.md)
