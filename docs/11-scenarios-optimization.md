# 11 — Practical Scenarios & Optimization (§19, §20)

← [10 Patterns/Security/Deploy](10-patterns-security-deploy.md) | Next → [12-viva-questions.md](12-viva-questions.md)

---
## §19 — "What happens if…" scenarios (with the mechanism, not just the outcome)

### What if chunk size doubles? (`chunk_max_chars` 600 → 1200)
- **Only affects the recursive strategy** (marker chunks are boundary-based).
- Fewer, larger chunks. **Risk:** 1200 chars can exceed MiniLM's **256-token
  window** → **silent truncation** → tail text never embedded → lost recall.
- Retrieval gets coarser: a chunk now mixes two ideas, so its embedding is a blur;
  precision drops, and citations point at bigger, less specific spans.
- **Verdict:** neutral-to-harmful here; only helps if the corpus is dense prose
  with no markers.

<a id="k20"></a>
### What if k becomes 20? (`top_k` 4 → 20)
- Stage B returns up to 20 chunks. On a 4–6-chunk policy scoped by `where`, you
  simply get *all* of them → Stage B stops discriminating (returns everything Stage
  A already guarantees).
- **recall@k** trivially → ~100% (everything is in the top-20), but **MRR/precision
  as a ranking signal degrade**, and a future LLM pays for 20 chunks of context.
- **Verdict:** wasteful at this corpus size; k should track "expected relevant
  provisions."

<a id="embeddings"></a>
### What if embeddings change? (swap `all-MiniLM-L6-v2` → `all-mpnet-base-v2`)
- **Dimension changes** 384 → 768 and the whole geometry changes. **You MUST
  rebuild the index** (`build_index.py`) — old vectors are incompatible with new
  query vectors.
- Quality likely ↑ (mpnet is stronger) but **latency ↑ ~3×** and **RAM ↑** (420MB
  model) — may strain an 8GB laptop.
- **Invariant reminder:** query and stored chunks must use the *same* model; mixing
  them yields meaningless similarity.

### What if the vector DB fails / `data/chroma` is deleted?
- `get_collection()` recreates an **empty** collection. Stage B returns `[]`; Stage
  A returns `[]`; routing's CPT tier still works (reads `policy_index.json`), but
  semantic tiers return nothing.
- `run_retrieval.py` guards with `count()==0` → tells you to rebuild.
- **Recovery:** re-run `build_index.py` (idempotent). **Nothing is lost** — the
  index is derived data.

### What if an LLM timeout occurs? (future phase)
- Not applicable now (no LLM). **Design:** wrap the call in a timeout +
  exponential-backoff retry; on exhaustion, **fail to PEND** (route to a human)
  rather than guessing — a safe default in a medical setting. Optionally fall back
  to `llm_provider="none"` rules-only mode.

### What if no context is found? (routing returns no candidates)
- `candidate_ids = []` → `where = None` → Stage B searches **all** policies
  (unscoped) and still returns top-k; Stage A loop is skipped (no provisions).
- Result has empty `applicable_*` and `governing_policy_id = None`. Downstream this
  should become **PEND** ("can't identify governing policy") — never a silent DENY.

### What if the API key expires? (future)
- This phase: no effect (no LLM). `check_env` would still PASS retrieval checks.
- Future: LLM calls 401 → the retry/timeout wrapper should surface a clear error
  and fall back to rules-only or PEND; never crash the request.

---
## §20 — Optimization opportunities

### Current bottlenecks
1. **Model load** (~seconds, ~80MB) — already mitigated by `lru_cache`. In a
   long-running service this is amortized; in per-run CLI it's paid once.
2. **Per-query embedding** — one forward pass per request (CPU). Fine at low
   volume; batch or GPU at scale.
3. **`evaluation.evaluate`** re-runs `retrieve` for every case (re-embeds each
   query) — acceptable for 7 cases, O(N) model calls at scale.

### Performance / memory improvements
- **Cache query embeddings** for repeated identical `clinical_text` (LRU).
- **Precompute + persist** is already done for chunks (build once).
- **Smaller/quantized model** or ONNX runtime for faster CPU inference.
- **`hashlib`-based `chunk_id`** for cross-run-stable ids (also enables true
  upserts instead of full `reset_collection`).

### Scalability
- Beyond single-node Chroma → **server-mode vector DB** (Qdrant/Weaviate) with the
  *same* `vector_store` facade (only that file changes — the seam pays off).
- **Incremental indexing:** upsert changed policies instead of full rebuild.
- **Hierarchical retrieval** for `oversize` policies (>12 criteria) — the
  `max_criteria_inline` flag already marks where this is needed.

### Caching / parallelism / async
- **Caching:** model (done), query embeddings (add), routing index (read once).
- **Parallel:** embed many chunks in batches (sentence-transformers already
  batches); parallelize per-case evaluation with a process pool.
- **Async:** relevant only once FastAPI + LLM calls exist — make LLM/API I/O
  `async` so the server handles many concurrent PA requests; embedding/Chroma are
  CPU/local so run them in a threadpool executor.

### Quality improvements (retrieval accuracy)
- **Re-ranking:** add a cross-encoder over Stage-B top-k to fix the "thin query
  ranks diagnosis criterion first" issue (raises recall@k/MRR).
- **Richer query:** include procedure/observation summaries in `clinical_text`.
- **Score threshold:** drop very weak semantic hits to cut noise.

---
## Viva Summary
- The index is **derived data** — deleting `data/chroma` is fully recoverable via
  `build_index.py`.
- Changing the **embedding model or chunk size** interacts with the **256-token
  window** and **requires a rebuild**.
- Safe failure direction in a medical system is **PEND / human**, never a silent
  DENY.
- Biggest wins: **re-ranking**, **richer queries**, **hashlib ids + upserts**,
  **server-mode vector DB** behind the existing facade.

## Likely Viva Questions
1. *Double the chunk size — consequence?* → truncation risk + coarser retrieval.
2. *k=20 on a 6-chunk policy?* → returns everything; ranking signal lost; wasteful.
3. *Change embeddings — what must you do?* → rebuild the index (dimension/geometry
   change).
4. *Vector DB deleted — data lost?* → no; it's derived; rebuild.
5. *No governing policy found — outcome?* → PEND to a human, never a silent DENY.
6. *Where would you add async?* → LLM/API I/O in the future FastAPI layer.
