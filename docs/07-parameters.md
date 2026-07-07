# 07 — Every Parameter, Constant, Boolean & Env Var (§7)

← [06 Agent & Scripts](06-line-by-line-agent-scripts.md) | Next → [08-libraries.md](08-libraries.md)

> For each: **what · why this value · default meaning · alternatives · effect of
> change · real-world impact · interview hook.** Note up front: **there is NO
> `temperature`, `top_p`, `max_tokens`, `chunk_overlap`, or `score_threshold` in
> this codebase yet** — because no LLM is called and chunking is *marker-based*,
> not fixed-window. Being able to say "we don't use those, and here's why" is a
> strong viva answer, so each is covered below as "absent — why."

---
## Config parameters (`core/config.py`)

<a id="top_k"></a>
### `top_k = 4`
- **What:** how many chunks the semantic search returns (Stage B) and the base
  fan-out in semantic routing.
- **Why 4:** policies here have ~4–6 provisions; 4 grounds the answer without
  dragging in irrelevant criteria. Small corpus → small k.
- **Alternatives:** 3 (tighter), 8–10 (more recall, more noise).
- **Effect of ↑ (e.g. 20):** on a 6-chunk policy you'd just return everything →
  Stage B stops adding signal over Stage A; more tokens for a future LLM; recall@k
  trivially rises but precision falls. See [scenarios](11-scenarios-optimization.md#k20).
- **Effect of ↓ (1):** you might miss the deciding criterion in the ranked view
  (completeness still saves you via Stage A).
- **Interview:** *How would you choose k?* → tune on `recall@k` vs noise using the
  eval harness; k ≈ expected number of relevant provisions.

### `chunk_min_chars = 200`
- **What:** minimum chunk size in the **recursive** strategy; fragments below it
  are merged forward.
- **Why 200:** below ~200 chars a chunk is often context-poor (a stray line) and
  embeds noisily.
- **Effect of ↑:** fewer, larger chunks → coarser retrieval. **↓:** tiny chunks →
  diluted, ambiguous embeddings.
- **Note:** only affects the recursive path; marker chunks (the norm here) ignore
  it.

### `chunk_max_chars = 600`
- **What:** upper bound for recursive chunks; long paragraphs split on sentence
  boundaries to stay under it.
- **Why 600:** comfortably inside the embedder's context, keeps a chunk to a
  single idea. `all-MiniLM-L6-v2` truncates at 256 word-pieces (~1000+ chars), so
  600 chars stays safely un-truncated.
- **Effect of ↑ (1200):** chunks may exceed the model's 256-token window → **silent
  truncation** → tail text isn't embedded → lost recall. **↓ (200):** over-
  fragmentation.
- **Interview:** *What limits chunk size?* → the embedding model's max sequence
  length (256 tokens here); exceed it and text is truncated.

### `max_criteria_inline = 12`
- **What:** above this criterion count, a policy is flagged **oversize** (audit
  note; a future phase does hierarchical/human-in-the-loop handling).
- **Why 12:** heuristic — beyond a dozen criteria, dumping them all inline to a
  downstream LLM is unwieldy/expensive.
- **Effect of ↑:** big policies pass silently (risk of huge context). **↓:** more
  policies flagged (more caution).

### `retrieval_mode = "hybrid"` (string switch)
- **What:** `"hybrid"` = CPT routing + semantic; `"semantic"` = pure semantic
  (ablation, no CPT routing).
- **Why hybrid default:** deterministic CPT match is exact + explainable and
  empirically higher recall (the ablation proves it).
- **Effect of `"semantic"`:** routing may pick the wrong policy when texts are
  similar → lower routing accuracy/recall. That's the point — it quantifies CPT
  routing's value.

### `chunk_strategy = "auto"` (string switch)
- **What:** `auto` (marker→recursive fallback) / `marker` / `recursive`.
- **Why auto:** best of both — precise on structured docs, graceful on prose.
- **Effect of `recursive`:** even clean policies get window-split → criteria lose
  their `criterion_no` and citations degrade.

### `embedding_model = "all-MiniLM-L6-v2"` (string)
- **What:** the sentence-transformers model. **Implied dimension = 384.**
- **Why:** 80MB, CPU-fast, free, offline, strong for short text. Fits an 8GB
  laptop (a hard project constraint).
- **Alternatives:** `all-mpnet-base-v2` (768-dim, better quality, ~3× slower,
  420MB); OpenAI `text-embedding-3-small` (API, costs money, data leaves machine).
- **Effect of change:** you **must rebuild the index** — different dimension and
  geometry; query and stored vectors must share the model. See [scenarios](11-scenarios-optimization.md#embeddings).
- **Interview:** *Why a local embedding model?* → cost, privacy (no PHI leaves the
  box), offline; quality is sufficient for policy text.

### `collection_name = "cms_policies"` (string)
- **What:** Chroma collection ("table") name. **Effect of change:** points at a
  different/empty collection → must rebuild.

### `chroma_dir`, `policies_dir`, `fhir_dir` (paths)
- Derived from `PROJECT_ROOT`. **Why derived:** portability; run from any CWD.

### `llm_provider="gemini"`, model ids, API keys
- **What:** LLM wiring for **later phases**; not called now.
- **`gemini_model="gemini-2.5-flash"`** — fast, cheap, free-tier; good for
  high-volume decision drafting. **`openai_model="gpt-4o-mini"`** — the OpenAI
  fallback. **Keys default `""`** = "not set" (safe).
- **Effect:** none this phase. **Interview:** *Why Flash-class model?* →
  cost/latency for many PA cases; the task is constrained by retrieved context so
  a small model suffices.

---
## The "expected but absent" LLM/RAG parameters (know these cold)

| Parameter | Status here | Why absent / what it *would* control |
|-----------|-------------|--------------------------------------|
| `temperature` | absent | LLM randomness (0 = deterministic). A decision agent should use **0** for reproducible, auditable rulings. |
| `top_p` | absent | Nucleus sampling; alternative to temperature. Would also be low for determinism. |
| `max_tokens` | absent | Cap on LLM output length. Would bound the decision explanation. |
| `chunk_overlap` | absent | Overlap between fixed-window chunks. **Not needed** because marker chunking respects semantic boundaries — no rule is split, so no overlap to stitch it back. |
| `score_threshold` | absent | Minimum similarity to accept a hit. Here we take top-k unconditionally; completeness (Stage A) is the safety net. Could be added to drop weak matches. |
| `k` (retriever) | present as `top_k=4` | number of results. |
| `batch_size` | implicit | `model.encode(list)` batches internally; not exposed. |
| `retries`/`timeouts` | absent | No network calls (local model + local DB) → nothing to retry/time-out yet. Needed once the LLM API is wired. |
| `cache` values | `lru_cache(maxsize=1)` | caches the embedding model (one instance). |

- **Interview (very likely):** *Why no `chunk_overlap`?* → Overlap is a crutch for
  fixed-size windowing that can cut a sentence/rule in half. This project chunks on
  **semantic boundaries** (one criterion per chunk), so a rule is never split and
  overlap is unnecessary.
- **Interview:** *What temperature would the decision agent use?* → 0 (or near-0)
  for deterministic, auditable, reproducible decisions.

---
## Notable numeric/string/boolean constants in code

| Location | Value | Meaning |
|----------|-------|---------|
| `contracts.chunk_id` | `% 100000` | shortens the text-hash suffix; collision space of 100k |
| `chunker._is_heading` | `len(s) <= 60`, `> 0.8` | heading = short (<60 chars) + >80% uppercase letters |
| `chunker._criteria_from_prose` | `>= 40` | min prose-sentence length to count as a requirement |
| `vector_store._to_meta` | `-1` | sentinel for "no criterion number" (Chroma can't store None) |
| `routing._semantic_candidates` | `limit=3`, `-2.0`, `limit*3` | top-3 policies; score floor below −1; fan-out |
| `embedder` | `normalize_embeddings=True` | unit vectors → cosine = dot product |
| `vector_store` | `"hnsw:space":"cosine"` | correct metric for normalized embeddings |
| `generate_fhir` | `TODAY=date(2026,6,1)`, `30*n` | fixed clock; ~30-day months for reproducible data |
| `check_env` | `(3,10)` / `(3,9)` | Python version PASS/WARN thresholds |

---
## Environment variables (`.env`)
- **`LLM_PROVIDER`**, **`GEMINI_API_KEY`**, **`GEMINI_MODEL`**, **`OPENAI_API_KEY`**,
  **`OPENAI_MODEL`**, plus any field name uppercased (pydantic-settings maps
  `gemini_api_key` ⇄ `GEMINI_API_KEY`, case-insensitively).
- **Why env, not code:** secrets stay out of git; swapping provider = edit `.env`,
  not source. **Effect of a wrong/absent key this phase:** none (no LLM calls);
  `check_env` just WARNs.

---
## Viva Summary
- The only tuned knobs that matter now: **`top_k=4`**, **`chunk_max/min_chars`**
  (recursive only), **`retrieval_mode`**, **`embedding_model`** (→ 384-dim,
  rebuild on change), **`max_criteria_inline=12`**.
- You must explain **why classic RAG params (overlap, threshold, temperature) are
  absent** — semantic chunking + no LLM yet.

## Likely Viva Questions
1. *Why `top_k=4`?* → matches provisions-per-policy; small corpus.
2. *Why no `chunk_overlap`?* → semantic (marker) chunking never splits a rule.
3. *What breaks if you change the embedding model without rebuilding?* → query and
   stored vectors mismatch → garbage similarity.
4. *What bounds chunk size?* → the embedder's 256-token window; exceeding it
   silently truncates.
5. *Temperature for the decision agent?* → ~0 for determinism/auditability.
