# 09 — RAG Deep Dive + Vector Store + Prompts + APIs (§9, §10, §11, §12)

← [08 Libraries](08-libraries.md) | Next → [10-patterns-security-deploy.md](10-patterns-security-deploy.md)

---
## 9.1 The RAG stages — theory + how THIS project implements each

**Analogy for the whole pipeline:** RAG is an *open-book exam*. Chunking = tabbing
the textbook into findable sections. Embedding = writing each tab's meaning as a
coordinate. Vector DB = the index that finds tabs fast. Retrieval = flipping to
the right tabs. The LLM = the student who then writes the answer *using only the
open pages*.

| RAG stage | Theory (why needed) | This project |
|-----------|--------------------|--------------|
| **Document loading** | get raw knowledge into the system | `loaders.SyntheticTxtLoader` → `RawPolicy`; stubs for HTML/PDF |
| **Cleaning** | remove markup/noise so embeddings are meaningful | enforced by the "cleanliness contract" (loader guarantees clean UTF-8); `_normalize` collapses whitespace |
| **Chunking** | split so each unit is one retrievable idea | `chunker`: one criterion per chunk (marker/recursive/auto) |
| **Embeddings** | turn meaning into vectors for similarity | `embedder` + MiniLM, **normalized** |
| **Vector DB** | store + fast nearest-neighbour search | ChromaDB, cosine, persisted |
| **Similarity search** | find nearest chunks to the query | `vector_store.query` (HNSW) |
| **Retriever** | orchestrate routing + search + assembly | `routing` + `policy_retrieval.retrieve` |
| **Prompt template** | frame retrieved context for the LLM | **not yet** (no LLM this phase) |
| **LLM** | generate the answer | **not yet** (future decision agent) |
| **Response generation** | produce the final output | this phase outputs a **structured `RetrievalResult`**, not prose |
| **Context window** | the LLM's input budget | managed *proactively*: `max_criteria_inline` flags oversize policies before they'd blow a context window |
| **Hallucination** | model inventing facts | mitigated **structurally**: every unit is grounded + cited; the future LLM will be constrained to retrieved text |
| **Re-ranking** | reorder hits for precision | **not implemented**; a cross-encoder re-ranker is a documented improvement |
| **Evaluation** | measure retrieval quality | `evaluation`: routing/recall@k/MRR/completeness |
| **Metadata** | filter + cite + audit | rich per-chunk metadata (policy, section, codes, strategy) |
| **Tokenization** | text → model tokens | internal to MiniLM (WordPiece, 256 cap) — the reason for `chunk_max_chars` |

### Why each step matters (one line each)
- **Chunking** — the #1 lever; a rule split across chunks can never be retrieved
  cleanly. *"Chunk boundaries matter more than the search step."*
- **Embedding normalization** — makes cosine = dot product and pairs with Chroma's
  cosine space (the invariant).
- **Same embedder both sides** — query and docs must share geometry.
- **Metadata** — enables hybrid routing (filter before ranking) and citations.
- **Two-stage retrieval** — grounding (top-k) *and* completeness (all provisions).

## 9.2 Hybrid retrieval (the project's signature technique)

**Analogy:** Finding a law. First you look up the exact statute number (CPT code →
deterministic). Only if there's no number do you search by description (semantic).

```mermaid
flowchart TD
    Q[PARequest] --> M{retrieval_mode}
    M -->|semantic| S1[semantic ranking of all policies]
    M -->|hybrid| CPT{CPT matches in index?}
    CPT -->|exactly 1| E[cpt_exact score 1.0]
    CPT -->|several| MU[cpt_multi all matches]
    CPT -->|none| SF[semantic_fallback]
```
- **Why hybrid beats pure-semantic:** CPT is an exact, structured key → no
  ambiguity, fully explainable, and (per the ablation) higher recall. Semantic is
  the safety net for unmapped codes.

## 9.3 Grounding vs Completeness (say this precisely)
- **Stage B (grounding)** = `vector_store.query` top-k *within* candidates →
  "which provisions most relate to the patient's facts," ranked with scores.
- **Stage A (completeness)** = `vector_store.get_chunks` → *every* provision of the
  candidate, deterministically. Guarantees the decision agent can check them all.
- **Why both:** ranking can miss a required criterion; completeness never does.
  Ranking tells you *relevance*; completeness gives a *guarantee*.

---
## §11 — Vector store / database deep dive

### Storage & schema
- **Persistence:** `PersistentClient(path=data/chroma)` → SQLite (`chroma.sqlite3`)
  for metadata/documents + per-collection **HNSW** binaries (`data_level0.bin`,
  `length.bin`, `link_lists.bin`, `header.bin`).
- **Per-chunk record:** `id` (`chunk_id()`), `embedding` (384 floats), `document`
  (raw text), `metadata` (policy_id, policy_title, policy_type, section,
  criterion_no, cpt_codes, covered_icd10, source_file, chunk_strategy, marker_style,
  has_conditional_logic).
- **Schema constraint:** metadata values must be **scalars** → lists comma-joined,
  `None`→`-1`/`""` (see `_to_meta`/`_from_meta`).

### Index & similarity
- **HNSW** (Hierarchical Navigable Small World) = a graph index giving
  approximate-NN in ≈ O(log N) instead of brute-force O(N).
- **Cosine similarity** (used): `cos(θ) = (A·B)/(‖A‖‖B‖)`. With **normalized**
  vectors ‖A‖=‖B‖=1, so `cos = A·B`. Range [−1,1]; higher = more similar.
- **Euclidean (L2) distance** (Chroma default, *not* used): `√Σ(Aᵢ−Bᵢ)²`. Wrong
  here because it weights magnitude; we care about direction/meaning. This is why
  `metadata={"hnsw:space":"cosine"}` is set explicitly.
- **Distance→score:** Chroma returns cosine **distance** `= 1 − cosine_similarity`;
  code recovers `score = 1 − dist`.

### Metadata filtering
- `where={"policy_id": pid}` (Stage B scope, single candidate).
- `where={"policy_id":{"$in": ids}}` (multi-candidate scope).
- `where={"$and":[{"policy_id":pid},{"section":{"$in":sections}}]}` (Stage A).
- **Why filter before ranking:** cheaper + more accurate — you only rank the
  relevant policy's chunks.

---
## §12 — Prompt engineering
**There are no LLM prompts in this phase** — a fact to state confidently. The
project reaches only the *retrieval* boundary. So "prompt engineering" here means
**query construction** and, for the future, prompt-injection defenses:

- **The query prompt** = `clinical_text = f"{service}. Diagnoses: {dx}."` built in
  `request_from_case`. **Why this shape:** compact, factual, embeds well; puts the
  requested service first (the strongest routing signal), diagnoses second.
  **Improvement:** include procedure/observation summaries to enrich weak queries
  (would raise recall@k where a thin diagnosis-only query currently ranks the wrong
  criterion first).
- **Future decision-agent prompt (what you'd design):** a **system role** ("You are
  a utilization-review assistant; decide only from the provided criteria; cite
  each"), the **retrieved provisions** as context, the **patient evidence**, and a
  **strict output schema** (APPROVE/DENY/PEND + per-criterion citations).
  **temperature 0** for determinism.
- **Prompt-injection protection (design answer):** policy text is trusted (your
  own corpus), but patient free-text (e.g. an Observation note) is **untrusted** —
  it must be delimited/escaped and never allowed to override system instructions
  ("ignore previous instructions…"). Keep evidence in a clearly fenced data
  section; validate the LLM's output against the Pydantic schema.

---
## §10 — API calls
**No external API calls exist in this phase.** Everything (embeddings, vector
search) is **local and in-process**. This is a deliberate cost/privacy/offline
choice. For completeness, the *future* API surface:

| Future API | Request | Auth | Rate limits | Failure handling (to add) |
|-----------|---------|------|-------------|---------------------------|
| Gemini (decision agent) | criteria + evidence prompt | `GEMINI_API_KEY` (env) | free-tier RPM/TPM caps | timeout + exponential-backoff retry; fall back to `llm_provider="none"` rules-only |
| OpenAI (alt) | same | `OPENAI_API_KEY` | tier limits | same |

- **Interview:** *Does this project call any API?* → No — local embeddings + local
  Chroma. The LLM API is scaffolded (`google-generativeai`, keys in config) for a
  later phase. Saying this crisply shows you understand the phase boundary.

---
## Viva Summary
- Map every RAG stage to a file; know which stages are **not yet built** (prompt,
  LLM, re-ranking) and why.
- **Hybrid = CPT-first, semantic-fallback**; **two-stage = grounding +
  completeness**.
- Vector store: Chroma, **cosine on normalized vectors**, HNSW, scalar metadata,
  `score = 1 − distance`.
- **No prompts, no external APIs yet** — local by design.

## Likely Viva Questions
1. *Cosine vs Euclidean — which and why?* → cosine, because vectors are normalized
   and we compare meaning (direction), not magnitude.
2. *How do you prevent hallucination?* → structural grounding + citations now;
   constrain the future LLM to retrieved text + schema-validated output.
3. *What is HNSW?* → approximate-NN graph index, ~O(log N) search.
4. *Where would re-ranking go?* → after Stage B, a cross-encoder re-scores top-k.
5. *How would you defend against prompt injection from patient notes?* → treat
   patient free-text as untrusted, fence it, validate output schema.
