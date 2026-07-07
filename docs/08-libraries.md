# 08 — Every Library Explained (§8)

← [07 Parameters](07-parameters.md) | Next → [09-rag-deep-dive.md](09-rag-deep-dive.md)

> For each: **belongs to · purpose · why this over alternatives · advantages ·
> disadvantages · methods used here · interview hook.**

---
## `sentence-transformers` (3.0.1)
- **What:** library of pretrained transformer models that map text → dense
  vectors (embeddings). Built on PyTorch + HuggingFace.
- **Purpose here:** produce the 384-dim embeddings for chunks and queries
  (`all-MiniLM-L6-v2`).
- **Why over alternatives:** runs **locally, free, offline**; no PHI leaves the
  machine; fits 8GB. Alternatives: OpenAI/Cohere embedding APIs (cost, network,
  data-egress), raw HuggingFace `transformers` (more boilerplate to pool tokens).
- **Advantages:** great quality/size ratio; one-line `.encode`; built-in
  normalization + batching. **Disadvantages:** pulls in PyTorch (~big install);
  256-token cap; CPU inference slower than GPU.
- **Methods used:** `SentenceTransformer(model_name)`, `.encode(texts,
  normalize_embeddings=True, convert_to_numpy=True)`.
- **Interview:** *What is a sentence embedding?* → a fixed-length vector capturing
  a text's meaning so semantic similarity ≈ vector closeness. *Why MiniLM?* →
  distilled, small, fast, good enough.

## `chromadb` (0.5.3)
- **What:** an open-source embedding/vector database. Stores vectors + documents +
  metadata; does approximate nearest-neighbour search (HNSW).
- **Purpose here:** persist chunk vectors and answer "nearest chunks to this query
  vector," with metadata filtering.
- **Why over alternatives:** **local, free, in-process, zero-ops**, persists to a
  folder. Alternatives: FAISS (fast but no metadata/persistence layer of its own),
  Pinecone/Weaviate/Qdrant (hosted/servers — overkill here), pgvector (needs
  Postgres). Chroma is the lightest thing that supports metadata filters +
  persistence.
- **Advantages:** trivial setup, metadata filter query language (`$and`/`$in`),
  cosine option. **Disadvantages:** young API (0.5.x breaks vs 0.4.x — hence
  pinning); telemetry noise; not built for massive scale.
- **Methods used:** `PersistentClient`, `get_or_create_collection`,
  `delete_collection`, `collection.add/query/get/count`.
- **Interview:** *Why a vector DB vs a Python list + cosine loop?* → indexing
  (HNSW ≈ O(log N)) + persistence + metadata filtering at scale; a brute-force
  loop is O(N·d) and non-persistent.

## `google-generativeai` (0.7.2)
- **What:** Google's SDK for the Gemini API.
- **Purpose here:** **declared for later phases** (the decision/explanation
  agent). **Not called in Phase 2.**
- **Why:** Gemini Flash free tier → cheap, fast decision drafting.
- **Interview:** *Where does the LLM enter?* → a future agent that reasons over the
  retrieved criteria; this phase deliberately has none.

## `langgraph` (0.2.14) + `langchain-core` (0.2.34)
- **What:** LangGraph = a library for building **stateful multi-agent workflows**
  as graphs (nodes = agents, edges = transitions). langchain-core = shared types.
- **Purpose here:** **future orchestration** of the 5-agent pipeline. Not used yet.
- **Why over a plain function chain:** explicit state, branching, retries,
  human-in-the-loop checkpoints between agents.
- **Interview:** *Why LangGraph over LangChain chains?* → graphs model cyclic /
  conditional multi-agent control flow with shared state better than linear chains.

## `fastapi` (0.111.1) + `uvicorn` (0.30.3)
- **What:** FastAPI = async web framework with Pydantic-based validation; Uvicorn =
  the ASGI server that runs it.
- **Purpose here:** **future** HTTP service layer to accept PA requests. Not used
  yet. **Synergy:** the `contracts.py` Pydantic models double as API
  request/response schemas.
- **Interview:** *Why FastAPI?* → native Pydantic validation, async, auto OpenAPI
  docs; reuses our existing contracts.

## `python-dotenv` (1.0.1)
- **What:** loads `.env` into environment variables.
- **Purpose here:** pydantic-settings uses the `.env` file; dotenv underpins that
  loading pattern.
- **Interview:** *Why `.env`?* → keep secrets out of source; twelve-factor config.

## `pydantic` (2.8.2) + `pydantic-settings` (2.4.0)
- **What:** pydantic = runtime data validation via typed models; pydantic-settings
  = env-driven config on top of it.
- **Purpose here:** **every data contract** (`contracts.py`) and the **`Settings`**
  object (`config.py`).
- **Why over `@dataclass`/dict:** runtime validation, coercion, JSON
  (de)serialization, clear schemas at every boundary.
- **Advantages:** catches malformed data at the border; self-documenting.
  **Disadvantages:** slight overhead; v1→v2 API differences (pin matters).
- **Methods used:** `BaseModel`, `Field(default_factory=...)`, `BaseSettings`,
  `SettingsConfigDict`, `@property`.
- **Interview:** *Pydantic v2 vs v1?* → v2 is Rust-core (faster), `model_config`
  replaces `class Config`, `model_dump()` replaces `.dict()`.

## `pytest` (8.3.2)
- **What:** the test framework.
- **Purpose here:** `test_chunker.py`, `test_retrieval.py`. Uses **fixtures**
  (`@pytest.fixture`) and **skips** (`pytest.skip`).
- **Interview:** *Why fixtures?* → set up shared state (a built index) once per
  module; keep tests isolated and readable.

## Standard library used
- **`re`** — regex engine driving the chunker. **`json`** — parse/emit the index
  and FHIR files. **`pathlib.Path`** — cross-platform paths. **`abc`** — abstract
  base classes (loader/strategy interfaces). **`functools.lru_cache`** — memoize
  the model. **`logging`** — silence Chroma telemetry. **`argparse`** — script
  CLIs. **`datetime`** — reproducible FHIR dates. **`importlib`** — dynamic package
  checks in `check_env`. **`os`/`sys`** — path/exit plumbing + Windows ANSI.

---
## Dependency footprint note (a viva-worthy engineering point)
- The heavy install is **PyTorch** (pulled by sentence-transformers). SETUP.md
  installs the **CPU-only** build first (`--index-url .../whl/cpu`) to avoid a
  multi-GB CUDA wheel on an 8GB laptop. **Interview:** *Why CPU torch?* → no GPU
  needed for MiniLM inference at this scale; keeps the install ~1.5–2GB.

## Viva Summary
- **Active now:** sentence-transformers, chromadb, pydantic(+settings), pytest,
  stdlib (`re`, `json`, `pathlib`, `abc`, `functools`, `logging`, `argparse`).
- **Declared for later:** google-generativeai, langgraph/langchain-core,
  fastapi/uvicorn, python-dotenv.
- Every choice optimizes for **local, free, offline, 8GB-friendly**.

## Likely Viva Questions
1. *Why ChromaDB over FAISS/Pinecone?* → local + persistence + metadata filters,
   zero ops.
2. *Why sentence-transformers over an embedding API?* → cost, privacy, offline.
3. *What are langgraph/fastapi doing in requirements if unused?* → scaffolding for
   later phases; pinned now for a stable environment.
4. *Why pin versions?* → chromadb/pydantic have breaking minor releases.
