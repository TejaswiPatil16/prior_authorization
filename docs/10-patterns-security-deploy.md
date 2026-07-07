# 10 — Design Patterns, Error Handling, Debugging, Security, Deployment (§21, §14, §16, §22, §23)

← [09 RAG Deep Dive](09-rag-deep-dive.md) | Next → [11-scenarios-optimization.md](11-scenarios-optimization.md)

---
## §21 — Design patterns used (where & why)

| Pattern | Where | Why |
|---------|-------|-----|
| **Strategy** | `ChunkStrategy` (Marker/Recursive/Auto); `PolicyLoader` (Txt/Html/Pdf) | swap the algorithm without touching callers; compare strategies on real docs via config |
| **Factory (Method)** | `get_strategy(name)` dict-dispatch; `ChunkStrategy._make` builds chunks | create the right object from a string; centralize construction |
| **Template Method** | `ChunkStrategy` base defines `_make`, subclasses vary `chunk` | share stamping logic, vary the algorithm |
| **Singleton (effective)** | `settings = Settings()`; `@lru_cache` on `get_model` | one shared config; one loaded model |
| **Adapter / Facade** | `vector_store` wraps ChromaDB; `loaders` adapt file formats → `RawPolicy` | isolate the third-party/IO surface behind a small stable API |
| **Repository** | `vector_store` (add/query/get over a store) | data-access layer hiding storage details |
| **Dependency Inversion / Injection** | agent depends on `routing`/`vector_store`/`embed_query` abstractions; `labels_path`, `policies_dir`, `mode`, `top_k` are injectable params | testability + swappability |
| **Data Transfer Object** | all `contracts.py` models | typed, validated boundaries |
| **Seam** (arch principle) | `loaders.py` | the one place real data plugs in |

- **Observer / Decorator:** not used (except Python's `@property`, `@lru_cache`,
  `@staticmethod`, `@abstractmethod` decorators — mention these as the *decorator
  syntax*, distinct from the GoF Decorator pattern).
- **Interview:** *Name three patterns and where.* → Strategy (chunker/loader),
  Factory (`get_strategy`), Repository/Adapter (`vector_store`).

---
## §14 — Error handling

### What's handled
- **`reset_collection`** — `try/except Exception: pass` around
  `delete_collection` (deleting a non-existent collection is fine).
- **`routing._policy_index`** — returns `[]` if the index file is missing
  (graceful degradation to semantic).
- **`test_retrieval`** fixture — `try/except → pytest.skip` when the model/Chroma
  can't load (offline). Separates *environment* failure from *code* failure.
- **`loaders`** — `.get(key, default)` tolerates optional metadata.
- **`check_env`** — every check wrapped so one failure doesn't abort the report.

### What's intentionally NOT handled (and why that's OK now)
- No retries/timeouts → no network calls yet.
- `request_from_case` will `StopIteration`/`FileNotFoundError` on bad ids/paths —
  acceptable for a controlled offline tool; would be wrapped behind the future
  FastAPI layer (return 404/400).
- Empty index → Stage B returns empty lists (no crash); `run_retrieval` explicitly
  checks `count()==0` and instructs you to build.

### What to add for production (design answer)
- Wrap LLM/API calls with timeout + exponential backoff (`tenacity`).
- Structured logging (JSON) instead of `print`; correlation id per request.
- Validate inbound requests at the API boundary (Pydantic already does the shape).

---
## §16 — Debugging guide (per module)

| Module | Common bug | How to debug | Expected good output |
|--------|-----------|--------------|----------------------|
| `chunker` | criteria merged into one blob / exploded per bullet | run `test_chunker.py`; print `[(c.label(), c.marker_style) for c in chunks]` | LCD-PA-001 → 4 criteria + exclusion + documentation |
| `embedder` | slow / re-loading model | check `get_model` cache hit; first call downloads ~80MB | 384-length vectors, unit norm |
| `vector_store` | empty results / wrong ranking | verify `count()>0`; confirm `hnsw:space=cosine`; print `where` filter | scores in ~[0,1], correct policy |
| `routing` | wrong policy chosen | print `_policy_index()` and `request.cpts`; check CPT overlap | `cpt_exact` for mapped codes |
| `policy_retrieval` | missing criteria downstream | inspect `applicable_criteria` numbers | `{1,2,3,4}` for LCD-PA-001 |
| `evaluation` | recall lower than expected | look at `per_case` `rank`; thin query? | completeness ≈ 100% |

- **Best breakpoints / prints (no debugger needed — your constraint):**
  - `build_index.py` per-policy line prints chunk + criterion counts.
  - `run_retrieval.py --mode both` prints per-case routing, top-k scores, notes.
  - `demo.py --no-pause` runs the whole story straight through.
- **Common mistakes:** running scripts from inside `scripts/` (breaks `sys.path`
  bootstrap — run from project root); forgetting `build_index.py` before querying;
  changing `embedding_model` without rebuilding.

---
## §22 — Security

| Concern | This project | Note |
|---------|-------------|------|
| **API keys / secrets** | in `.env` (gitignored), read by `config`; never in source | `.env.example` is the safe template |
| **Env vars** | pydantic-settings maps `GEMINI_API_KEY` etc.; defaults empty | wrong/absent key = WARN only this phase |
| **PII / PHI** | **all patient data synthetic** (HIPAA) — a *requirement*, not convenience | policies are public gov docs; can be real later |
| **Data leakage** | embeddings + search are **local**; no data leaves the machine | changes once an LLM API is added — then evidence text egresses to Google/OpenAI (a compliance decision) |
| **Input validation** | Pydantic validates every contract; loader tolerates optional fields | future FastAPI layer validates inbound requests |
| **Prompt injection** | N/A now (no LLM); design: fence untrusted patient free-text, schema-validate output | see [09](09-rag-deep-dive.md) |
| **Telemetry** | Chroma telemetry disabled (`anonymized_telemetry=False`) | privacy + clean logs |

- **Interview:** *Biggest security consideration when you add the LLM?* → sending
  (even synthetic) patient evidence to a third-party API — data-egress/BAA
  concerns; may require an on-prem or HIPAA-eligible model.

---
## §23 — Deployment

### How it runs today (local CLI)
```bash
python scripts/check_env.py       # 1. verify environment
python scripts/build_index.py     # 2. build the vector index (once)
python scripts/run_retrieval.py   # 3. run retrieval + metrics
pytest                            # tests
```
- **Startup process:** each script bootstraps `sys.path` → imports `pa_system` →
  `settings` loads `.env` → model/Chroma lazy-load on first use.
- **Environment:** Python ≥3.10, venv, CPU-only PyTorch, ~1.5–2GB install, 8GB RAM.
- **Runtime deps:** the `data/policies` corpus + a built `data/chroma` index.

### Production path (future, design answer)
- **Service:** wrap `retrieve()` in **FastAPI**; run with **Uvicorn**
  (`uvicorn app:api`). Reuse `contracts.py` models as request/response schemas.
- **Orchestration:** **LangGraph** graph wiring Agent 1→5 with shared state +
  human-in-the-loop checkpoints (PEND cases route to a human).
- **Docker (none yet):** a `Dockerfile` would `pip install -r requirements.txt`
  (CPU torch), copy `src/` + `data/`, run `build_index` at build time or mount a
  prebuilt `data/chroma` volume, and `CMD uvicorn ...`. **Why bake the index:**
  avoid re-embedding on every container start.
- **CI/CD:** run `check_env` + `pytest` on push; the retrieval tests **skip**
  gracefully if the model isn't cached in CI (or pre-cache it).
- **Cloud:** stateless API pods + a shared/persistent vector store volume (or a
  managed vector DB like Qdrant/Pinecone if scale demands). Secrets via the
  platform's secret manager, not `.env`.
- **Scaling:** embeddings are CPU-bound → horizontal scale or a GPU node for the
  embedder; Chroma → migrate to a server-mode vector DB beyond single-node limits.

---
## Viva Summary
- Patterns: **Strategy, Factory, Template, Singleton(effective), Adapter/Repository,
  Dependency Injection, DTO, Seam.**
- Error handling is **lean and deliberate** (no network yet); production adds
  retries/timeouts/structured logging.
- Security core: **secrets in `.env`, synthetic PHI, local-only (no egress)**.
- Deploy today = local CLI (build then query); future = FastAPI+Uvicorn+LangGraph,
  Dockerized with a prebuilt index.

## Likely Viva Questions
1. *Which GoF patterns and where?* → Strategy (chunker), Factory (`get_strategy`),
   Adapter/Repository (`vector_store`).
2. *Why so little try/except?* → no network/IO risk yet; failures are loud and
   local by design.
3. *How would you deploy this?* → FastAPI service over `retrieve()`, Dockerized
   with a baked `data/chroma`, LangGraph for multi-agent.
4. *Main compliance risk when adding the LLM?* → patient-evidence egress to a
   third-party API.
5. *Why disable Chroma telemetry?* → privacy + clean console.
