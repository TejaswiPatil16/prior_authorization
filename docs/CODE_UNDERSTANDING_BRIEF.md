# Code Understanding Brief — Prior Authorization Automation Agent System

Repository: `/Users/Tejaswi/project/prior autharization`, branch `final_viva`, HEAD `5cfe54b`.
Every claim below is anchored to a file path. Anything not found in the code is marked **not found in repo**.

---

## 1. System purpose

The system decides whether a requested medical service should be authorised under a Medicare-style coverage policy, returning one of `APPROVE` / `DENY` / `PEND` together with a per-criterion justification traceable to both the policy text and the patient record that settled it (`src/pa_system/core/contracts.py:437-451`, `README.md:3-6`). It reads a synthetic FHIR bundle, routes the request to candidate coverage policies (LCD/NCD) by CPT code plus semantic search over a chunked policy corpus, evaluates each retrieved criterion against extracted evidence using deterministic digitised rules, and aggregates the criterion verdicts through an explicit three-valued logic tree and precedence ladder (`src/pa_system/graph/workflow.py:8-20`, `src/pa_system/agents/decision.py:26-64`).

`PEND` is a first-class outcome produced by genuine indeterminacy rather than a confidence cutoff, and the PEND branch emits a concrete `InformationRequest` naming the missing evidence (`src/pa_system/core/contracts.py:414-424`, `src/pa_system/graph/nodes.py:110-129`). LLM use is optional and non-authoritative: only two of the five agents can call one, and every LLM rephrase of an explanation is mechanically verified before acceptance (`src/pa_system/core/llm.py:16-19`, `src/pa_system/agents/explanation_guard.py:147-207`). The repository states it is a research MVP on synthetic patient data and advisory only (`src/pa_system/api/main.py:22-23`, `README.md:288-294`).

---

## 2. Tech stack

### Language and packaging

| Item | Evidence |
|---|---|
| Python ≥ 3.12 (src layout, installable as `pa-system` v0.4.0) | `pyproject.toml:22-33`, `pyproject.toml:63-64` |
| setuptools build backend | `pyproject.toml:17-19` |

### Core runtime dependencies (all version-pinned)

| Item | Version | Evidence |
|---|---|---|
| pydantic (typed contracts) | 2.8.2 | `requirements.txt:35`; used `src/pa_system/core/contracts.py:21` |
| pydantic-settings (env config) | 2.4.0 | `requirements.txt:36`; `src/pa_system/core/config.py:20` |
| LangGraph (agent orchestration) | 0.2.14 | `requirements.txt:29`; `src/pa_system/graph/workflow.py:27` |
| langchain-core (types for langgraph) | 0.2.34 | `requirements.txt:30` |
| FastAPI | 0.111.1 | `requirements.txt:30`; `src/pa_system/api/main.py:32` |
| uvicorn (ASGI server) | 0.30.3 | `requirements.txt:31`; `README.md:106` |
| ChromaDB (local persistent vector store) | 0.5.23 | `requirements.txt:14`; `src/pa_system/rag/vector_store.py:15,30-38` |
| sentence-transformers (local embeddings) | 3.0.1 | `requirements.txt:13`; `src/pa_system/rag/embedder.py:25` |
| python-dotenv | 1.0.1 | `requirements.txt:35` |

### LLM / model layer

| Item | Evidence |
|---|---|
| Embedding model `all-MiniLM-L6-v2`, 384-dim, CPU-local, unit-normalised | `src/pa_system/core/config.py:60`, `src/pa_system/rag/embedder.py:29-33` |
| Gemini provider via `google-generativeai==0.7.2`; default model `gemini-3.5-flash` | `requirements.txt:22`, `src/pa_system/core/llm.py:190-238`, `src/pa_system/core/config.py:44` |
| OpenAI-compatible provider via `openai>=1.40,<2`; default model `gpt-4o-mini`; `OPENAI_BASE_URL` retargets to Groq/OpenRouter/Together/vLLM | `requirements.txt:23`, `src/pa_system/core/llm.py:241-307`, `src/pa_system/core/config.py:46-56` |
| `none` provider (rules-only, `enabled=False`) as the deterministic default path | `src/pa_system/core/llm.py:175-187` |
| Baseline study model actually used: `openai/gpt-oss-120b` via `openai-compatible:api.groq.com` | `data/baselines_all3.json` (`model`, `provider` keys), `data/BASELINES.md` |

### Datastores / data on disk

| Item | Evidence |
|---|---|
| Chroma persistent client, cosine space, dir `data/chroma`, collection `cms_policies` | `src/pa_system/core/config.py:63-64`, `src/pa_system/rag/vector_store.py:30-38`; on-disk at `data/chroma/chroma.sqlite3` |
| Policy corpora as flat files + `policy_index.json` catalogue | `data/policies/policy_index.json` (3 synthetic), `data/policies_real/policy_index.json` (3 authentic CMS), read by `src/pa_system/core/policy_index.py:30-41` |
| Synthetic FHIR bundles + `cases_index.json` | `data/fhir/` (7 cases), `data/fhir_eval/` (255), `data/fhir_eval_real/` (98); loaded by `src/pa_system/fhir/extractor.py:156-162` |
| On-disk LLM response cache (JSON per call, SHA-256 key) | `src/pa_system/eval/llm_cache.py:40-46,76-120`; 318 entries in `data/llm_cache/` |

### External APIs

Only the two LLM endpoints above. There is no CMS API client — real policies are ingested from PDFs already committed under `data/policies_real/raw/` per a manifest (`data/policies_real/retrieved.json`, `src/pa_system/rag/cms_loader.py:294-301`). No EHR/FHIR-server integration exists; the extractor reads local JSON only (`src/pa_system/fhir/extractor.py:21-23`).

### UI and dev tooling

| Item | Evidence |
|---|---|
| Streamlit demo, optional extra pinned `>=1.38,<1.51` | `pyproject.toml:46`, `ui/app.py:35` |
| pytest 8.3.2, pytest-cov 5.0.0, ruff 0.6.2, httpx 0.28.1, scikit-learn (test-only reference impl) | `pyproject.toml:50-61` |
| pytest config: `pythonpath=["src"]`, `--strict-markers`, `slow` marker | `pyproject.toml:69-85` |
| Coverage with branch mode, `scripts/` omitted, no threshold gate set | `pyproject.toml:90-108` |

### Deployment / infra

GitHub Actions only: Ubuntu runner, Python 3.13, CPU-only torch, HF model cache, blocking `ruff check .`, then `pytest --cov`, with `LLM_PROVIDER: none` forced in the job env (`.github/workflows/tests.yml:28-85`). **No Dockerfile, container manifest, or cloud deployment config found in repo.**

---

## 3. Architecture — components and responsibilities

### `src/pa_system/core/` — shared foundations

- **`config.py`** — single `Settings` (pydantic-settings) object read from `.env`: provider, models, embedding model, Chroma dir/collection, `top_k=4`, chunk strategy/bounds, `max_criteria_inline=12`, `retrieval_mode="hybrid"`, per-agent LLM overrides, data paths. Exposes `model_for()`, `active_model`, `agent_llm()` (`core/config.py:27-149`).
- **`contracts.py`** — every inter-component type as a pydantic model: `RawPolicy`, `PolicyChunk`, `RetrievedChunk`, `PolicyCandidate`, `PARequest`, `RetrievalResult`, `Verdict`, `Outcome`, `EvidenceItem`, `FhirEvidence`, `CriterionValidation`, `CodingFlag`, `CodingResult`, `Decision`, `Explanation`, `InformationRequest`, `PipelineError`, `AuthorizationResult` (`core/contracts.py:24-451`). `PolicyChunk.chunk_id()` is a SHA-1 content fingerprint for stable vector-store keys (`:66-88`).
- **`criteria_logic.py`** — the criterion tree (`Leaf`/`Group`, `all_of`/`any_of`) and Kleene strong three-valued evaluation, plus `collapse_duplicate_numbers()` which conjunctively merges criteria that share a number in real multi-category LCDs (`core/criteria_logic.py:82-320`).
- **`llm.py`** — provider adapter hierarchy (`LLMProvider` → `NoneProvider`/`GeminiProvider`/`OpenAIProvider`), retry/backoff with provider-supplied "try again in Xs" hint parsing, daily-quota detection, and the `get_agent_provider(agent, override)` precedence rule where an explicitly passed provider always wins (`core/llm.py:130-336`).
- **`policy_index.py`** — the shared "which codes does policy X cover" lookup used by both routing and coding, plus `codes_for_policies()` returning the union across candidates (`core/policy_index.py:30-86`).

### `src/pa_system/rag/` — retrieval building blocks

- **`loaders.py`** — `PolicyLoader` interface; working `SyntheticTxtLoader`; `HtmlPolicyLoader` and `PdfPolicyLoader` are documented `NotImplementedError` stubs (`rag/loaders.py:27-90`).
- **`cms_loader.py`** — `CmsPdfLoader`: real PDF → `RawPolicy`, including NFKC normalisation, NBSP→space, boilerplate stripping, wrapped-line rejoining, section location via LCD/NCD heading aliases, and section-scoped CPT/ICD-10 extraction from the paired Billing & Coding article. Emits an `IngestionReport` per policy and can write `policy_index.json` + extracted `.txt` (`rag/cms_loader.py:102-407`).
- **`chunker.py`** — three strategies (`MarkerChunkStrategy`, `RecursiveChunkStrategy`, `AutoChunkStrategy`), section classification into `criterion`/`exclusion`/`documentation`, conditional-logic flagging, and `criterion_seq` assignment (`rag/chunker.py:104-275`).
- **`embedder.py`** — cached `SentenceTransformer` singleton; `embed_texts` / `embed_query` (`rag/embedder.py:21-36`).
- **`vector_store.py`** — Chroma wrapper: `get_collection`, `reset_collection`, `add_chunks`, `query` (converts cosine distance → similarity), `get_chunks` (metadata filter, no vector search), `policy_ids` (`rag/vector_store.py:26-112`).
- **`routing.py`** — tiered policy routing: `cpt_exact` → `cpt_multi` → `semantic_fallback`; pure-`semantic` mode for the ablation (`rag/routing.py:23-70`).
- **`evaluation.py`** — retrieval metrics: routing accuracy, recall@k, MRR, completeness cover, driven by a swappable labels file (`rag/evaluation.py:30-84`).

### `src/pa_system/fhir/`

- **`extractor.py`** — dispatch table mapping `Condition`/`Procedure`/`Observation`/`MedicationRequest`/`Encounter` to typed `EvidenceItem`s; unknown resource types ignored; never raises on missing fields (`fhir/extractor.py:126-167`).

### `src/pa_system/agents/` — the five agents plus their knowledge tables

| Module | Responsibility |
|---|---|
| `policy_retrieval.py` | Agent 1. Builds `PARequest` from a case or a raw bundle; routes; Stage B semantic top-k for grounding; Stage A all-provisions fetch for completeness; flags oversize policies and nested conditional logic (`agents/policy_retrieval.py:30-163`) |
| `clinical_validation.py` | Agent 2. Per criterion: run the digitised rule first; only if the rule sets `needs_llm` (or no rule exists) consult the optional LLM; otherwise `INDETERMINATE` (`agents/clinical_validation.py:53-153`) |
| `medical_coding.py` | Agent 3. Three deterministic checks producing typed `CodingFlag`s: `cpt_not_covered` (error), `icd_not_in_record` (warning), `icd_not_documented` (warning) vs `icd_not_covered` (error) (`agents/medical_coding.py:41-117`) |
| `decision.py` | Agent 4. Stage 1 per-policy structure evaluation + conservative `all_of` across candidates; Stage 2 precedence ladder; evidence-completeness heuristic; rationale text (`agents/decision.py:81-242`) |
| `explanation.py` | Agent 5. Deterministic grounded template; optional LLM rephrase gated by the guard (`agents/explanation.py:56-145`) |
| `criteria_rules.py` | The digitised criterion table — 15 rules keyed `(policy_id, criterion_no)` for `LCD-PA-001` (4), `LCD-PA-002` (3), `NCD-PA-003` (4), `LCD-L37848` (4) (`agents/criteria_rules.py:580-612`) |
| `policy_logic.py` | Digitised coverage *structure*, one tree per policy. Only `LCD-L37848` is declared (`any_of` over 4 indications); everything else falls back to `all_of` (`agents/policy_logic.py:38-116`) |
| `explanation_guard.py` | Five mechanical checks on a rephrase: outcome not flipped, no criterion dropped, no verdict altered, no new numbers, no fabricated citation (`agents/explanation_guard.py:147-207`) |
| `pipeline.py` | The manual reference chain. Explicitly **not** the production path; kept because `test_pipeline_e2e.py::test_graph_and_manual_chain_agree` asserts equivalence (`agents/pipeline.py:1-34`) |

### `src/pa_system/graph/` — orchestration

- **`state.py`** — `GraphState` TypedDict; only `trace` uses an `operator.add` reducer, everything else last-write-wins (`graph/state.py:36-58`).
- **`nodes.py`** — six nodes as thin adapters, each wrapped by `safe_node` (exception → `PipelineError`, downstream nodes no-op); `route_after_decision` is the single conditional edge (`graph/nodes.py:42-161`).
- **`workflow.py`** — `build_graph`, `run_request_graph`, `run_case_graph`, `_assemble`, `export_mermaid`, `PipelineFailure` (`graph/workflow.py:45-144`).

### `src/pa_system/eval/` — evaluation harness

One-way dependency; nothing in the pipeline imports it (`eval/__init__.py:1-12`).

- `case_spec.py` — evidence axes, FHIR builders, and the **independent oracle** whose thresholds are transcribed a second time by hand (`eval/case_spec.py:12-25`); registries `POLICIES` (3 synthetic) and `REAL_POLICIES` (`LCD-L37848`) (`:679-754`).
- `dataset.py` — generate/write/load a labelled dataset; `using_dataset()` scoped `settings.fhir_dir` override (`eval/dataset.py:52-153`).
- `metrics.py` — confusion matrix, per-class P/R/F1, macro averages, Cohen's kappa, two trivial baselines, four asymmetric error rates, `hard_error_count`, seeded bootstrap CI, per-axis error attribution, text report (`eval/metrics.py:83-443`).
- `baselines.py` — B1 `llm_only`, B2 `rag_single`, B3 `agentic`, plus citation-validity audit and determinism measurement (`eval/baselines.py:206-421`).
- `calibration.py` — reliability bins, ECE, MCE, Brier, AUROC, hand-implemented PAV isotonic regression that refuses to fit single-class targets, stratified split (`eval/calibration.py:130-363`).
- `llm_cache.py` — `CachingProvider` decorator with variant-aware keys and a live-call budget (`eval/llm_cache.py:49-134`).

### `src/pa_system/api/`

- `main.py` — application factory, graph compiled once into `app.state.graph`, four endpoints, `_guard` converting `PipelineFailure` → structured 500 (`api/main.py:64-156`).
- `schemas.py` — HTTP-boundary-only models: `AuthorizeRequest`, `CaseSummary`, `HealthResponse`, `ErrorResponse` (`api/schemas.py:17-60`).

### `ui/app.py`

Streamlit rendering layer over `AuthorizationResult`; no clinical logic. Corpus/case/provider selectors, six tabs (Criteria, Coverage structure, Coding, Retrieval, Explanation, Request & trace), `@st.cache_resource` keyed on `(provider, model)` (`ui/app.py:78-388`).

### `scripts/` — 18 CLIs

`_bootstrap.py` (src-on-path shim), `_corpus.py` (`--policies/--collection`), `_llm.py` (`--llm/--model`), `check_env.py`, `generate_policies.py`, `generate_fhir.py`, `build_index.py`, `ingest_real_policies.py`, `generate_eval_cases.py`, `run_retrieval.py`, `run_pipeline.py`, `run_graph.py`, `run_eval.py`, `run_baselines.py`, `run_calibration.py`, `export_graph.py`, `demo.py`.

---

## 4. End-to-end data flow — one request traced

Request: `POST /authorize` with `{"case_id": "CASE-001"}` (CPT `22612`, lumbar spinal fusion, expected `APPROVE` per `data/fhir/cases_index.json`).

1. **HTTP boundary.** `authorize()` — `api/main.py:115`. Validates exactly one of `case_id`/`bundle` (`:117-119`), else 422. Checks membership via `_case_ids()` → `_load_cases()` reading `cases_index.json` from `settings.fhir_dir` (`api/main.py:55-61`), else 404. Dispatches through `_guard(...)` (`:123`, `:141-152`).
2. **Runner.** `run_case_graph("CASE-001", llm=provider, graph=app.state.graph)` — `graph/workflow.py:129`.
   - `request_from_case()` — `agents/policy_retrieval.py:30`. Reads the bundle, collects `Condition.code.coding` displays/codes, builds `PARequest(cpts=["22612"], icd10=[...], clinical_text="Lumbar spinal fusion. Diagnoses: …")`.
   - `evidence_for_case()` — `fhir/extractor.py:165` → `load_bundle()` (`:156`) → `extract_evidence()` (`:142`) → `FhirEvidence` with five typed buckets.
3. **Graph invoke.** `run_request_graph()` — `graph/workflow.py:117`, seeds `{request, evidence, as_of}` and calls `graph.invoke(...)` (`:125`). Graph topology: `START → retrieve → validate → code → decide → {pend_review|explain|END} → explain → END` (`graph/workflow.py:79-92`, mirrored in `docs/graph.mmd`).
4. **Node `retrieve`** — `graph/nodes.py:80` → `retrieve()` (`agents/policy_retrieval.py:112`):
   - `vector_store.get_collection()` (`rag/vector_store.py:36`)
   - `embed_query(request.clinical_text)` (`rag/embedder.py:35`)
   - `routing.route(...)` (`rag/routing.py:47`) → `load_policy_index()` (`core/policy_index.py:30`); CPT `22612` matches exactly one synthetic policy → tier `cpt_exact`, candidate `LCD-PA-001`
   - Stage B: `vector_store.query(..., where={"policy_id": "LCD-PA-001"})` (`rag/vector_store.py:88`) → `top_matches` with cosine similarity
   - Stage A: `vector_store.get_chunks(...)` twice (`rag/vector_store.py:97`) → `applicable_criteria` (section `criterion`) and `applicable_provisions` (+`exclusion`, `documentation`)
   - Oversize check against `max_criteria_inline` and conditional-logic note (`agents/policy_retrieval.py:141-152`)
   - → `RetrievalResult`, state `{retrieval, trace:["retrieve"]}`
5. **Node `validate`** — `graph/nodes.py:85`. Reads `as_of` from state (default `CORPUS_AS_OF = 2026-07-08`, `agents/clinical_validation.py:47`) → `ClinicalValidationAgent.validate()` (`:61`). For each criterion chunk, `_validate_one()` (`:75`) calls `criteria_rules.get_rule("LCD-PA-001", n)` (`agents/criteria_rules.py:607`) and runs e.g. `_lcd001_c1` (imaging recency, `:143`), `_lcd001_c2` (`therapy ≥ 6 months`, `:169`), `_lcd001_c3` (`:184`), `_lcd001_c4` (free-text correlation, may set `needs_llm`, `:205`). Each `RuleOutcome` is enriched with chunk provenance into a `CriterionValidation`; results sorted by `(policy_id, criterion_no)` (`:72`).
6. **Node `code`** — `graph/nodes.py:99` → `MedicalCodingAgent.validate()` (`agents/medical_coding.py:44`). `codes_for_policies(["LCD-PA-001"])` (`core/policy_index.py:62`) yields covered CPT/ICD sets; three checks run; `22612` is covered and a documented diagnosis is in the covered set → `flags == []`, `consistent == True`.
7. **Node `decide`** — `graph/nodes.py:105` → `DecisionAgent.decide()` (`agents/decision.py:85`).
   - `_completeness()` (`:198`) = mean per-criterion certainty × 0.9 if coding warnings
   - `_evaluate_structure()` (`:149`) groups by policy → `logic_for("LCD-PA-001", [1,2,3,4])` (`agents/policy_logic.py:96`) returns the `all_of` default → `evaluate()` (`core/criteria_logic.py:294`) → `collapse_duplicate_numbers()` (`:236`) → `_eval_node()` (`:182`) → `LogicEvaluation(verdict=MET, rule="all_of:satisfied", driving_criteria=[1,2,3,4], outline=[...])`
   - `_combine()` (`agents/decision.py:163`) across candidates
   - Empty-criteria safety check → PEND (`:100-108`); then the ladder: `NOT_MET`→DENY, coding error→DENY, `INDETERMINATE` or coding warning→PEND, else **APPROVE** with `precedence_rule="all_required_met"` (`:139-144`)
8. **Conditional edge** — `route_after_decision()` (`graph/nodes.py:149`). Outcome is `APPROVE`, so → `explain` (a `PEND` would first pass `pend_review`, `graph/nodes.py:110-129`, building the `InformationRequest`).
9. **Node `explain`** — `graph/nodes.py:132` → `ExplanationAgent.explain()` (`agents/explanation.py:63`). Builds header via `_decision_line()` (`:102`), one line per criterion via `_criterion_lines()` (`:108`) carrying verdict + evidence citations + `policy_id · label · source_file`, and `_coding_line()` (`:125`). With the `none` provider `self.llm.enabled` is False → the template is returned verbatim, `generated_by="template"` (`:79-92`).
10. **Assembly** — `_assemble()` (`graph/workflow.py:97`). Raises `PipelineFailure` if `state["error"]` is set; otherwise constructs `AuthorizationResult` including `trace=["retrieve","validate","code","decide","explain"]`.
11. **Response.** FastAPI serialises `AuthorizationResult` directly as the declared response model (`api/main.py:115`), so the HTTP schema is the internal contract (`api/schemas.py:3-7`).

**Error path:** any node exception is caught by `safe_node` (`graph/nodes.py:42-63`) into a `PipelineError(node, error_type, message)`; downstream nodes short-circuit to `{"trace": ["<name>:skipped"]}`; the runner raises `PipelineFailure`; `_guard` turns it into HTTP 500 with the structured diagnostic and no traceback (`api/main.py:141-152`).

---

## 5. Agent logic — algorithms, prompts, models, decision points

### 5.1 Retrieval algorithm (Agent 1)

Two-stage, with routing as a separate tiered decision (`agents/policy_retrieval.py:112-163`):

- **Tier 1 `cpt_exact`** — exactly one policy in `policy_index.json` shares a requested CPT → score 1.0 (`rag/routing.py:59-63`).
- **Tier 2 `cpt_multi`** — several match → all returned as candidates (`:64-66`).
- **Tier 3 `semantic_fallback`** — no CPT match → rank policies by their best-scoring chunk among `max(limit*3, top_k)` hits (`rag/routing.py:23-44,68-70`). `retrieval_mode="semantic"` skips tiers 1–2 entirely, which is the ablation arm (`:51-53`).
- **Grounding vs completeness** are deliberately separate outputs: `top_matches` (semantic top-k, scored) and `applicable_criteria`/`applicable_provisions` (every stored provision of every candidate) (`core/contracts.py:134-148`).
- **Chunk embedding text** prepends policy context: `[{policy_id} · {title} · {label}] {text}` (`core/contracts.py:96-100`).

### 5.2 Rule/LLM boundary (Agent 2) — the key decision point

`agents/clinical_validation.py:75-133`:

1. `get_rule(policy_id, criterion_no)` → if a rule exists, it runs **first and always**.
2. If the rule returns `needs_llm=True` **and** `llm.enabled`, `_resolve_with_llm` asks the LLM and, on a parseable answer, overwrites the verdict with `method="llm"`, `certainty=0.6` (`:101-112`).
3. If no rule exists: `_llm_or_indeterminate` (`:114-133`) — LLM off ⇒ `INDETERMINATE`, `method="none"`, `missing_evidence=["digitized rule or LLM interpretation"]`.
4. Any unparseable LLM reply → `None` → falls back to `INDETERMINATE` (`_ask_llm`, `:135-153`).

**Validation prompt** (`agents/clinical_validation.py:144-148`), verbatim system message:

> "You are a clinical coverage-criteria checker. Decide ONLY from the evidence given. If the evidence does not establish the criterion, answer INDETERMINATE. Reply with a single word: MET, NOT_MET, or INDETERMINATE."

The user message is `Criterion:\n{criterion_text}\n\nEvidence:\n{ev_block}\n\n{question}`, where `ev_block` is the `EvidenceItem.cite()` rendering of the record. Parsing takes the first whitespace token, uppercased, stripped of `.:,` and maps through `_LLM_VERDICTS` (`:49-50, 152-153`).

### 5.3 Digitised criterion rules

15 rules, each a pure function `(FhirEvidence, as_of) -> RuleOutcome` with thresholds transcribed from the policy text quoted above it (`agents/criteria_rules.py:143-576`). Certainty weights are coarse and explicitly uncalibrated: `C_NUMERIC=1.0`, `C_CODED=1.0`, `C_TEXT=0.75`, `C_CONDITIONAL=0.9` (`:50-53`). Examples:

- `_lcd001_c2` — conservative therapy `≥ 6` months, numeric (`:169-181`).
- `_lcd002_c2` — the only nested conditional: returns `NOT_APPLICABLE` when red-flag/neurological findings are present, otherwise `≥ 4` weeks therapy (`:265-284`).
- `_l37848_c2` — real-LCD mixed nesting: `(functional AND non-op ≥ 12 months) AND (imbalance ≥ 5 cm OR progression ≥ 10° OR curvature > 30°)` evaluated inside a single rule (`:447-513`).
- `_within_months` returns `None` for missing, unparseable, **or future-dated** events, so an impossible date PENDs rather than passing (`:116-136`).

### 5.4 Coverage structure and three-valued logic

Kleene strong three-valued semantics (`core/criteria_logic.py:36-59, 203-221`):

- `all_of`: any `NOT_MET` → `NOT_MET` (beats unknown); else any `INDETERMINATE` → `INDETERMINATE`; else `MET`.
- `any_of`: any `MET` → `MET` (beats unknown); else any `INDETERMINATE` → `INDETERMINATE`; else `NOT_MET`.
- `NOT_APPLICABLE` children are dropped before evaluation; an empty group is itself `NOT_APPLICABLE` (`:191-197`).
- A tree leaf naming a criterion that was never surfaced → `INDETERMINATE`, not a pass (`:165-179`).
- `driving_criteria` for a satisfied `any_of` is only the branch that passed (`:129-138`).

Only `LCD-L37848` declares a structure (`any_of` over indications 1–4, `agents/policy_logic.py:73-79`); `LCD-L33822` and `NCD-220-2` are deliberately undeclared with reasons recorded (`:81-92`).

### 5.5 Decision precedence ladder (Agent 4)

`agents/decision.py:100-144`, first match wins and is recorded in `precedence_rule`:

| Order | Condition | Outcome | `precedence_rule` |
|---|---|---|---|
| 0 | no evaluable criteria / structure `NOT_APPLICABLE` | PEND | `no_criteria_evaluated` |
| 1 | structure verdict `NOT_MET` | DENY | `required_criterion_not_met` |
| 2 | any coding `error` flag | DENY | `coding_error` |
| 3 | structure `INDETERMINATE` or any coding `warning` | PEND | `indeterminate_evidence` |
| 4 | otherwise | APPROVE | `all_required_met` |

Multi-policy candidates are combined with `all_of` (conservative — covered under *every* candidate), with a strong-AND short-circuit (`:163-193`).

**Evidence completeness** = `mean(certainty over required criteria) × (0.9 if coding warnings)`, rounded to 2 dp, with a one-line `completeness_basis` string (`:197-208`). The field is named `evidence_completeness`, not confidence, on the strength of the measured AUROC = 0.472; `calibrated` stays `False` (`core/contracts.py:355-376`).

### 5.6 Explanation and its guard (Agent 5)

Template first, LLM only as a rephraser. **Rephrase prompt** (`agents/explanation.py:141-144`), verbatim system message:

> "You rewrite a prior-authorization rationale into clear prose for a clinician. STRICT RULES: use ONLY the facts, verdicts, evidence values, and citations given. Do not add, infer, soften, or invent anything. Preserve every criterion verdict and the final decision exactly."

The rephrase is then **verified, not trusted** — `guard.verify(template, rephrased, outcome)` (`agents/explanation_guard.py:147`) applies five count-based checks:

1. Decided outcome still present and alternative-outcome mentions not increased, matched as word families `APPROVE[DS]?|APPROVAL`, `DENY|DENIE[DS]|DENIAL`, `PEND(ED|ING|S)?` with `\b` anchoring (`:85-94`).
2. No criterion reference dropped (`:169-175`).
3. Verdict token counts may not increase and a present verdict may not vanish, with longest-token-first consumption so "NOT MET" is not counted as "MET" (`:113-124, 177-186`).
4. Every numeric token must exist in the template, with one exception for a `[0,1]` value rendered ×100 (`:137-144, 188-193`).
5. No policy id or criterion number absent from the template (`:195-205`).

On violation the template is returned, `generated_by` stays `"template"`, and the proven violations are recorded in `Explanation.guard_violations` (`agents/explanation.py:85-99`) and displayed in the UI (`ui/app.py:250-255`).

### 5.7 Model selection and per-agent providers

`build_graph` resolves `validation` and `explanation` providers independently via `get_agent_provider` (`graph/workflow.py:67-73`), and an explicitly passed `llm` overrides both outright (`core/llm.py:324-336`) — the guarantee that `--llm none` and the test suite stay offline regardless of a developer's `.env`. `settings.agent_llm()` implements blank-means-inherit (`core/config.py:137-145`). Temperature defaults to `0.0` everywhere (`core/llm.py:150-161`).

### 5.8 Baseline system prompt

`eval/baselines.py:85-103` defines the shared three-way framing given to B1 and B2, including "PEND is a correct and expected answer, not a fallback" and a required JSON schema `{"outcome", "cited_criteria", "reason"}`. Responses are parsed leniently about formatting but strictly about the label — an unrecognised outcome becomes `UNPARSEABLE`, never coerced to PEND (`:150-198`).

---

## 6. Interfaces

### HTTP API (`src/pa_system/api/main.py`)

| Method | Path | Input | Output | Errors |
|---|---|---|---|---|
| GET | `/health` | — | `HealthResponse{status, llm_provider, llm_enabled, cases_available}` | — |
| GET | `/cases` | — | `list[CaseSummary{case_id, requested_service, cpt, expected_outcome}]` | — |
| GET | `/cases/{case_id}` | path param | `AuthorizationResult` | 404 unknown case, 500 pipeline failure |
| POST | `/authorize` | `AuthorizeRequest{case_id? \| bundle?, requested_service?, cpts?}` | `AuthorizationResult` | 422 both/neither or unusable bundle, 404 unknown case, 500 pipeline failure |

App metadata: title "Prior Authorization Automation API", version `0.4.0` (`api/main.py:69-75`). Handlers are sync `def` deliberately, so FastAPI offloads the CPU-bound pipeline to a threadpool (`api/main.py:15-18`). Error body for a captured node failure: `{"error": "pipeline_failed", "node", "error_type", "message"}` (`:149-152`).

### Input formats

- **FHIR Bundle** (`{"resourceType":"Bundle","type":"collection","entry":[{"resource":{…}}]}`) — simplified R4 subset; recognised resource types and the fields actually read are in `fhir/extractor.py:56-139`. The input-shape contract is documented at `fhir/extractor.py:16-23`; deviations from real FHIR (e.g. `Encounter.class` as a plain string) are called out at `:110-116`.
- **Raw-bundle path** requires the requested procedure either as explicit `cpts` or as a `ServiceRequest`/`DeviceRequest` carrying a CPT; otherwise `ValueError` → 422 (`agents/policy_retrieval.py:81-109`).
- **Policy corpus**: `policy_index.json` records `{policy_id, title, service, cpt_codes, covered_icd10, file}` (`data/policies/policy_index.json`); the real corpus adds `source_document` (`rag/cms_loader.py:387-393`).
- **Case index**: `cases_index.json` rows carry `case_id`, `requested_service{cpt,display}`, `expected_outcome`, and for generated corpora also `expected_verdicts`, `expected_coding`, `rationale`, `axes`, `varied_axes`, `variation`, `file` (`eval/dataset.py:63-78`).
- **Retrieval labels**: `data/fhir/retrieval_labels.json`, schema consumed at `rag/evaluation.py:35-42` (`policy_id`, `determining_section`, `determining_criteria`).
- **Real-policy manifest**: `data/policies_real/retrieved.json` recording CMS id, version, effective dates, URL, retrieval date, and paired billing article (`rag/cms_loader.py:294-301`).

### Output format

`AuthorizationResult` (`core/contracts.py:437-451`): `case_id`, `request`, `retrieval`, `criteria[]`, `coding`, `decision`, `explanation`, `information_request?`, `trace[]`. Every `CriterionValidation` carries `policy_id`, `criterion_label`, `criterion_text`, `source_file`, `verdict`, `method`, `certainty`, `evidence_used[]`, `missing_evidence[]`, `rationale`, `required` (`:275-301`).

### CLI interfaces

Shared flag modules: `--policies/--collection` (`scripts/_corpus.py`) and `--llm {none,gemini,openai}` / `--model` (`scripts/_llm.py`), registered by `demo.py`, `run_eval.py`, `run_graph.py`, `run_pipeline.py`, `run_calibration.py`, `run_baselines.py` (`README.md:131-135`). `--llm` defaults to `None` meaning "whatever the script already did", so a no-flag run never starts spending API quota (`scripts/_llm.py:16-22`).

### Other integrations

- `export_mermaid()` → `docs/graph.mmd`, generated from the compiled graph (`graph/workflow.py:139-144`, `scripts/export_graph.py`).
- Streamlit UI reads `contracts` only; it mutates `settings.fhir_dir` around the run and restores it in a `finally` (`ui/app.py:339-348`).
- **No message queue, webhook, database ORM, or auth/identity integration found in repo** — explicitly listed as out of scope at `api/main.py:22-23`.

---

## 7. Testing and evaluation

### Test suite

22 test modules under `tests/`; **361 tests collected** (verified by `pytest --collect-only -q` in `.venv`), matching the figure in `README.md:110`. Coverage by area:

| Module | Tests | Focus |
|---|---|---|
| `test_baselines.py` | 26 | prompt construction, response parsing, citation audit, determinism harness |
| `test_criteria_logic.py` | 25 | the two Kleene short-circuits, NOT_APPLICABLE dropping, duplicate-number collapse |
| `test_calibration.py` | 23 | ECE/MCE/Brier/AUROC, PAV isotonic vs sklearn, stratified split |
| `test_metrics.py` | 23 | confusion matrix, kappa, asymmetric rates, bootstrap CI |
| `test_review_fixes.py` | 22 | regression tests for previously-found defects |
| `test_explanation_guard.py` | 20 | all five guard checks, including a faithful-rewrite-passes case |
| `test_llm_assist.py` | 19 | LLM-assist paths via `FakeLLMProvider`, retry/backoff hint parsing |
| `test_case_spec.py` | 18 | oracle independence, axis enumeration |
| `test_real_criteria.py` | 18 | the four `LCD-L37848` rules |
| `test_api.py` | 11 | endpoints, 404/422/500 paths |
| `test_llm_config.py` | 11 | per-agent provider precedence at factory and `build_graph` level |
| others | — | 9× `test_graph`, 9× `test_decision`, 9× `test_clinical_validation`, 9× `test_dependency_compat`, 7× `test_ui_contract`, 5× `test_pipeline_e2e`, 4× `test_medical_coding`, 3 each `test_explanation`/`test_fhir_extractor`/`test_retrieval`, 2× `test_chunker` |

Fixtures (`tests/conftest.py`): session-scoped `none_llm` forcing rules-only; `_index_built` building the Chroma index once and **skipping** (not failing) dependent tests when the embedding model or Chroma is unavailable (`conftest.py:28-60`). `tests/fakes.py` provides `FakeLLMProvider` (scripted responses, per-variant responses, or a handler) recording every prompt/system/temperature so "the rules ran and the LLM was not consulted" is assertable.

Notable cross-checks:

- `test_pipeline_e2e.py::test_graph_and_manual_chain_agree` — the graph and the manual chain must agree on outcome, precedence rule and driving criteria for every case (`agents/pipeline.py:12-18`).
- `test_calibration.py::test_isotonic_fit_matches_sklearn` — the hand-rolled PAV is checked against scikit-learn (`eval/calibration.py:328-332`, `pyproject.toml:55-60`).
- `test_dependency_compat.py` — guards the streamlit/starlette/fastapi version interaction described at `pyproject.toml:39-45`.

### Evaluation harness

- **Decision metrics** — `scripts/run_eval.py` over any `cases_index.json` corpus, rules-only, full graph including real retrieval. Reports accuracy, macro-F1/P/R, Cohen's kappa, confusion matrix, majority-class and always-PEND baselines, four asymmetric rates (`false_approve_rate`, `false_deny_rate`, `forced_decision_rate`, `over_pend_rate`), `hard_error_count`, per-axis error attribution, and a printed synthetic-data caveat (`eval/metrics.py:83-405`).
- **Retrieval ablation** — `scripts/run_retrieval.py` comparing hybrid vs pure-semantic on routing accuracy, recall@k, MRR, completeness cover (`rag/evaluation.py:44-84`); ground truth is `data/fhir/retrieval_labels.json`, n = 7.
- **Baseline comparison** — `scripts/run_baselines.py`, three systems, stratified subsampling, disk caching, citation-validity audit, and determinism repeats under distinct cache variants (`eval/baselines.py`, `eval/llm_cache.py:16-22`).
- **Calibration** — `scripts/run_calibration.py`, two arms (degenerate hybrid + semantic ablation), train/test split mandatory, isotonic fit refused on single-class targets (`eval/calibration.py:36-64, 300-311`).

### Corpora (verified on disk)

| Corpus | n | Distribution |
|---|---|---|
| `data/fhir` (hand-authored demo) | 7 | 3 APPROVE / 2 DENY / 2 PEND |
| `data/fhir_eval` (synthetic-policy arm) | 255 | 127 DENY / 89 PEND / 39 APPROVE |
| `data/fhir_eval_real` (authentic-CMS arm, all `LCD-L37848`) | 98 | 65 APPROVE / 24 DENY / 9 PEND |

Ground truth comes from an oracle that re-derives labels from the policy text and never imports `criteria_rules` or `criteria_logic` — the duplication is the experiment (`eval/case_spec.py:12-25`). Cases are generated by baseline + one-axis + pairwise (2-way) enumeration with no RNG, so regeneration is byte-identical (`eval/case_spec.py:766-795`).

### Reported results (as recorded in the repo)

- Decision layer, rules-only: accuracy/macro-F1/κ = 1.000 on both arms, against majority baselines 0.498 (synthetic) and 0.663 (real) — with the repo's own caveat that this measures the decision layer in isolation with retrieval held constant (`README.md:182-193`, `eval/metrics.py:86-88`).
- Baselines, `openai/gpt-oss-120b` via Groq, identical 54-case subsample: B1 acc 0.759 / macro-F1 0.716; B2 0.759 / 0.673; B3 1.000 / 1.000 (`data/BASELINES.md`, `data/baselines_all3.json`).
- Retrieval, n = 7: hybrid recall@4 5/7, MRR 0.32; pure semantic 2/7, MRR 0.21; routing 7/7 both; completeness 100% both (`README.md:216-218`).
- Calibration: `evidence_completeness` AUROC = 0.472 against decision correctness (`README.md:222-228`, restated in `core/contracts.py:355-361` and `ui/app.py:145-150`).
- `data/baselines_superseded/` retains four earlier runs with truncated arms caused by a rate-limit backoff defect, kept as evidence for the write-up rather than as results (`data/BASELINES.md`).

---

## 8. Visible gaps, TODOs, and incomplete areas

### Declared in code

1. **Nested conditional logic is flagged, not resolved.** Explicit `TODO Phase 3` — policies containing "if A then B unless C" are detected and annotated but evaluated with flat criterion logic (`agents/policy_retrieval.py:146-152`). Only one conditional criterion is actually handled, `LCD-PA-002` C2 (`agents/criteria_rules.py:30-33`, `:265-284`).
2. **Exclusion provisions are retrieved but never evaluated as independent DENY triggers.** A general exclusion engine is deferred (`agents/decision.py:60-63`).
3. **Oversize policies escalate rather than degrade.** Above `max_criteria_inline = 12` a policy is flagged for hierarchical/HITL handling, which is not implemented (`core/config.py:77-81`, `agents/policy_retrieval.py:139-145`).
4. **Sub-policy scoping missing.** Real multi-category LCDs restart criterion numbering; duplicates are merged conjunctively and reported as a known limitation rather than scoped correctly (`core/criteria_logic.py:236-291`). As a direct consequence, `LCD-L33822` and `NCD-220-2` are **deliberately not registered** in the rule table (`agents/criteria_rules.py:588-598`) — so those two real policies currently produce no digitised verdicts.
5. **Multi-policy governance is an open question.** Candidates are combined with `all_of`; whether a real payer would instead pick one governing policy is flagged, not decided (`agents/decision.py:43-49`).
6. **`HtmlPolicyLoader` and `PdfPolicyLoader` remain `NotImplementedError` stubs** (`rag/loaders.py:62-90`). Note that `CmsPdfLoader` (`rag/cms_loader.py:282`) implements the PDF path independently rather than filling in the stub.
7. **FHIR handling is a subset.** No schema validation, no reference resolution, only the first entry of a `CodeableConcept.coding` array; real EHR integration explicitly out of scope (`fhir/extractor.py:21-23`).
8. **API has no auth, rate limiting, request-size limits, CORS policy, TLS or PHI handling** (`api/main.py:22-23`).
9. **`evidence_completeness` does not discriminate correctness** (AUROC 0.472) and is structurally blind to retrieval error, so it cannot be repaired by recalibration (`core/contracts.py:355-371`, `eval/calibration.py:46-64`).
10. **Retrieval ground truth is 7 cases** — enough to show the hybrid/semantic gap, too small for percentages (`README.md:283-284`).
11. **Coverage has no passing threshold set**, deliberately, because LLM-assist paths were uncovered at the time it was written (`pyproject.toml:98-103`). That comment is now partly stale — `tests/fakes.py` and `test_llm_assist.py` (19 tests) do exercise those paths.
12. **`criteria_rules.py` digitisation is author-written**, not clinically validated; the repo notes a real system would have clinical staff author and version it (`agents/criteria_rules.py:28-33`). The perfect decision scores are framed as internal consistency, not clinical correctness (`README.md:285-286`).

### Found by inspection, not declared

13. **`pypdf` is imported but undeclared as a dependency.** `rag/cms_loader.py:129` does `from pypdf import PdfReader`, and `pypdf` appears in neither `requirements.txt` nor `pyproject.toml`. A clean install per `README.md:87` would fail on `scripts/ingest_real_policies.py`.
14. **`PolicyChunk.criterion_seq` is assigned but never persisted or read.** The chunker sets it (`rag/chunker.py:271-274`), and `contracts.py:46-54` documents it as the identity field that `criterion_no` cannot be — but `vector_store._to_meta` does not store it and `_from_meta` does not restore it (`rag/vector_store.py:53-76`). Grep confirms no other consumer exists, so the duplicate-numbering problem it was introduced to solve is still handled only by the conjunctive collapse in `criteria_logic.py`.
15. **`PolicySpec.covered_icd10` is populated for all four eval policies but never read.** Declared at `eval/case_spec.py:187`, set at `:682, :695, :704, :737`; grep finds no consumer. Coding expectations are instead derived from `_coding_status()` (`:516-525`) and, for the real policy, from the fourth field of `_L37848_DX` (`:570-576`).
16. **The real corpus is only partly usable for routing.** `data/policies_real/policy_index.json` gives `NCD-220-2` empty `cpt_codes` **and** empty `covered_icd10`, and `LCD-L33822` empty `covered_icd10`. CPT routing therefore cannot fire for `NCD-220-2` — the exact failure `cms_loader.py:349-352` warns about — and the authentic-CMS eval arm consequently covers only `LCD-L37848` (98/98 cases, verified from `data/fhir_eval_real/cases_index.json`).
17. **Two `.env` backup files are present in the working tree** (`.env.bak-groq`, `.env.bak-model`) alongside `.env`. Their contents were not opened; `.gitignore` should be checked to confirm the `.bak-*` pattern is covered, since only `.env` is named in the ignore rationale at `core/config.py:9`.
18. **Coverage artefacts are present in the repository root** (`.coverage`, `.coverage.Mac_alphionsee_in.pid22650…`), as is `.DS_Store`.
19. **`SETUP.md` has uncommitted local changes** (134 insertions / 32 deletions per `git diff --stat`), so the setup instructions on disk differ from the last commit.
20. **The graph is compiled once at import time for the module-level `app`** (`api/main.py:156`), meaning provider selection for the served app is fixed at process start; `create_app(llm=...)` is the only injection point.

---

## Cross-checks performed

- Test count claim (361) — verified by collection.
- Corpus sizes (7 / 255 / 98) and class distributions — verified by reading the three `cases_index.json` files.
- Graph topology in `README.md:19-22` — verified against `graph/workflow.py:79-92` and the generated `docs/graph.mmd`.
- Rule registry contents (15 rules across 4 policies) — verified against `agents/criteria_rules.py:580-604`.
- Baseline numbers — verified against `data/baselines_all3.json` metadata and `data/BASELINES.md`.
