# Dissertation figures — Mermaid sources

All five figures are derived strictly from the code in this repository at branch `final_viva`, HEAD `5cfe54b`.
Every node corresponds to a real module, function, class or data directory; the source of each element is cited in the HTML comment above its block.

---

## FIGURE 4.1 — High-level system architecture

*Caption: Layered architecture of the prior-authorization system — five agents orchestrated by LangGraph over a shared typed-contract core, with retrieval grounded in a Chroma-indexed policy corpus and evidence extracted from synthetic FHIR bundles.*

<!--
Sources for every element in this block:
  Streamlit UI ................ ui/app.py:55-388
  CLI scripts ................. scripts/run_eval.py, scripts/run_graph.py, scripts/demo.py, scripts/build_index.py (18 files in scripts/)
  FastAPI app + endpoints ..... src/pa_system/api/main.py:64-156
  HTTP boundary schemas ....... src/pa_system/api/schemas.py:17-60
  build_graph / runners ....... src/pa_system/graph/workflow.py:55-144
  graph nodes + safe_node ..... src/pa_system/graph/nodes.py:42-161
  GraphState .................. src/pa_system/graph/state.py:36-58
  Agent 1 Policy Retrieval .... src/pa_system/agents/policy_retrieval.py:112-163
  Agent 2 Clinical Validation . src/pa_system/agents/clinical_validation.py:53-153
  Agent 3 Medical Coding ...... src/pa_system/agents/medical_coding.py:41-117
  Agent 4 Decision ............ src/pa_system/agents/decision.py:81-242
  Agent 5 Explanation ......... src/pa_system/agents/explanation.py:56-145
  Digitised criterion rules ... src/pa_system/agents/criteria_rules.py:580-612
  Digitised policy structure .. src/pa_system/agents/policy_logic.py:38-116
  Explanation guard ........... src/pa_system/agents/explanation_guard.py:147-207
  Typed contracts ............. src/pa_system/core/contracts.py:24-451
  Settings .................... src/pa_system/core/config.py:27-149
  Three-valued criterion logic  src/pa_system/core/criteria_logic.py:82-320
  Policy code catalogue ....... src/pa_system/core/policy_index.py:30-86
  LLM provider adapters ....... src/pa_system/core/llm.py:130-336
  Chunker ..................... src/pa_system/rag/chunker.py:104-275
  Embedder .................... src/pa_system/rag/embedder.py:21-36
  Chroma wrapper .............. src/pa_system/rag/vector_store.py:26-112
  Tiered routing .............. src/pa_system/rag/routing.py:23-70
  Synthetic loader ............ src/pa_system/rag/loaders.py:35-59
  CMS PDF loader .............. src/pa_system/rag/cms_loader.py:282-407
  Retrieval metrics ........... src/pa_system/rag/evaluation.py:44-84
  FHIR extractor .............. src/pa_system/fhir/extractor.py:126-167
  Evaluation harness .......... src/pa_system/eval/ (case_spec, dataset, metrics, baselines, calibration, llm_cache)
  Data directories ............ data/policies/, data/policies_real/, data/chroma/, data/fhir/, data/fhir_eval/, data/fhir_eval_real/
-->

```mermaid
flowchart TB
    subgraph CLIENTS["Clients"]
        ST["Streamlit decision explorer<br/><i>ui/app.py</i>"]
        CLI["CLI runners<br/><i>scripts/run_eval.py, run_graph.py, demo.py</i>"]
        HTTP["HTTP client<br/>GET /health /cases /cases/{id}<br/>POST /authorize"]
    end

    subgraph API["API layer — src/pa_system/api/"]
        MAIN["create_app + _guard<br/><i>api/main.py</i>"]
        SCH["AuthorizeRequest, CaseSummary,<br/>HealthResponse, ErrorResponse<br/><i>api/schemas.py</i>"]
    end

    subgraph GRAPH["Orchestration — src/pa_system/graph/"]
        WF["build_graph, run_case_graph,<br/>run_request_graph, export_mermaid<br/><i>graph/workflow.py</i>"]
        ND["6 nodes + safe_node +<br/>route_after_decision<br/><i>graph/nodes.py</i>"]
        STATE["GraphState TypedDict<br/><i>graph/state.py</i>"]
    end

    subgraph AGENTS["Agents — src/pa_system/agents/"]
        A1["1. Policy Retrieval<br/><i>policy_retrieval.py</i>"]
        A2["2. Clinical Validation<br/><i>clinical_validation.py</i>"]
        A3["3. Medical Coding<br/><i>medical_coding.py</i>"]
        A4["4. Decision<br/><i>decision.py</i>"]
        A5["5. Explanation<br/><i>explanation.py</i>"]
        KR["criteria_rules.py<br/>15 digitised rules"]
        KS["policy_logic.py<br/>declared criterion trees"]
        KG["explanation_guard.py<br/>5 mechanical checks"]
    end

    subgraph CORE["Core — src/pa_system/core/"]
        CT["contracts.py<br/>typed pydantic contracts"]
        CFG["config.py<br/>Settings from .env"]
        CLG["criteria_logic.py<br/>Kleene all_of / any_of"]
        PIX["policy_index.py<br/>covered CPT / ICD-10"]
        LLM["llm.py<br/>provider adapter"]
    end

    subgraph RAG["RAG — src/pa_system/rag/"]
        LOAD["loaders.py / cms_loader.py"]
        CHK["chunker.py"]
        EMB["embedder.py<br/>all-MiniLM-L6-v2"]
        RT["routing.py<br/>tiered policy routing"]
        VS["vector_store.py"]
        REV["evaluation.py<br/>recall@k, MRR"]
    end

    subgraph FHIRPKG["FHIR — src/pa_system/fhir/"]
        EX["extractor.py<br/>Bundle to FhirEvidence"]
    end

    subgraph PROVIDERS["LLM provider layer — core/llm.py"]
        PN["NoneProvider<br/>rules-only default"]
        PG["GeminiProvider<br/>google-generativeai"]
        PO["OpenAIProvider<br/>OpenAI / Groq / OpenRouter"]
    end

    subgraph DATA["Data on disk"]
        DP["data/policies/<br/>3 synthetic LCD/NCD + policy_index.json"]
        DPR["data/policies_real/<br/>3 authentic CMS PDFs + index"]
        DC[("data/chroma/<br/>ChromaDB, cosine space")]
        DF["data/fhir/ (7)<br/>data/fhir_eval/ (255)<br/>data/fhir_eval_real/ (98)"]
    end

    subgraph EVAL["Evaluation harness — src/pa_system/eval/ (offline, one-way)"]
        EV["case_spec.py independent oracle<br/>dataset.py, metrics.py,<br/>baselines.py, calibration.py, llm_cache.py"]
    end

    ST --> WF
    CLI --> WF
    HTTP --> MAIN
    MAIN --- SCH
    MAIN --> WF
    WF --> ND
    ND --- STATE
    ND --> A1
    ND --> A2
    ND --> A3
    ND --> A4
    ND --> A5

    A1 --> RT
    A1 --> VS
    A1 --> EMB
    A2 --> KR
    A2 --> EX
    A3 --> PIX
    A4 --> KS
    A4 --> CLG
    A5 --> KG

    A2 -. "only when a rule defers" .-> LLM
    A5 -. "rephrase only, then verified" .-> LLM
    LLM --> PN
    LLM --> PG
    LLM --> PO

    RT --> PIX
    VS --> DC
    LOAD --> CHK
    CHK --> EMB
    EMB --> VS
    LOAD --> DP
    LOAD --> DPR
    PIX --> DP
    PIX --> DPR
    EX --> DF
    REV --> A1

    CFG -.-> RAG
    CFG -.-> CORE
    CT -.-> AGENTS
    CT -.-> API
    EV -. "scores, never imported by the pipeline" .-> WF
```

---

## FIGURE 4.2 — Compiled LangGraph topology

*Caption: The compiled LangGraph pipeline; `route_after_decision` is the single conditional edge, sending PEND cases through `pend_review` before explanation and draining a captured node error straight to END.*

<!--
Sources for every element in this block:
  Node names, edges, dotted conditional edges .... docs/graph.mmd (generated by export_mermaid())
  Edge construction ............................. src/pa_system/graph/workflow.py:79-92
  route_after_decision return values
    "pend_review" | "explain" | "end" ........... src/pa_system/graph/nodes.py:149-161
  safe_node error capture / skip behaviour ...... src/pa_system/graph/nodes.py:42-63
  pend_review builds InformationRequest ......... src/pa_system/graph/nodes.py:110-129
  Agent bound behind each node .................. src/pa_system/graph/nodes.py:80-135
Topology is identical to docs/graph.mmd; only edge labels and the agent annotations are added.
-->

```mermaid
graph TD
    __start__(["__start__"]):::first
    retrieve["retrieve<br/><i>Agent 1 — policy_retrieval.retrieve</i>"]
    validate["validate<br/><i>Agent 2 — ClinicalValidationAgent.validate</i>"]
    code["code<br/><i>Agent 3 — MedicalCodingAgent.validate</i>"]
    decide["decide<br/><i>Agent 4 — DecisionAgent.decide</i>"]
    pend_review["pend_review<br/><i>builds InformationRequest</i>"]
    explain["explain<br/><i>Agent 5 — ExplanationAgent.explain</i>"]
    __end__(["__end__"]):::last

    __start__ --> retrieve
    retrieve --> validate
    validate --> code
    code --> decide
    pend_review --> explain
    explain --> __end__

    decide -. "route_after_decision = pend_review<br/>(outcome == PEND)" .-> pend_review
    decide -. "route_after_decision = explain<br/>(outcome == APPROVE or DENY)" .-> explain
    decide -. "route_after_decision = end<br/>(a node errored)" .-> __end__

    classDef default fill:#f2f0ff,line-height:1.2
    classDef first fill-opacity:0
    classDef last fill:#bfb6fc
```

---

## FIGURE 4.3 — Policy retrieval routing decision flow

*Caption: Tiered routing inside the Policy Retrieval Agent — deterministic CPT matching first, semantic search only as fallback, with the pure-semantic ablation path bypassing CPT routing entirely.*

<!--
Sources for every element in this block:
  retrieve() orchestration, one embedding reused ... src/pa_system/agents/policy_retrieval.py:112-121
  mode == "semantic" ablation branch .............. src/pa_system/rag/routing.py:51-53
  load_policy_index + CPT match ................... src/pa_system/rag/routing.py:56-57, core/policy_index.py:30-41
  len(matches) == 1 -> tier "cpt_exact", score 1.0  src/pa_system/rag/routing.py:59-63
  len(matches) > 1  -> tier "cpt_multi" ........... src/pa_system/rag/routing.py:64-66
  no match -> tier "semantic_fallback" ............ src/pa_system/rag/routing.py:68-70
  _semantic_candidates ranking (best chunk/policy)  src/pa_system/rag/routing.py:23-44
  Stage B scoped semantic top-k ................... src/pa_system/agents/policy_retrieval.py:124-128
  Stage A all-provisions completeness set ......... src/pa_system/agents/policy_retrieval.py:130-137
  oversize + conditional-logic notes .............. src/pa_system/agents/policy_retrieval.py:139-152
  settings.retrieval_mode / top_k / max_criteria_inline  src/pa_system/core/config.py:66-86
-->

```mermaid
flowchart TD
    REQ["PARequest<br/>cpts, icd10, requested_service, clinical_text<br/><i>core/contracts.py</i>"]
    EMB["embed_query clinical_text<br/><i>rag/embedder.py</i>"]
    MODE{"settings.retrieval_mode<br/><i>core/config.py</i>"}

    SEMONLY["_semantic_candidates<br/>tier = 'semantic'<br/><i>rag/routing.py</i>"]
    IDX["load_policy_index<br/>policy_index.json<br/><i>core/policy_index.py</i>"]
    MATCH{"policies sharing any<br/>requested CPT code"}

    T1["Tier cpt_exact<br/>1 candidate, score 1.0"]
    T2["Tier cpt_multi<br/>all matches returned"]
    T3["_semantic_candidates<br/>tier = 'semantic_fallback'<br/>ranked by best chunk cosine"]

    CAND["candidate_policies + routing_method<br/><i>PolicyCandidate</i>"]
    STAGEB["Stage B — grounding<br/>vector_store.query top_k, scoped to candidates<br/><i>rag/vector_store.py</i>"]
    STAGEA["Stage A — completeness<br/>vector_store.get_chunks per candidate<br/>criterion + exclusion + documentation"]
    NOTES{"len criteria > max_criteria_inline (12)<br/>or has_conditional_logic ?"}
    FLAG["append to oversize_policies / notes<br/>flagged, not resolved"]
    OUT["RetrievalResult<br/>candidate_policies, routing_method,<br/>applicable_criteria, applicable_provisions,<br/>top_matches, oversize_policies, notes"]

    REQ --> EMB --> MODE
    MODE -- "'semantic' (ablation arm)" --> SEMONLY --> CAND
    MODE -- "'hybrid' (default)" --> IDX --> MATCH
    MATCH -- "exactly 1" --> T1 --> CAND
    MATCH -- "more than 1" --> T2 --> CAND
    MATCH -- "none" --> T3 --> CAND
    CAND --> STAGEB --> STAGEA --> NOTES
    NOTES -- yes --> FLAG --> OUT
    NOTES -- no --> OUT
```

---

## FIGURE 4.4 — Criterion logic tree: real LCD L37848

*Caption: Declared coverage structure for LCD L37848 — a disjunctive `any_of` over four alternative indications, evaluated under Kleene strong three-valued logic, with each indication's internal and/or logic handled inside its own digitised rule.*

<!--
Sources for every element in this block:
  Group / Leaf / all_of / any_of / criterion constructors ... src/pa_system/core/criteria_logic.py:82-121
  POLICY_LOGIC["LCD-L37848"] = any_of(1,2,3,4) + label ..... src/pa_system/agents/policy_logic.py:73-79
  Verbatim policy quotes for the four indications .......... src/pa_system/agents/policy_logic.py:44-56
  Internal sub-logic of each indication (C1 a-i any-of;
    C2 all-of a,b + any-of c,d,e; C3 all-of a-d; C4 single) . src/pa_system/agents/policy_logic.py:61-72
  Rules implementing that sub-logic ........................ src/pa_system/agents/criteria_rules.py:414-576, registry :595-598
  any_of strong-OR short-circuit ........................... src/pa_system/core/criteria_logic.py:211-219
  all_of default for undeclared policies ................... src/pa_system/agents/policy_logic.py:96-109
  Undeclared L33822 / NCD-220-2 rationale .................. src/pa_system/agents/policy_logic.py:81-92
  LogicEvaluation output fields ............................ src/pa_system/core/criteria_logic.py:129-144, :294-320
-->

```mermaid
flowchart TD
    subgraph DECLARED["Declared structure — policy_logic.POLICY_LOGIC['LCD-L37848']"]
        ROOT{{"Group op = any_of<br/>label: 'Coverage indications — patient must<br/>meet at least 1 (L37848)'"}}
        L1["Leaf criterion(1)<br/>instability due to any 1 of nine causes"]
        L2["Leaf criterion(2)<br/>symptomatic spinal deformity"]
        L3["Leaf criterion(3)<br/>revision surgery for pseudarthrosis"]
        L4["Leaf criterion(4)<br/>symptomatic neural compression"]
        ROOT --> L1
        ROOT --> L2
        ROOT --> L3
        ROOT --> L4
    end

    subgraph RULES["Per-criterion rules — agents/criteria_rules.py (sub-logic stays inside the rule)"]
        R1["_l37848_c1<br/>instability AND any-of 9 causes a–i"]
        R2["_l37848_c2<br/>all-of a,b AND any-of c,d,e<br/>non-op >= 12 mo; >=5 cm | >=10 deg | >30 deg"]
        R3["_l37848_c3<br/>all-of a,b,c,d; >= 12 months since prior surgery"]
        R4["_l37848_c4<br/>single condition; asymptomatic/incidental -> NOT_MET"]
    end

    L1 --> R1
    L2 --> R2
    L3 --> R3
    L4 --> R4

    R1 --> VERD["per-criterion Verdict<br/>MET | NOT_MET | INDETERMINATE | NOT_APPLICABLE"]
    R2 --> VERD
    R3 --> VERD
    R4 --> VERD

    VERD --> EVAL["criteria_logic.evaluate tree, criteria<br/>strong-OR: any MET wins over any INDETERMINATE"]
    EVAL --> RES["LogicEvaluation<br/>verdict, rule = 'any_of:satisfied',<br/>driving_criteria = the branch that passed,<br/>unresolved_criteria, outline"]

    subgraph FALLBACK["Undeclared policies — policy_logic.logic_for fallback"]
        DEF{{"Group op = all_of<br/>label: 'all coverage criteria required'"}}
        DL["Leaf per criterion the retriever surfaced<br/>e.g. LCD-PA-001 criteria 1..4,<br/>LCD-L33822 and NCD-220-2 (deliberately undeclared)"]
        DEF --> DL
    end

    DEF -. "conjunctive default — the safe direction<br/>to be wrong in" .-> EVAL
```

---

## FIGURE 5.1 — End-to-end sequence: `POST /authorize` with `CASE-001`

*Caption: Full request trace for synthetic case CASE-001 (CPT 22612, lumbar spinal fusion, expected APPROVE) from HTTP boundary through every graph node to the typed `AuthorizationResult`.*

<!--
Sources for every interaction in this block, in order:
  POST /authorize handler, exactly-one validation, 404 check .. src/pa_system/api/main.py:112-136, :55-61
  _guard -> PipelineFailure -> HTTP 500 ....................... src/pa_system/api/main.py:141-152
  graph compiled once at startup .............................. src/pa_system/api/main.py:78
  run_case_graph / run_request_graph / _assemble .............. src/pa_system/graph/workflow.py:129, :117-126, :97-114
  request_from_case ........................................... src/pa_system/agents/policy_retrieval.py:30-56
  evidence_for_case -> load_bundle -> extract_evidence ........ src/pa_system/fhir/extractor.py:165, :156, :142
  retrieve_node ............................................... src/pa_system/graph/nodes.py:80-82
  retrieve: embed_query, routing.route, query, get_chunks ..... src/pa_system/agents/policy_retrieval.py:112-152
  load_policy_index ........................................... src/pa_system/core/policy_index.py:30-41
  validate_node + as_of from state ............................ src/pa_system/graph/nodes.py:85-96
  ClinicalValidationAgent._validate_one, get_rule ............. src/pa_system/agents/clinical_validation.py:75-97, criteria_rules.py:607
  LCD-PA-001 rules c1..c4 ..................................... src/pa_system/agents/criteria_rules.py:143-222
  coding_node + MedicalCodingAgent.validate ................... src/pa_system/graph/nodes.py:99-102, medical_coding.py:44-117
  codes_for_policies .......................................... src/pa_system/core/policy_index.py:62-86
  decide_node + DecisionAgent.decide .......................... src/pa_system/graph/nodes.py:105-107, decision.py:85-144
  logic_for + evaluate ........................................ src/pa_system/agents/policy_logic.py:96, core/criteria_logic.py:294
  route_after_decision ........................................ src/pa_system/graph/nodes.py:149-161
  explain_node + ExplanationAgent.explain ..................... src/pa_system/graph/nodes.py:132-135, explanation.py:63-100
  guard.verify (skipped when provider disabled) ............... src/pa_system/agents/explanation_guard.py:147
  case data ................................................... data/fhir/cases_index.json, data/fhir/CASE-001.json
-->

```mermaid
sequenceDiagram
    autonumber
    actor C as Client
    participant API as api/main.py
    participant WF as graph/workflow.py
    participant PR as agents/policy_retrieval.py
    participant FE as fhir/extractor.py
    participant G as compiled StateGraph
    participant VS as rag/ vector_store + embedder + routing
    participant DB as data/chroma + policy_index.json
    participant CV as agents/clinical_validation.py
    participant CR as agents/criteria_rules.py
    participant MC as agents/medical_coding.py
    participant DA as agents/decision.py
    participant CL as core/criteria_logic.py
    participant EA as agents/explanation.py

    C->>API: POST /authorize {"case_id": "CASE-001"}
    API->>API: reject unless exactly one of case_id / bundle (else 422)
    API->>API: _case_ids from cases_index.json (else 404)
    API->>WF: _guard(run_case_graph, llm=provider, graph=app.state.graph)

    WF->>PR: request_from_case("CASE-001")
    PR-->>WF: PARequest cpts=["22612"], icd10, clinical_text
    WF->>FE: evidence_for_case("CASE-001")
    FE-->>WF: FhirEvidence (conditions, observations, medications, encounters, procedures)
    WF->>G: invoke {request, evidence, as_of = CORPUS_AS_OF 2026-07-08}

    Note over G: node 1 — retrieve (wrapped by safe_node)
    G->>PR: retrieve(request)
    PR->>VS: embed_query(clinical_text)
    PR->>VS: routing.route(request, collection, query_vec)
    VS->>DB: load_policy_index -> CPT 22612 matches LCD-PA-001
    VS-->>PR: candidates=[LCD-PA-001], method="cpt_exact"
    PR->>DB: Stage B query top_k scoped to candidate
    PR->>DB: Stage A get_chunks criterion / exclusion / documentation
    PR-->>G: RetrievalResult

    Note over G: node 2 — validate
    G->>CV: validate(retrieval, evidence, as_of)
    loop each retrieved criterion chunk
        CV->>CR: get_rule("LCD-PA-001", n)
        CR-->>CV: RuleOutcome (verdict, method, certainty, evidence_used)
        alt rule sets needs_llm and provider enabled
            CV->>CV: _resolve_with_llm -> method="llm", certainty=0.6
        else provider is NoneProvider
            CV->>CV: keep INDETERMINATE — never guess
        end
    end
    CV-->>G: list[CriterionValidation] with policy provenance

    Note over G: node 3 — code
    G->>MC: validate(request, retrieval, evidence)
    MC->>DB: codes_for_policies(["LCD-PA-001"])
    MC-->>G: CodingResult (flags empty, consistent = true)

    Note over G: node 4 — decide
    G->>DA: decide(criteria, coding)
    DA->>CL: evaluate(logic_for("LCD-PA-001", [1,2,3,4]), criteria)
    CL-->>DA: LogicEvaluation verdict=MET, rule="all_of:satisfied"
    DA-->>G: Decision APPROVE, precedence_rule="all_required_met", evidence_completeness

    G->>G: route_after_decision -> "explain" (pend_review skipped; PEND would build InformationRequest)

    Note over G: node 5 — explain
    G->>EA: explain(decision, criteria, coding)
    EA->>EA: build grounded template (criterion lines + citations + coding line)
    EA-->>G: Explanation generated_by="template" (LLM disabled, guard not invoked)

    G-->>WF: final GraphState, trace = [retrieve, validate, code, decide, explain]
    WF->>WF: _assemble -> AuthorizationResult (or raise PipelineFailure)
    WF-->>API: AuthorizationResult
    API-->>C: 200 + AuthorizationResult JSON

    Note over API,G: any node exception is captured by safe_node into PipelineError,<br/>downstream nodes no-op, _guard returns HTTP 500 with the node diagnostic and no traceback
```
