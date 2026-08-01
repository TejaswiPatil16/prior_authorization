"""
pipeline.py  —  the manual retrieval -> ... -> explanation chain
----------------------------------------------------------------
STATUS: this is NOT the production execution path. LangGraph shipped, the API
runs the compiled graph (graph/workflow.py), and that is what the evaluation
harness scores. This module is kept on purpose as a REFERENCE CHAIN.

It survives for two reasons. First, it is the plainest available statement of
what the five agents do and in what order, with no orchestration framework in
between — useful when the question is "what does this system actually do?"
rather than "how is it wired?". Second, it is the thing the graph is supposed to
be equivalent to, and that equivalence is asserted, not assumed:
tests/test_pipeline_e2e.py::test_graph_and_manual_chain_agree compares outcome,
precedence rule and driving criteria across both paths for every case.

Without that test this file would be plain duplication — a second implementation
that can silently drift from the first while the suite stays green. If the test
is ever deleted, delete this module too.

It is deliberately thin: each agent's typed output is the next agent's typed
input, with NO glue logic — which is exactly the property that let the graph
replace this function without touching the agents.

    PARequest
      -> Policy Retrieval  -> RetrievalResult
      -> Clinical Validation -> list[CriterionValidation]
      -> Medical Coding    -> CodingResult
      -> Decision          -> Decision
      -> Explanation       -> Explanation
      => AuthorizationResult (everything, with provenance intact)

Rules-only by default in tests: pass an LLMProvider backed by 'none' (or set
LLM_PROVIDER=none) and the whole chain is deterministic and free.
"""

from __future__ import annotations

from datetime import date

from pa_system.agents.clinical_validation import CORPUS_AS_OF, ClinicalValidationAgent
from pa_system.agents.decision import DecisionAgent
from pa_system.agents.explanation import ExplanationAgent
from pa_system.agents.medical_coding import MedicalCodingAgent
from pa_system.agents.policy_retrieval import request_from_case, retrieve
from pa_system.core.contracts import AuthorizationResult, PARequest, RetrievalResult
from pa_system.core.llm import LLMProvider, get_llm_provider
from pa_system.fhir.extractor import extract_evidence


def run_pipeline(request: PARequest, retrieval: RetrievalResult, bundle: dict,
                 llm: LLMProvider | None = None, as_of: date | None = None
                 ) -> AuthorizationResult:
    """Run the four Phase-3 agents over a request + its retrieval + FHIR bundle.
    Retrieval is passed in (already done by the Policy Retrieval Agent) so this
    stays a pure downstream chain."""
    llm = llm or get_llm_provider()
    as_of = as_of or CORPUS_AS_OF
    evidence = extract_evidence(bundle, case_id=request.case_id)

    criteria = ClinicalValidationAgent(llm=llm, as_of=as_of).validate(retrieval, evidence)
    coding = MedicalCodingAgent().validate(request, retrieval, evidence)
    decision = DecisionAgent().decide(criteria, coding)
    explanation = ExplanationAgent(llm=llm).explain(decision, criteria, coding)

    return AuthorizationResult(
        case_id=request.case_id,
        request=request,
        retrieval=retrieval,
        criteria=criteria,
        coding=coding,
        decision=decision,
        explanation=explanation,
    )


def run_case(case_id: str, llm: LLMProvider | None = None, as_of: date | None = None
             ) -> AuthorizationResult:
    """End-to-end on one synthetic case, INCLUDING retrieval. This is the single
    entry point tests and the summary script use."""
    from pa_system.fhir.extractor import load_bundle
    request = request_from_case(case_id)
    retrieval = retrieve(request)
    bundle = load_bundle(case_id)
    return run_pipeline(request, retrieval, bundle, llm=llm, as_of=as_of)
