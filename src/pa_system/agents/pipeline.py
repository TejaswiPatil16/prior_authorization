"""
pipeline.py  —  the manual retrieval -> ... -> explanation chain
----------------------------------------------------------------
Phase 4 will wire the five agents together with LangGraph. Until then this
module is an EXPLICIT, hand-written chain so the full system is runnable and
testable end-to-end today. It is deliberately thin: each agent's typed output is
the next agent's typed input, with NO glue logic — which is exactly the property
that lets a graph replace this function later without touching the agents.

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
