"""
workflow.py  —  compile the graph and run it
---------------------------------------------
Builds the StateGraph from the nodes/edges and exposes runners that seed the
initial state, invoke the compiled graph, and assemble the final typed
AuthorizationResult (or raise a captured PipelineError).

TOPOLOGY (matches dissertation §2.3 / Figure 2):

    START → retrieve → validate → coding → decide ─┬─(PEND)→ pend_review → explain → END
                                                   └─(APPROVE/DENY)──────→ explain → END
                                                   └─(error)────────────────────────→ END

The only conditional edge is after `decide` (route_after_decision). The linear
edges before it are unconditional; if a node errors, downstream nodes no-op
(safe_node) and the run drains to END carrying the diagnostic — so we do not need
an error edge after every node, keeping the graph minimal and readable.

Determinism: with LLM_PROVIDER=none the whole graph is rules-only and reproducible.
"""

from __future__ import annotations

import logging
from datetime import date

from langgraph.graph import END, START, StateGraph

from pa_system.agents.clinical_validation import CORPUS_AS_OF
from pa_system.agents.policy_retrieval import request_from_case
from pa_system.core.contracts import (
    AuthorizationResult,
    FhirEvidence,
    PARequest,
    PipelineError,
)
from pa_system.core.llm import LLMProvider, get_agent_provider, get_llm_provider
from pa_system.fhir.extractor import evidence_for_case
from pa_system.graph import nodes as node_mod
from pa_system.graph.state import GraphState

log = logging.getLogger("pa_system.graph")


class PipelineFailure(RuntimeError):
    """Raised by the runners when the graph ends with a captured PipelineError.
    Carries the structured diagnostic so the API layer can surface a safe 500."""

    def __init__(self, error: PipelineError):
        self.error = error
        super().__init__(f"pipeline failed at node '{error.node}': "
                         f"{error.error_type}: {error.message}")


def build_graph(llm: LLMProvider | None = None, as_of: date | None = None):
    """Construct and compile the pipeline graph. `llm`/`as_of` are bound into the
    nodes; pass a 'none' provider for deterministic, free execution.

    PER-AGENT PROVIDERS. When `llm` is None, the two LLM-using agents resolve
    independently from settings (VALIDATION_LLM_PROVIDER / EXPLANATION_LLM_MODEL
    and friends), each falling back to the global provider when unset. An
    explicitly passed `llm` overrides both — which is what keeps
    `build_graph(llm=get_llm_provider("none"))` genuinely offline no matter what
    per-agent overrides happen to sit in a developer's .env.
    """
    as_of = as_of or CORPUS_AS_OF
    validation_llm = get_agent_provider("validation", override=llm)
    explanation_llm = get_agent_provider("explanation", override=llm)
    # Kept for the error path and for callers that introspect a single provider.
    llm = llm or validation_llm
    n = node_mod.make_nodes(llm, as_of,
                            validation_llm=validation_llm,
                            explanation_llm=explanation_llm)

    g = StateGraph(GraphState)
    for name, fn in n.items():
        g.add_node(name, fn)

    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "validate")
    g.add_edge("validate", "code")
    g.add_edge("code", "decide")

    # The conditional PEND edge (Figure 2).
    g.add_conditional_edges(
        "decide",
        node_mod.route_after_decision,
        {"pend_review": "pend_review", "explain": "explain", "end": END},
    )
    g.add_edge("pend_review", "explain")
    g.add_edge("explain", END)
    return g.compile()


# --- runners ---------------------------------------------------------------

def _assemble(state: GraphState) -> AuthorizationResult:
    """Build the typed result from the final state, or raise the captured error.
    Assembly lives in the runner (not a node) so nodes stay single-purpose."""
    err = state.get("error")
    if err is not None:
        raise PipelineFailure(err)
    request: PARequest = state["request"]
    return AuthorizationResult(
        case_id=request.case_id,
        request=request,
        retrieval=state["retrieval"],
        criteria=state.get("criteria", []),
        coding=state["coding"],
        decision=state["decision"],
        explanation=state["explanation"],
        information_request=state.get("information_request"),
        trace=state.get("trace", []),
    )


def run_request_graph(request: PARequest, evidence: FhirEvidence,
                      llm: LLMProvider | None = None, as_of: date | None = None,
                      graph=None) -> AuthorizationResult:
    """Run the compiled graph for an arbitrary request + already-extracted FHIR
    evidence. `graph` may be passed to reuse a compiled instance; otherwise one
    is built for this call."""
    as_of = as_of or CORPUS_AS_OF
    graph = graph or build_graph(llm=llm, as_of=as_of)
    final = graph.invoke({"request": request, "evidence": evidence, "as_of": as_of})
    return _assemble(final)


def run_case_graph(case_id: str, llm: LLMProvider | None = None,
                   as_of: date | None = None, graph=None) -> AuthorizationResult:
    """End-to-end on one synthetic case THROUGH THE COMPILED GRAPH (the Phase-4
    equivalent of pipeline.run_case). Retrieval runs inside the graph; only the
    request + evidence are seeded here."""
    request = request_from_case(case_id)
    evidence = evidence_for_case(case_id)
    return run_request_graph(request, evidence, llm=llm, as_of=as_of, graph=graph)


def export_mermaid(llm: LLMProvider | None = None) -> str:
    """Return the compiled graph as Mermaid text — drop straight into the
    dissertation so the figure is the ACTUAL compiled graph, not a hand drawing.
    Uses a 'none' provider by default (structure is provider-independent)."""
    graph = build_graph(llm=llm or get_llm_provider("none"))
    return graph.get_graph().draw_mermaid()
