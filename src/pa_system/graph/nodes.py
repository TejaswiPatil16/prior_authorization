"""
nodes.py  —  graph nodes = thin adapters over the existing agents
-----------------------------------------------------------------
Each node does exactly three things: read the typed inputs it needs from state,
call ONE existing agent, and return the agent's typed output as a state update.
NO business logic lives here — retrieval/validation/coding/decision/explanation
logic stays in the Phase-2/3 agents. This is the property the dissertation calls
out: the graph orchestrates; the agents reason.

Two cross-cutting concerns are handled here, not in the agents:
  - ERROR CAPTURE: `safe_node` wraps every node so a raised exception becomes a
    PipelineError in state and the run ends cleanly (never a half-finished,
    silent output). Once `error` is set, later nodes short-circuit to no-ops.
  - PEND ROUTING: `route_after_decision` implements the conditional edge from
    Figure 2 — a PEND outcome is routed through `pend_review` (which builds the
    InformationRequest) instead of being forced through as APPROVE/DENY.

Nodes are built by a FACTORY (`make_nodes`) that binds the LLM provider and the
reference date via closures, so those never have to live in (serializable) state.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import date

from pa_system.agents.clinical_validation import ClinicalValidationAgent
from pa_system.agents.decision import DecisionAgent
from pa_system.agents.explanation import ExplanationAgent
from pa_system.agents.medical_coding import MedicalCodingAgent
from pa_system.agents.policy_retrieval import retrieve
from pa_system.core.contracts import InformationRequest, Outcome, PipelineError, Verdict
from pa_system.core.llm import LLMProvider
from pa_system.graph.state import GraphState

log = logging.getLogger("pa_system.graph")

NodeFn = Callable[[GraphState], dict]


def safe_node(name: str, fn: NodeFn) -> NodeFn:
    """Wrap a node so failures are captured, not raised. If a prior node already
    errored, this node is a no-op (the run drains quietly to END carrying the
    diagnostic). Any exception here is recorded as a PipelineError with the node
    name and a SAFE message (str(exc) only — no traceback)."""

    def wrapped(state: GraphState) -> dict:
        if state.get("error"):
            # Short-circuit: a diagnostic is already in flight. We still record a
            # trace marker because LangGraph rejects an empty (no-op) update.
            return {"trace": [f"{name}:skipped"]}
        try:
            return fn(state)
        except Exception as exc:  # noqa: BLE001 - deliberate catch-all at the orchestration seam
            log.exception("node %s failed", name)
            return {
                "error": PipelineError(node=name, error_type=type(exc).__name__, message=str(exc)),
                "trace": [f"{name}:error"],
            }

    wrapped.__name__ = f"safe_{name}"
    return wrapped


def make_nodes(llm: LLMProvider, as_of: date,
               validation_llm: LLMProvider | None = None,
               explanation_llm: LLMProvider | None = None) -> dict[str, NodeFn]:
    """Build the six nodes with `llm`/`as_of` bound in. Returns a name->node map
    the workflow builder wires together.

    `validation_llm` / `explanation_llm` let the only two LLM-using agents run on
    different providers or models. Both default to `llm`, so the single-provider
    call `make_nodes(llm, as_of)` behaves exactly as before.
    """
    validation_llm = validation_llm or llm
    explanation_llm = explanation_llm or llm

    # -- (1) Policy Retrieval ------------------------------------------------
    def retrieve_node(state: GraphState) -> dict:
        retrieval = retrieve(state["request"])
        return {"retrieval": retrieval, "trace": ["retrieve"]}

    # -- (2) Clinical Validation --------------------------------------------
    def validate_node(state: GraphState) -> dict:
        # `as_of` is read from STATE, falling back to the value bound at build
        # time. Previously the state field existed but nothing read it — the
        # closure always won — so a per-request reference date passed by a caller
        # was silently ignored. Reading it here makes the field live, which matters
        # because a real deployment evaluates recency against the REQUEST date, not
        # a constant fixed when the graph was compiled.
        reference_date = state.get("as_of") or as_of
        criteria = ClinicalValidationAgent(
            llm=validation_llm, as_of=reference_date).validate(
            state["retrieval"], state["evidence"])
        return {"criteria": criteria, "trace": ["validate"]}

    # -- (3) Medical Coding --------------------------------------------------
    def coding_node(state: GraphState) -> dict:
        coding = MedicalCodingAgent().validate(
            state["request"], state["retrieval"], state["evidence"])
        return {"coding": coding, "trace": ["code"]}

    # -- (4) Decision --------------------------------------------------------
    def decide_node(state: GraphState) -> dict:
        decision = DecisionAgent().decide(state["criteria"], state["coding"])
        return {"decision": decision, "trace": ["decide"]}

    # -- (4b) PEND review (conditional branch only) --------------------------
    def pend_review_node(state: GraphState) -> dict:
        """Only runs when the Decision is PEND. Turns the indeterminate criteria
        and unconfirmed coding flags into a concrete InformationRequest — the
        citable artifact of the PEND edge. Adds NO new judgement; it aggregates
        what the upstream agents already recorded as missing."""
        criteria = state.get("criteria", [])
        coding = state.get("coding")
        indeterminate = [c for c in criteria if c.required and c.verdict == Verdict.INDETERMINATE]
        missing: list[str] = []
        for c in indeterminate:
            missing.extend(c.missing_evidence)
        coding_warnings = [f.message for f in (coding.flags if coding else []) if f.severity == "warning"]
        info = InformationRequest(
            reason="Case pended: required evidence is missing or unconfirmable; "
                   "resolving the items below allows a final decision.",
            missing_items=sorted(set(missing)),
            unresolved_criteria=[c.criterion_no for c in indeterminate if c.criterion_no is not None],
            coding_warnings=coding_warnings,
        )
        return {"information_request": info, "trace": ["pend_review"]}

    # -- (5) Explanation -----------------------------------------------------
    def explain_node(state: GraphState) -> dict:
        explanation = ExplanationAgent(llm=explanation_llm).explain(
            state["decision"], state["criteria"], state["coding"])
        return {"explanation": explanation, "trace": ["explain"]}

    return {
        "retrieve": safe_node("retrieve", retrieve_node),
        "validate": safe_node("validate", validate_node),
        "code": safe_node("code", coding_node),
        "decide": safe_node("decide", decide_node),
        "pend_review": safe_node("pend_review", pend_review_node),
        "explain": safe_node("explain", explain_node),
    }


# --- conditional edge: the PEND branch (Figure 2) --------------------------

def route_after_decision(state: GraphState) -> str:
    """The core conditional edge. Returns the NAME of the next node:
      - "end"          if a node errored (drain cleanly to END),
      - "pend_review"  if the Decision is PEND (missing/indeterminate evidence),
      - "explain"      for APPROVE / DENY.
    Kept as a pure function of state so the branch is trivially unit-testable
    without running any agents."""
    if state.get("error"):
        return "end"
    decision = state.get("decision")
    if decision is not None and decision.outcome == Outcome.PEND:
        return "pend_review"
    return "explain"
