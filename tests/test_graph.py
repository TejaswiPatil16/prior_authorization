"""
Graph orchestration tests — everything runs through the COMPILED LangGraph
(not the Phase-3 manual chain), with the LLM off.

The two properties that matter most for Phase 4:
  1. all 7 synthetic cases produce their expected outcome through the graph
     (3 APPROVE, 2 DENY, 2 PEND);
  2. the CONDITIONAL PEND EDGE fires for exactly CASE-003 and CASE-007 — proven
     via the execution `trace` and the InformationRequest the pend branch builds.

Plus: the pure routing function and the node-level error capture, tested in
isolation (no agents / no index) so the orchestration seam is covered directly.
"""

import json
from pathlib import Path

import pytest

from pa_system.core.contracts import Decision, Outcome
from pa_system.graph.nodes import route_after_decision
from pa_system.graph.workflow import PipelineFailure, build_graph, run_case_graph

ROOT = Path(__file__).resolve().parents[1]


def _cases():
    return json.loads((ROOT / "data" / "fhir" / "cases_index.json").read_text(encoding="utf-8"))


def _decision(outcome: Outcome) -> Decision:
    return Decision(outcome=outcome, evidence_completeness=0.5, completeness_basis="x", precedence_rule="x")


# ---- pure conditional-edge logic (no index, no agents) --------------------

def test_route_sends_pend_to_review():
    assert route_after_decision({"decision": _decision(Outcome.PEND)}) == "pend_review"


def test_route_sends_approve_and_deny_to_explain():
    assert route_after_decision({"decision": _decision(Outcome.APPROVE)}) == "explain"
    assert route_after_decision({"decision": _decision(Outcome.DENY)}) == "explain"


def test_route_sends_error_to_end():
    from pa_system.core.contracts import PipelineError
    state = {"error": PipelineError(node="decide", error_type="X", message="boom")}
    assert route_after_decision(state) == "end"


# ---- node error capture (no index needed: retrieve is patched to raise) ----

def test_node_failure_is_captured_not_raised(monkeypatch, none_llm):
    """If a node raises, the run ends cleanly with a PipelineError naming the
    node — never a half-finished silent output."""
    import pa_system.graph.nodes as nodes

    def boom(_request):
        raise RuntimeError("simulated retrieval outage")

    monkeypatch.setattr(nodes, "retrieve", boom)
    with pytest.raises(PipelineFailure) as excinfo:
        run_case_graph("CASE-001", llm=none_llm)   # fresh graph picks up the patch
    assert excinfo.value.error.node == "retrieve"
    assert excinfo.value.error.error_type == "RuntimeError"
    assert "simulated retrieval outage" in excinfo.value.error.message


# ---- full compiled-graph runs (need the vector index) ---------------------

@pytest.mark.parametrize("case", _cases(), ids=lambda c: c["case_id"])
def test_expected_outcome_through_compiled_graph(case, built_index, none_llm):
    result = run_case_graph(case["case_id"], llm=none_llm)
    assert result.decision.outcome.value == case["expected_outcome"], (
        f"{case['case_id']}: expected {case['expected_outcome']}, got "
        f"{result.decision.outcome.value} (trace={result.trace})")


def test_outcome_distribution_through_graph(built_index, none_llm):
    graph = build_graph(llm=none_llm)
    outcomes = [run_case_graph(c["case_id"], llm=none_llm, graph=graph).decision.outcome
                for c in _cases()]
    assert outcomes.count(Outcome.APPROVE) == 3
    assert outcomes.count(Outcome.DENY) == 2
    assert outcomes.count(Outcome.PEND) == 2


@pytest.mark.parametrize("case_id,driver_no", [("CASE-003", 2), ("CASE-007", 3)])
def test_pend_conditional_edge_fires(case_id, driver_no, built_index, none_llm):
    """The pend_review node runs ONLY on the PEND branch and produces an
    InformationRequest that names the missing evidence."""
    result = run_case_graph(case_id, llm=none_llm)
    assert result.decision.outcome == Outcome.PEND
    assert "pend_review" in result.trace                     # the conditional edge fired
    assert result.information_request is not None
    assert result.information_request.missing_items          # concrete gaps listed
    assert driver_no in result.information_request.unresolved_criteria


@pytest.mark.parametrize("case_id", ["CASE-001", "CASE-002", "CASE-004", "CASE-005", "CASE-006"])
def test_non_pend_cases_skip_pend_review(case_id, built_index, none_llm):
    """APPROVE/DENY cases must NOT take the pend branch."""
    result = run_case_graph(case_id, llm=none_llm)
    assert "pend_review" not in result.trace
    assert result.information_request is None


def test_trace_reflects_linear_pipeline(built_index, none_llm):
    result = run_case_graph("CASE-001", llm=none_llm)
    assert result.trace == ["retrieve", "validate", "code", "decide", "explain"]
