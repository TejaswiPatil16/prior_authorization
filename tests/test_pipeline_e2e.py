"""
End-to-end tests for the MANUALLY CHAINED pipeline (agents/pipeline.py).

These assert the expected_outcome from cases_index.json is produced for all 7
synthetic cases with the LLM OFF (deterministic, free), and — most importantly —
that the two PEND cases pend for the RIGHT REASON: a specific criterion is
INDETERMINATE because its evidence is missing, NOT a wrong APPROVE/DENY.

WHY THIS MODULE STILL EXISTS NOW THAT THE GRAPH DOES
LangGraph shipped, and the API runs the compiled graph — so agents/pipeline.py
is no longer "the" execution path. It is kept deliberately, as a reference chain:
it is the plainest possible statement of what the five agents do in what order,
with no orchestration framework in the way, and it is the thing the graph is
supposed to be equivalent to.

That is only a defensible reason to keep two execution paths IF the equivalence
is asserted rather than assumed. Two paths that are merely believed to agree are
technical debt: one can be fixed, or broken, without the other noticing, and this
suite would stay green either way. `test_graph_and_manual_chain_agree` at the
bottom of this file is what converts the duplication into a checked invariant.
Delete that test and the second execution path stops earning its keep.

Depends on `built_index` (real retrieval); SKIPs if the embedding model/Chroma
is unavailable, like the Phase-2 suite.
"""

import json
from pathlib import Path

import pytest

from pa_system.agents.clinical_validation import CORPUS_AS_OF as AS_OF
from pa_system.agents.pipeline import run_case
from pa_system.core.contracts import Outcome, Verdict

ROOT = Path(__file__).resolve().parents[1]


def _cases():
    path = ROOT / "data" / "fhir" / "cases_index.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", _cases(), ids=lambda c: c["case_id"])
def test_expected_outcome_end_to_end(case, built_index, none_llm):
    result = run_case(case["case_id"], llm=none_llm, as_of=AS_OF)
    assert result.decision.outcome.value == case["expected_outcome"], (
        f"{case['case_id']}: expected {case['expected_outcome']}, "
        f"got {result.decision.outcome.value} via {result.decision.precedence_rule}")


def test_outcome_distribution(built_index, none_llm):
    """Sanity on the whole set: 3 APPROVE, 2 DENY, 2 PEND."""
    outcomes = [run_case(c["case_id"], llm=none_llm, as_of=AS_OF).decision.outcome
                for c in _cases()]
    assert outcomes.count(Outcome.APPROVE) == 3
    assert outcomes.count(Outcome.DENY) == 2
    assert outcomes.count(Outcome.PEND) == 2


@pytest.mark.parametrize("case_id,driver_no", [("CASE-003", 2), ("CASE-007", 3)])
def test_pend_is_driven_by_missing_evidence(case_id, driver_no, built_index, none_llm):
    """The single most important correctness property: missing evidence ->
    INDETERMINATE -> PEND, never a wrong APPROVE/DENY."""
    result = run_case(case_id, llm=none_llm, as_of=AS_OF)
    assert result.decision.outcome == Outcome.PEND
    driver = next(c for c in result.criteria if c.criterion_no == driver_no)
    assert driver.verdict == Verdict.INDETERMINATE
    assert driver.missing_evidence, "the pending criterion must name what evidence is missing"
    assert driver_no in result.decision.driving_criteria


def test_explanation_is_reconstructable_and_grounded(built_index, none_llm):
    """Every explanation line cites a policy source; the LLM is off so it's the
    deterministic template."""
    result = run_case("CASE-001", llm=none_llm, as_of=AS_OF)
    exp = result.explanation
    assert exp.generated_by == "template"
    assert exp.criterion_lines and all(exp.citations)
    assert result.decision.outcome.value in exp.text


# =============================================================================
# The two execution paths must agree
# =============================================================================

def test_graph_and_manual_chain_agree(built_index, none_llm):
    """agents/pipeline.py and the compiled LangGraph must produce the SAME
    decision for every case.

    This is the test that justifies keeping both. The graph and the manual chain
    construct the same four agents in the same order, so any divergence means one
    of them has drifted — a node dropped, an argument bound differently, an agent
    constructed with the wrong reference date. None of that shows up in the other
    tests in this file or in test_graph.py, because each of those exercises only
    one path and both would keep passing.

    Outcome, precedence rule and driving criteria are all compared. Comparing the
    outcome alone would miss a divergence that reaches the right answer by the
    wrong route, which is precisely the class of bug an orchestration rewrite
    introduces.
    """
    from pa_system.graph import build_graph, run_case_graph

    graph = build_graph(llm=none_llm)
    disagreements = []

    for case in _cases():
        cid = case["case_id"]
        manual = run_case(cid, llm=none_llm, as_of=AS_OF).decision
        viagraph = run_case_graph(cid, llm=none_llm, graph=graph).decision

        if (manual.outcome, manual.precedence_rule, manual.driving_criteria) != (
                viagraph.outcome, viagraph.precedence_rule, viagraph.driving_criteria):
            disagreements.append(
                f"{cid}: manual={manual.outcome.value}/{manual.precedence_rule}"
                f"/{manual.driving_criteria} vs "
                f"graph={viagraph.outcome.value}/{viagraph.precedence_rule}"
                f"/{viagraph.driving_criteria}")

    assert not disagreements, (
        "the manual chain and the compiled graph have diverged:\n  "
        + "\n  ".join(disagreements))
