"""
End-to-end pipeline tests: retrieval -> validation -> coding -> decision ->
explanation, manually chained (LangGraph orchestration is Phase 4).

These assert the expected_outcome from cases_index.json is produced for all 7
synthetic cases with the LLM OFF (deterministic, free), and — most importantly —
that the two PEND cases pend for the RIGHT REASON: a specific criterion is
INDETERMINATE because its evidence is missing, NOT a wrong APPROVE/DENY.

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
