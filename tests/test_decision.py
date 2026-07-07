"""
Decision Agent tests — pure, no index. We build CriterionValidation lists and a
CodingResult by hand to exercise the precedence ladder and the confidence
heuristic exactly, including the three-way outcome and NOT_APPLICABLE handling.
"""

from pa_system.agents.decision import DecisionAgent
from pa_system.core.contracts import (
    CodingFlag, CodingResult, CriterionValidation, Outcome, Verdict,
)


def _crit(no, verdict, certainty=1.0, required=True):
    return CriterionValidation(
        policy_id="P", criterion_no=no, criterion_label=f"Criterion {no}",
        criterion_text="...", source_file="P.txt", verdict=verdict,
        method="numeric", certainty=certainty, required=required)


def _coding(flags=None):
    return CodingResult(policy_id="P", flags=flags or [])


def test_all_met_approves():
    d = DecisionAgent().decide([_crit(1, Verdict.MET), _crit(2, Verdict.MET)], _coding())
    assert d.outcome == Outcome.APPROVE and d.precedence_rule == "all_required_met"


def test_any_not_met_denies():
    d = DecisionAgent().decide([_crit(1, Verdict.MET), _crit(2, Verdict.NOT_MET)], _coding())
    assert d.outcome == Outcome.DENY and 2 in d.driving_criteria


def test_indeterminate_pends_not_denies_or_approves():
    """The most important precedence property: an unknown must PEND, never be
    coerced into APPROVE or DENY."""
    d = DecisionAgent().decide([_crit(1, Verdict.MET), _crit(2, Verdict.INDETERMINATE, certainty=0.0)], _coding())
    assert d.outcome == Outcome.PEND and 2 in d.driving_criteria


def test_not_met_takes_precedence_over_indeterminate():
    """DENY > PEND: a failed hard requirement decides even if another criterion
    is unknown."""
    crits = [_crit(1, Verdict.NOT_MET), _crit(2, Verdict.INDETERMINATE, certainty=0.0)]
    assert DecisionAgent().decide(crits, _coding()).outcome == Outcome.DENY


def test_coding_error_can_independently_deny():
    crits = [_crit(1, Verdict.MET), _crit(2, Verdict.MET)]
    coding = _coding([CodingFlag(type="icd_not_covered", severity="error", message="m")])
    d = DecisionAgent().decide(crits, coding)
    assert d.outcome == Outcome.DENY and d.precedence_rule == "coding_error"


def test_not_applicable_excluded_from_required_set():
    """A NOT_APPLICABLE (conditional) criterion neither blocks nor drives."""
    crits = [_crit(1, Verdict.MET), _crit(2, Verdict.NOT_APPLICABLE, required=False)]
    assert DecisionAgent().decide(crits, _coding()).outcome == Outcome.APPROVE


def test_confidence_is_mean_certainty_and_uncalibrated():
    crits = [_crit(1, Verdict.MET, certainty=1.0), _crit(2, Verdict.MET, certainty=0.75)]
    d = DecisionAgent().decide(crits, _coding())
    assert d.confidence == 0.88  # round((1.0 + 0.75)/2, 2)
    assert d.calibrated is False


def test_indeterminate_lowers_confidence():
    high = DecisionAgent().decide([_crit(1, Verdict.MET), _crit(2, Verdict.MET)], _coding()).confidence
    low = DecisionAgent().decide(
        [_crit(1, Verdict.MET), _crit(2, Verdict.INDETERMINATE, certainty=0.0)], _coding()).confidence
    assert low < high
