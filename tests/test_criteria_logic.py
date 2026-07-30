"""
Criterion-group logic tests — pure, no index, no LLM.

These pin the SEMANTICS of the coverage-structure model. The two short-circuit
rules below are the ones that make disjunctive (real-LCD) coverage evaluate
correctly, and getting either backwards produces a system that is unsafe or
useless. They are asserted directly rather than left implicit in an end-to-end
outcome.
"""

from pa_system.core.contracts import CriterionValidation, Verdict
from pa_system.core.criteria_logic import all_of, any_of, criterion, evaluate


def _crit(no, verdict, required=True):
    return CriterionValidation(
        policy_id="P", criterion_no=no, criterion_label=f"Criterion {no}",
        criterion_text="...", source_file="P.txt", verdict=verdict,
        method="numeric", certainty=1.0, required=required)


def _verdict(tree, *pairs):
    """Evaluate `tree` against (criterion_no, verdict) pairs."""
    return evaluate(tree, [_crit(no, v) for no, v in pairs])


# =============================================================================
# all_of  (AND)
# =============================================================================

def test_all_of_met_when_every_child_met():
    ev = _verdict(all_of(criterion(1), criterion(2)), (1, Verdict.MET), (2, Verdict.MET))
    assert ev.verdict == Verdict.MET
    assert ev.driving_criteria == [1, 2]


def test_all_of_not_met_when_any_child_not_met():
    ev = _verdict(all_of(criterion(1), criterion(2)), (1, Verdict.MET), (2, Verdict.NOT_MET))
    assert ev.verdict == Verdict.NOT_MET
    # Only the failing criterion drove it — citing the satisfied one would
    # misrepresent why the request was denied.
    assert ev.driving_criteria == [2]


def test_all_of_indeterminate_when_a_child_is_unknown_and_none_failed():
    ev = _verdict(all_of(criterion(1), criterion(2)),
                  (1, Verdict.MET), (2, Verdict.INDETERMINATE))
    assert ev.verdict == Verdict.INDETERMINATE
    assert ev.unresolved_criteria == [2]


def test_all_of_definite_failure_beats_unknown():
    """STRONG AND. A failed hard requirement decides even alongside an unknown:
    resolving the unknown could not rescue coverage, so this is DENY not PEND.
    Pending here would ask the provider for evidence that cannot change the
    outcome."""
    ev = _verdict(all_of(criterion(1), criterion(2)),
                  (1, Verdict.NOT_MET), (2, Verdict.INDETERMINATE))
    assert ev.verdict == Verdict.NOT_MET
    assert ev.driving_criteria == [1]


# =============================================================================
# any_of  (OR) — the rule real CMS policies require
# =============================================================================

def test_any_of_met_when_one_child_met_others_failed():
    """The L37848 shape: "at least one of the indications". Satisfying indication
    1 while failing 2 and 3 is COVERAGE, not denial. Evaluating this
    conjunctively is the inversion bug this model exists to fix."""
    ev = _verdict(any_of(criterion(1), criterion(2), criterion(3)),
                  (1, Verdict.MET), (2, Verdict.NOT_MET), (3, Verdict.NOT_MET))
    assert ev.verdict == Verdict.MET
    # Cite ONLY the indication that established coverage.
    assert ev.driving_criteria == [1]


def test_any_of_definite_success_beats_unknown():
    """STRONG OR. Once one indication is established the policy is satisfied and
    the unresolved alternatives are irrelevant — APPROVE, not PEND. Pending here
    would demand evidence the policy never asked for."""
    ev = _verdict(any_of(criterion(1), criterion(2)),
                  (1, Verdict.MET), (2, Verdict.INDETERMINATE))
    assert ev.verdict == Verdict.MET
    assert ev.driving_criteria == [1]
    assert ev.unresolved_criteria == []


def test_any_of_not_met_only_when_every_child_failed():
    ev = _verdict(any_of(criterion(1), criterion(2)),
                  (1, Verdict.NOT_MET), (2, Verdict.NOT_MET))
    assert ev.verdict == Verdict.NOT_MET


def test_any_of_indeterminate_when_no_success_and_an_unknown_remains():
    """No indication established, but one is still unknown -> the unknown could
    yet establish coverage, so PEND is correct."""
    ev = _verdict(any_of(criterion(1), criterion(2)),
                  (1, Verdict.NOT_MET), (2, Verdict.INDETERMINATE))
    assert ev.verdict == Verdict.INDETERMINATE
    assert ev.unresolved_criteria == [2]


# =============================================================================
# NOT_APPLICABLE handling
# =============================================================================

def test_not_applicable_child_is_dropped_from_all_of():
    ev = _verdict(all_of(criterion(1), criterion(2)),
                  (1, Verdict.MET), (2, Verdict.NOT_APPLICABLE))
    assert ev.verdict == Verdict.MET
    assert 2 not in ev.driving_criteria


def test_not_applicable_child_does_not_satisfy_an_any_of():
    """A conditional criterion that didn't fire is not evidence FOR coverage."""
    ev = _verdict(any_of(criterion(1), criterion(2)),
                  (1, Verdict.NOT_MET), (2, Verdict.NOT_APPLICABLE))
    assert ev.verdict == Verdict.NOT_MET


def test_group_with_all_children_not_applicable_is_not_applicable():
    ev = _verdict(all_of(criterion(1), criterion(2)),
                  (1, Verdict.NOT_APPLICABLE), (2, Verdict.NOT_APPLICABLE))
    assert ev.verdict == Verdict.NOT_APPLICABLE


# =============================================================================
# Nesting + missing criteria
# =============================================================================

def test_nested_any_of_inside_all_of():
    """L37848's indication 2 shape: an alternative that itself has sub-criteria."""
    tree = all_of(criterion(1), any_of(criterion(2), criterion(3)))
    assert _verdict(tree, (1, Verdict.MET), (2, Verdict.NOT_MET),
                    (3, Verdict.MET)).verdict == Verdict.MET
    assert _verdict(tree, (1, Verdict.MET), (2, Verdict.NOT_MET),
                    (3, Verdict.NOT_MET)).verdict == Verdict.NOT_MET
    assert _verdict(tree, (1, Verdict.NOT_MET), (2, Verdict.MET),
                    (3, Verdict.MET)).verdict == Verdict.NOT_MET


def test_nested_all_of_inside_any_of():
    tree = any_of(criterion(1), all_of(criterion(2), criterion(3)))
    # Branch 2+3 fully satisfied establishes coverage even though 1 failed.
    ev = _verdict(tree, (1, Verdict.NOT_MET), (2, Verdict.MET), (3, Verdict.MET))
    assert ev.verdict == Verdict.MET
    assert ev.driving_criteria == [2, 3]
    # A partially satisfied branch does NOT establish coverage.
    assert _verdict(tree, (1, Verdict.NOT_MET), (2, Verdict.MET),
                    (3, Verdict.NOT_MET)).verdict == Verdict.NOT_MET


def test_criterion_named_in_tree_but_never_evaluated_is_indeterminate():
    """A structure referencing a criterion the retriever never surfaced is missing
    information, never a free pass."""
    ev = _verdict(all_of(criterion(1), criterion(2)), (1, Verdict.MET))
    assert ev.verdict == Verdict.INDETERMINATE
    assert ev.unresolved_criteria == [2]


def test_outline_records_the_structure_for_audit():
    ev = _verdict(any_of(criterion(1), criterion(2), label="indications"),
                  (1, Verdict.MET), (2, Verdict.NOT_MET))
    text = "\n".join(ev.outline)
    assert "ANY_OF" in text and "indications" in text
    assert "Criterion 1: MET" in text and "Criterion 2: NOT_MET" in text
    assert ev.rule == "any_of:satisfied"
