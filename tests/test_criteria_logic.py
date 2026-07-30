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


# =============================================================================
# The real declared structure — LCD L37848
# =============================================================================

def test_l37848_is_declared_disjunctive():
    """The policy that motivated this module. Transcribed from the ingested
    document: "A patient must have at least 1 of the following:" over four
    indications. If this ever becomes all_of, real covered patients get denied."""
    from pa_system.agents.policy_logic import POLICY_LOGIC, is_declared

    assert is_declared("LCD-L37848")
    tree = POLICY_LOGIC["LCD-L37848"]
    assert tree.op == "any_of"
    assert sorted(tree.criteria()) == [1, 2, 3, 4]


def test_l37848_covers_a_patient_meeting_only_one_indication():
    """THE INVERSION THIS MODEL EXISTS TO FIX.

    The four indications describe different clinical presentations, so meeting one
    and failing the others is the NORMAL case, not an edge case. Under the flat
    conjunctive evaluation used before criterion groups, this patient was DENIED by
    a policy that plainly covers them."""
    from pa_system.agents.policy_logic import logic_for
    from pa_system.core.criteria_logic import all_of, criterion, evaluate

    verdicts = [_crit(1, Verdict.MET), _crit(2, Verdict.NOT_MET),
                _crit(3, Verdict.NOT_MET), _crit(4, Verdict.NOT_MET)]

    declared = evaluate(logic_for("LCD-L37848", [1, 2, 3, 4]), verdicts)
    assert declared.verdict == Verdict.MET, "instability alone must establish coverage"
    assert declared.driving_criteria == [1], "cite only the indication that qualified"

    # What the old flat reading would have produced, for contrast.
    conjunctive = evaluate(all_of(*[criterion(n) for n in (1, 2, 3, 4)]), verdicts)
    assert conjunctive.verdict == Verdict.NOT_MET
    assert declared.verdict != conjunctive.verdict, (
        "the declared structure must change the answer — otherwise the group model "
        "is doing nothing on the one real policy that needs it")


def test_l37848_denies_only_when_every_indication_fails():
    from pa_system.agents.policy_logic import logic_for
    from pa_system.core.criteria_logic import evaluate

    tree = logic_for("LCD-L37848", [1, 2, 3, 4])
    assert evaluate(tree, [_crit(n, Verdict.NOT_MET) for n in (1, 2, 3, 4)]
                    ).verdict == Verdict.NOT_MET


def test_l37848_pends_when_no_indication_is_established_but_one_is_unknown():
    """An unresolved alternative could still establish coverage, so PEND is right."""
    from pa_system.agents.policy_logic import logic_for
    from pa_system.core.criteria_logic import evaluate

    tree = logic_for("LCD-L37848", [1, 2, 3, 4])
    result = evaluate(tree, [_crit(1, Verdict.NOT_MET), _crit(2, Verdict.INDETERMINATE),
                             _crit(3, Verdict.NOT_MET), _crit(4, Verdict.NOT_MET)])
    assert result.verdict == Verdict.INDETERMINATE
    assert result.unresolved_criteria == [2]


def test_undeclared_real_policies_stay_conjunctive():
    """L33822's criterion 5 explicitly requires "criteria (1)-(4) above are met", so
    the all_of fallback is correct. NCD 220.2 is left undeclared because its chunked
    criterion numbers are the chunker's, not the policy's."""
    from pa_system.agents.policy_logic import is_declared, logic_for

    for pid in ("LCD-L33822", "NCD-220-2"):
        assert not is_declared(pid)
        assert logic_for(pid, [1, 2, 3]).op == "all_of"


# =============================================================================
# Duplicate criterion numbers — found by ingesting real CMS policies
# =============================================================================

def test_duplicate_criterion_numbers_do_not_silently_drop_a_criterion():
    """THE REAL-DATA BUG. Two of three ingested CMS policies reuse criterion
    numbers across device/service subsections (L33822: 1,2,1,2,3,4,5; NCD 220.2:
    1,2,3,1,2). The verdict map was a dict comprehension keyed by criterion_no, so
    the second "Criterion 1" overwrote the first and a coverage requirement
    disappeared from the decision with no error and no trace."""
    from pa_system.core.criteria_logic import collapse_duplicate_numbers

    verdicts, notes = collapse_duplicate_numbers(
        [_crit(1, Verdict.MET), _crit(1, Verdict.NOT_MET), _crit(2, Verdict.MET)])
    # The NOT_MET must survive rather than be overwritten by order of arrival.
    assert verdicts[1] == Verdict.NOT_MET
    assert verdicts[2] == Verdict.MET
    assert notes and "appears 2 times" in notes[0]


def test_duplicate_combination_is_conservative_in_both_orders():
    """Order of arrival must not change the answer — the old bug was order-dependent."""
    from pa_system.core.criteria_logic import collapse_duplicate_numbers

    a, _ = collapse_duplicate_numbers([_crit(1, Verdict.MET), _crit(1, Verdict.NOT_MET)])
    b, _ = collapse_duplicate_numbers([_crit(1, Verdict.NOT_MET), _crit(1, Verdict.MET)])
    assert a[1] == b[1] == Verdict.NOT_MET

    c, _ = collapse_duplicate_numbers([_crit(1, Verdict.MET), _crit(1, Verdict.INDETERMINATE)])
    d, _ = collapse_duplicate_numbers([_crit(1, Verdict.INDETERMINATE), _crit(1, Verdict.MET)])
    assert c[1] == d[1] == Verdict.INDETERMINATE


def test_duplicate_collision_is_surfaced_in_the_outline():
    """A silently-combined collision would be as bad as a silently-dropped one."""
    ev = evaluate(all_of(criterion(1)), [_crit(1, Verdict.MET), _crit(1, Verdict.NOT_MET)])
    assert ev.verdict == Verdict.NOT_MET
    assert any("appears 2 times" in line for line in ev.outline)


def test_no_collision_note_when_numbering_is_unique():
    """The synthetic corpus must be unaffected — no spurious warnings."""
    ev = evaluate(all_of(criterion(1), criterion(2)),
                  [_crit(1, Verdict.MET), _crit(2, Verdict.MET)])
    assert ev.verdict == Verdict.MET
    assert not any("appears" in line for line in ev.outline)


def test_chunker_assigns_unique_criterion_seq_even_when_numbers_repeat():
    """criterion_no is the document's own numbering and may repeat; criterion_seq
    is assigned by the chunker and must not."""
    from pa_system.core.contracts import RawPolicy
    from pa_system.rag.chunker import chunk_policy

    raw = RawPolicy(
        policy_id="P", title="T", policy_type="LCD", source_file="f.txt",
        text=("COVERAGE CRITERIA\n"
              "1. First device, first requirement.\n"
              "2. First device, second requirement.\n"
              "COVERAGE CRITERIA\n"
              "1. Second device, first requirement.\n"
              "2. Second device, second requirement.\n"))
    criteria = [c for c in chunk_policy(raw) if c.section == "criterion"]
    seqs = [c.criterion_seq for c in criteria]
    assert len(seqs) == len(set(seqs)), f"criterion_seq must be unique, got {seqs}"
    assert all(s is not None for s in seqs)
