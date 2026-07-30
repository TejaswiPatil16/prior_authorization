"""
Decision-metrics tests.

Two kinds:

  1. CROSS-VALIDATION against scikit-learn. eval/metrics.py implements accuracy,
     per-class precision/recall/F1, macro averages and Cohen's kappa by hand,
     because a dissertation should show the formula and because a metrics module
     nobody can audit is worse than none. The risk of hand-rolling is a silent
     arithmetic bug that quietly flatters the system, so every formula is asserted
     equal to sklearn's on generated label sets. sklearn is a TEST-only dependency.

  2. BEHAVIOURAL tests for the things sklearn has no opinion about: the four
     asymmetric error rates, the always-PEND baseline warning, exclusion of
     pipeline errors, and per-axis error attribution.
"""

import random

import pytest

from pa_system.eval.metrics import (
    LABELS,
    Prediction,
    accuracy_of,
    bootstrap_ci,
    cohen_kappa,
    compute,
    confusion_matrix,
    errors_by_axis,
    macro_f1_of,
    misclassified,
    predictions_from_rows,
    render_report,
)

sklearn_metrics = pytest.importorskip(
    "sklearn.metrics", reason="scikit-learn is a test-only dependency (pip install -e '.[dev]')")


def _preds(pairs, axes=None, varied=()):
    return [Prediction(case_id=f"C{i}", expected=e, predicted=p,
                       axes=axes, varied_axes=varied)
            for i, (e, p) in enumerate(pairs)]


def _random_pairs(n, seed, labels=LABELS):
    """Deterministic pseudo-random (expected, predicted) pairs."""
    rng = random.Random(seed)
    return [(rng.choice(labels), rng.choice(labels)) for _ in range(n)]


# =============================================================================
# 1. Cross-validation against scikit-learn
# =============================================================================

@pytest.mark.parametrize("seed", [1, 7, 42, 1234])
def test_accuracy_matches_sklearn(seed):
    pairs = _random_pairs(200, seed)
    m = compute(_preds(pairs))
    expected = sklearn_metrics.accuracy_score([e for e, _ in pairs], [p for _, p in pairs])
    assert m.accuracy == pytest.approx(expected)


@pytest.mark.parametrize("seed", [1, 7, 42, 1234])
def test_per_class_precision_recall_f1_match_sklearn(seed):
    pairs = _random_pairs(200, seed)
    y_true = [e for e, _ in pairs]
    y_pred = [p for _, p in pairs]
    m = compute(_preds(pairs))

    prec, rec, f1, support = sklearn_metrics.precision_recall_fscore_support(
        y_true, y_pred, labels=list(LABELS), average=None, zero_division=0)

    for i, label in enumerate(LABELS):
        got = m.per_class[label]
        assert got.precision == pytest.approx(prec[i]), f"{label} precision"
        assert got.recall == pytest.approx(rec[i]), f"{label} recall"
        assert got.f1 == pytest.approx(f1[i]), f"{label} F1"
        assert got.support == support[i], f"{label} support"


@pytest.mark.parametrize("seed", [1, 7, 42, 1234])
def test_macro_averages_match_sklearn(seed):
    pairs = _random_pairs(200, seed)
    y_true = [e for e, _ in pairs]
    y_pred = [p for _, p in pairs]
    m = compute(_preds(pairs))

    prec, rec, f1, _ = sklearn_metrics.precision_recall_fscore_support(
        y_true, y_pred, labels=list(LABELS), average="macro", zero_division=0)
    assert m.macro_precision == pytest.approx(prec)
    assert m.macro_recall == pytest.approx(rec)
    assert m.macro_f1 == pytest.approx(f1)


@pytest.mark.parametrize("seed", [1, 7, 42, 1234])
def test_cohen_kappa_matches_sklearn(seed):
    pairs = _random_pairs(200, seed)
    m = compute(_preds(pairs))
    expected = sklearn_metrics.cohen_kappa_score(
        [e for e, _ in pairs], [p for _, p in pairs], labels=list(LABELS))
    assert m.cohen_kappa == pytest.approx(expected)


def test_confusion_matrix_matches_sklearn():
    pairs = _random_pairs(150, seed=99)
    mine = confusion_matrix(_preds(pairs))
    theirs = sklearn_metrics.confusion_matrix(
        [e for e, _ in pairs], [p for _, p in pairs], labels=list(LABELS))
    for i, e in enumerate(LABELS):
        for j, p in enumerate(LABELS):
            assert mine[e][p] == theirs[i][j], f"cell ({e},{p})"


def test_kappa_is_one_on_perfect_agreement_and_near_zero_on_chance():
    perfect = compute(_preds([(c, c) for c in LABELS] * 20))
    assert perfect.cohen_kappa == pytest.approx(1.0)
    # Shuffled labels should land near zero (chance agreement), not near accuracy.
    chance = compute(_preds(_random_pairs(600, seed=5)))
    assert abs(chance.cohen_kappa) < 0.15


# =============================================================================
# 2. Asymmetric error rates
# =============================================================================

def test_false_approve_rate_is_over_deny_support_only():
    """3 of 4 truly-DENY cases wrongly approved -> 0.75, regardless of how many
    APPROVE or PEND cases exist."""
    pairs = ([("DENY", "APPROVE")] * 3 + [("DENY", "DENY")]
             + [("APPROVE", "APPROVE")] * 10 + [("PEND", "PEND")] * 10)
    m = compute(_preds(pairs))
    assert m.false_approve_rate == pytest.approx(0.75)
    assert m.false_deny_rate == 0.0


def test_false_deny_rate_is_over_approve_support_only():
    pairs = [("APPROVE", "DENY")] * 2 + [("APPROVE", "APPROVE")] * 2 + [("DENY", "DENY")] * 50
    m = compute(_preds(pairs))
    assert m.false_deny_rate == pytest.approx(0.5)
    assert m.false_approve_rate == 0.0


def test_forced_decision_rate_counts_pend_cases_that_were_decided():
    """The failure mode the design targets: committing to a verdict on evidence
    that does not support one."""
    pairs = [("PEND", "APPROVE"), ("PEND", "DENY"), ("PEND", "PEND"), ("PEND", "PEND")]
    m = compute(_preds(pairs))
    assert m.forced_decision_rate == pytest.approx(0.5)
    assert m.over_pend_rate == 0.0


def test_over_pend_rate_counts_decidable_cases_that_were_pended():
    pairs = [("APPROVE", "PEND"), ("DENY", "PEND"), ("APPROVE", "APPROVE"), ("DENY", "DENY")]
    m = compute(_preds(pairs))
    assert m.over_pend_rate == pytest.approx(0.5)
    assert m.forced_decision_rate == 0.0


def test_hard_errors_count_only_approve_deny_confusions():
    """PEND-involving mistakes trigger human review; APPROVE<->DENY confusions do
    not. Only the latter are 'confident and wrong'."""
    pairs = [("APPROVE", "DENY"), ("DENY", "APPROVE"), ("PEND", "APPROVE"), ("APPROVE", "PEND")]
    assert compute(_preds(pairs)).hard_error_count == 2


def test_rates_are_zero_not_nan_when_a_class_is_absent():
    """No DENY cases at all -> false-approve rate is 0.0 with support 0, never NaN
    poisoning the report."""
    m = compute(_preds([("APPROVE", "APPROVE"), ("PEND", "PEND")]))
    assert m.false_approve_rate == 0.0
    assert m.per_class["DENY"].support == 0


# =============================================================================
# 3. Baselines, invalid predictions, notes
# =============================================================================

def test_always_pend_baseline_is_the_pend_share():
    pairs = [("PEND", "PEND")] * 7 + [("APPROVE", "APPROVE")] * 3
    m = compute(_preds(pairs))
    assert m.always_pend_accuracy == pytest.approx(0.7)
    assert m.majority_baseline_accuracy == pytest.approx(0.7)


def test_note_fires_when_system_fails_to_beat_always_pend():
    """A system that scores at or below always-PEND has not earned its
    complexity, and the report must say so rather than print a respectable-looking
    accuracy."""
    pairs = [("PEND", "PEND")] * 6 + [("APPROVE", "PEND")] * 4
    m = compute(_preds(pairs))
    assert m.accuracy == pytest.approx(0.6)
    assert any("always-PEND" in n for n in m.notes)


def test_invalid_predictions_are_excluded_not_scored_as_correct():
    """A pipeline crash must never be silently counted — as correct OR as a
    specific misclassification."""
    pairs = [("APPROVE", "APPROVE"), ("DENY", "ERROR"), ("PEND", "MISSING")]
    m = compute(_preds(pairs))
    assert m.n == 1
    assert m.invalid_predictions == 2
    assert m.accuracy == pytest.approx(1.0)
    assert any("EXCLUDED" in n for n in m.notes)


def test_empty_input_does_not_raise():
    m = compute([])
    assert m.n == 0 and m.accuracy == 0.0 and m.macro_f1 == 0.0


# =============================================================================
# 4. Error attribution and reporting
# =============================================================================

def test_errors_by_axis_localises_a_single_root_cause():
    """The reason cases are generated from axes: attribution, not just a count."""
    preds = [
        Prediction("a", "PEND", "DENY", axes={"dx": "absent"}, varied_axes=("dx",)),
        Prediction("b", "PEND", "DENY", axes={"dx": "absent"}, varied_axes=("dx",)),
        Prediction("c", "DENY", "DENY", axes={"dx": "absent"}, varied_axes=("dx",)),
        Prediction("d", "APPROVE", "APPROVE", axes={"imaging": "stale"},
                   varied_axes=("imaging",)),
    ]
    rows = errors_by_axis(preds)
    assert len(rows) == 1
    assert rows[0]["axis"] == "dx"
    assert rows[0]["errors"] == 2
    assert rows[0]["cases_touching_axis"] == 3
    assert rows[0]["error_rate"] == pytest.approx(2 / 3)
    assert rows[0]["by_value"] == {"'absent'": 2}


def test_misclassified_returns_only_disagreements():
    preds = _preds([("APPROVE", "APPROVE"), ("DENY", "PEND")])
    wrong = misclassified(preds)
    assert [p.case_id for p in wrong] == ["C1"]


def test_predictions_from_rows_marks_absent_predictions_as_missing():
    rows = [{"case_id": "X1", "expected_outcome": "APPROVE",
             "axes": {"dx": "a"}, "varied_axes": ["dx"]},
            {"case_id": "X2", "expected_outcome": "DENY"}]
    preds = predictions_from_rows(rows, {"X1": "APPROVE"})
    assert preds[0].predicted == "APPROVE" and preds[0].varied_axes == ("dx",)
    assert preds[1].predicted == "MISSING"
    assert compute(preds).invalid_predictions == 1


def test_render_report_includes_the_key_figures_and_the_caveat():
    m = compute(_preds(_random_pairs(60, seed=3)))
    text = render_report(m, title="T")
    for fragment in ("macro-F1", "Cohen's kappa", "always-PEND", "false-approve",
                     "forced-decision", "over-pend", "SYNTHETIC DATA"):
        assert fragment in text, fragment


# =============================================================================
# 5. Bootstrap
# =============================================================================

def test_bootstrap_ci_is_deterministic_and_brackets_the_estimate():
    preds = _preds(_random_pairs(120, seed=11))
    first = bootstrap_ci(preds, macro_f1_of, n_resamples=300)
    second = bootstrap_ci(preds, macro_f1_of, n_resamples=300)
    assert first == second, "fixed seed must make the interval reproducible"
    lo, hi = first
    assert lo <= compute(preds).macro_f1 <= hi


def test_bootstrap_ci_is_degenerate_on_perfect_agreement():
    """All resamples score 1.0, so the interval collapses — worth asserting so the
    100% result on the synthetic corpus is understood as zero-variance, not as a
    suspiciously narrow CI."""
    preds = _preds([(c, c) for c in LABELS] * 30)
    assert bootstrap_ci(preds, accuracy_of, n_resamples=200) == (1.0, 1.0)


def test_bootstrap_ci_handles_empty_input():
    assert bootstrap_ci([], macro_f1_of, n_resamples=10) == (0.0, 0.0)
