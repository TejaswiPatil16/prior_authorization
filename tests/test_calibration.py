"""
Calibration tests.

Two kinds, mirroring test_metrics.py:
  1. CROSS-VALIDATION of the hand-rolled isotonic regression and AUROC against
     scikit-learn. Both are implemented directly so the algorithms are visible in
     the dissertation; sklearn is a test-only dependency used to prove they are
     right.
  2. BEHAVIOURAL tests for the interpretation guards — the degenerate case, the
     vacuous-calibration case, and the refusal to fit a single-class target. Those
     guards are the difference between an honest results section and one that
     claims "ECE improved to 0.025" from a fit that learned only the base rate.
"""

import pytest

from pa_system.eval.calibration import (
    CalibrationPoint,
    analyse,
    auroc,
    brier_score,
    expected_calibration_error,
    fit_isotonic,
    maximum_calibration_error,
    reliability_bins,
    stratified_split,
)

sklearn_iso = pytest.importorskip(
    "sklearn.isotonic", reason="scikit-learn is a test-only dependency")
sklearn_metrics = pytest.importorskip("sklearn.metrics")


def _pts(pairs):
    return [CalibrationPoint(f"C{i}", c, ok) for i, (c, ok) in enumerate(pairs)]


def _synthetic(n=200, seed=7, informative=True, miscalibrated=False):
    """Deterministic synthetic points.

    Three regimes, and the distinction between the last two is easy to get wrong:

      informative=False   correctness independent of confidence. Discriminative
                          power ~ chance. Models the semantic-ablation finding.
      informative=True    P(correct) == confidence. Discriminative AND ALREADY
                          PERFECTLY CALIBRATED — so isotonic regression has nothing
                          to fix here, and using this as the positive control for
                          "calibration reduces ECE" is a broken test.
      miscalibrated=True  P(correct) == sqrt(confidence) > confidence. Still
                          discriminative, but systematically UNDERCONFIDENT, which
                          is what a real recalibration is supposed to repair.
    """
    import random
    rng = random.Random(seed)
    out = []
    for i in range(n):
        conf = rng.random()
        if not informative:
            p = 0.7
        elif miscalibrated:
            p = conf ** 0.5
        else:
            p = conf
        out.append(CalibrationPoint(f"C{i}", conf, rng.random() < p))
    return out


# =============================================================================
# 1. Cross-validation against scikit-learn
# =============================================================================

@pytest.mark.parametrize("seed", [1, 7, 42])
def test_auroc_matches_sklearn(seed):
    points = _synthetic(200, seed)
    mine = auroc(points)
    theirs = sklearn_metrics.roc_auc_score(
        [p.correct for p in points], [p.confidence for p in points])
    assert mine == pytest.approx(theirs)


@pytest.mark.parametrize("seed", [1, 7, 42])
def test_brier_matches_sklearn(seed):
    points = _synthetic(200, seed)
    mine = brier_score(points)
    theirs = sklearn_metrics.brier_score_loss(
        [p.correct for p in points], [p.confidence for p in points])
    assert mine == pytest.approx(theirs)


@pytest.mark.parametrize("seed", [1, 7, 42])
def test_isotonic_fit_matches_sklearn(seed):
    """The pool-adjacent-violators implementation must agree with the reference."""
    points = _synthetic(150, seed)
    mine = fit_isotonic(points)
    assert mine is not None

    reference = sklearn_iso.IsotonicRegression(
        out_of_bounds="clip", y_min=0.0, y_max=1.0)
    reference.fit([p.confidence for p in points], [float(p.correct) for p in points])

    # Compare the fitted maps on a grid rather than internal representations —
    # both are piecewise-constant but may place block boundaries differently while
    # describing the same function.
    grid = [i / 50 for i in range(51)]
    for x in grid:
        assert mine.predict(x) == pytest.approx(float(reference.predict([x])[0]), abs=0.05), \
            f"isotonic maps diverge at x={x}"


def test_isotonic_output_is_monotone_non_decreasing():
    calibrator = fit_isotonic(_synthetic(150, seed=3))
    grid = [i / 100 for i in range(101)]
    values = [calibrator.predict(x) for x in grid]
    assert all(b >= a - 1e-9 for a, b in zip(values, values[1:], strict=False))


def test_isotonic_reduces_heldout_ece_on_a_miscalibrated_but_informative_score():
    """The positive control: a discriminative score that is systematically
    underconfident must be improved by calibration, on data the map never saw.

    Note the generator: P(correct) = sqrt(conf), NOT P(correct) = conf. An earlier
    version of this test used the latter, which is already perfectly calibrated by
    construction — so isotonic could only add fitting noise and the test failed for
    the right reason. If this control ever regresses, check the generator before the
    implementation."""
    points = _synthetic(600, seed=11, informative=True, miscalibrated=True)
    train, test = stratified_split(points)
    calibrator = fit_isotonic(train)
    assert calibrator is not None
    before = expected_calibration_error(test)
    after = expected_calibration_error(calibrator.apply(test))
    assert after < before, f"ECE should improve: {before:.3f} -> {after:.3f}"


def test_isotonic_leaves_an_already_calibrated_score_roughly_alone():
    """Complementary control: with P(correct) == conf the score is already
    calibrated, so recalibration must not make it substantially worse."""
    points = _synthetic(600, seed=11, informative=True, miscalibrated=False)
    train, test = stratified_split(points)
    calibrator = fit_isotonic(train)
    before = expected_calibration_error(test)
    after = expected_calibration_error(calibrator.apply(test))
    assert after < before + 0.08


# =============================================================================
# 2. Metric behaviour on hand-checkable inputs
# =============================================================================

def test_perfect_calibration_has_zero_ece():
    """Two bins whose accuracy exactly equals their mean confidence."""
    points = _pts([(0.25, True)] + [(0.25, False)] * 3      # bin 0.2-0.3: acc 0.25
                  + [(0.75, True)] * 3 + [(0.75, False)])    # bin 0.7-0.8: acc 0.75
    assert expected_calibration_error(points) == pytest.approx(0.0)


def test_ece_is_weighted_by_bin_size():
    """A big well-calibrated bin must dominate a tiny badly-calibrated one —
    otherwise a handful of outliers would swamp the headline figure."""
    points = _pts([(0.95, True)] * 99 + [(0.05, True)])
    # bin 0.9-1.0: gap 0.05 over 99 cases; bin 0.0-0.1: gap 0.95 over 1 case
    expected = (99 / 100) * 0.05 + (1 / 100) * 0.95
    assert expected_calibration_error(points) == pytest.approx(expected)


def test_mce_reports_the_worst_bin_not_the_average():
    """MCE exists precisely to surface what ECE's weighting hides."""
    points = _pts([(0.95, True)] * 99 + [(0.05, True)])
    assert maximum_calibration_error(points) == pytest.approx(0.95)
    assert expected_calibration_error(points) < 0.1


def test_bins_are_equal_width_and_empty_ones_omitted():
    bins = reliability_bins(_pts([(0.05, True), (0.95, False)]), n_bins=10)
    assert len(bins) == 2
    assert bins[0].lo == 0.0 and bins[0].hi == pytest.approx(0.1)
    assert bins[1].lo == pytest.approx(0.9)


def test_confidence_of_exactly_one_lands_in_the_top_bin():
    """Guards an off-by-one: int(1.0 * 10) == 10 would index past the last bin."""
    bins = reliability_bins(_pts([(1.0, True)]), n_bins=10)
    assert len(bins) == 1 and bins[0].hi == pytest.approx(1.0)


def test_auroc_is_none_when_every_decision_is_correct():
    """Nothing to discriminate. Returning 0.5 or 1.0 would both be misread."""
    assert auroc(_pts([(0.9, True), (0.4, True)])) is None


def test_auroc_gives_half_credit_for_ties():
    assert auroc(_pts([(0.5, True), (0.5, False)])) == pytest.approx(0.5)


def test_auroc_is_one_for_a_perfectly_separating_score():
    assert auroc(_pts([(0.9, True), (0.8, True), (0.2, False)])) == pytest.approx(1.0)


# =============================================================================
# 3. The interpretation guards
# =============================================================================

def test_all_correct_input_is_flagged_degenerate():
    report = analyse(_pts([(0.6, True), (0.8, True), (0.4, True)]))
    assert report.degenerate is True
    assert any("DEGENERATE" in n for n in report.notes)
    assert report.auroc is None


def test_isotonic_refuses_to_fit_a_single_class_target():
    """PAV on all-positive labels returns the constant 1.0, which scores ECE = 0 on
    any test set while having learned nothing. Refusing is the honest answer."""
    assert fit_isotonic(_pts([(0.3, True), (0.9, True)])) is None
    assert fit_isotonic(_pts([(0.3, False), (0.9, False)])) is None
    assert fit_isotonic([]) is None


def test_near_constant_score_is_flagged_vacuous():
    """A constant predictor at the base rate is perfectly calibrated and useless.
    Without this flag its ECE ~ 0 reads as a success."""
    points = _pts([(0.70, True)] * 7 + [(0.70, False)] * 3)
    report = analyse(points)
    assert report.vacuous is True
    assert report.ece == pytest.approx(0.0, abs=0.01)
    assert any("VACUOUS" in n for n in report.notes)


def test_non_discriminating_score_is_flagged_even_when_spread_out():
    """The semantic-ablation finding: confidence varies widely but carries no
    information about correctness."""
    report = analyse(_synthetic(300, seed=5, informative=False))
    assert report.discriminates is False
    assert any("NO DISCRIMINATION" in n for n in report.notes)


def test_informative_score_is_not_flagged():
    """Negative control: the guards must not fire on a genuinely useful score, or
    they would be noise rather than signal."""
    report = analyse(_synthetic(400, seed=9, informative=True))
    assert report.discriminates is True
    assert report.vacuous is False
    assert not any("NO DISCRIMINATION" in n for n in report.notes)


def test_overconfidence_and_underconfidence_are_named_distinctly():
    """Direction matters: overconfidence invites unwarranted trust, whereas
    underconfidence merely wastes reviewer attention."""
    over = analyse(_pts([(0.95, False)] * 5 + [(0.95, True)] * 5))
    under = analyse(_pts([(0.15, True)] * 9 + [(0.15, False)]))
    assert any("OVERCONFIDENT" in n for n in over.notes)
    assert any("UNDERCONFIDENT" in n for n in under.notes)


# =============================================================================
# 4. Splitting
# =============================================================================

def test_split_preserves_the_error_ratio():
    """Errors are the minority class; an unstratified split can leave the test half
    with almost none, making post-calibration ECE unmeasurable."""
    points = _pts([(0.8, True)] * 90 + [(0.3, False)] * 10)
    train, test = stratified_split(points, test_fraction=0.5)
    assert sum(not p.correct for p in train) == 5
    assert sum(not p.correct for p in test) == 5


def test_split_is_deterministic_and_partitions_exactly():
    points = _synthetic(120, seed=13)
    a1, b1 = stratified_split(points)
    a2, b2 = stratified_split(points)
    assert [p.case_id for p in a1] == [p.case_id for p in a2]
    assert [p.case_id for p in b1] == [p.case_id for p in b2]
    ids = {p.case_id for p in a1} | {p.case_id for p in b1}
    assert len(ids) == len(points)
    assert not ({p.case_id for p in a1} & {p.case_id for p in b1})


def test_analyse_handles_empty_input():
    report = analyse([])
    assert report.n == 0 and report.ece == 0.0 and report.auroc is None
