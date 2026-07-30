"""
calibration.py  —  is `Decision.confidence` a probability?
----------------------------------------------------------
`Decision.calibrated = False` has been an honest disclaimer since the score was
introduced. This module turns the disclaimer into a measurement, and then into a
correction where a correction is possible.

    confidence = mean(certainty over required criteria)  [x0.9 if coding warnings]

That is a proxy for "how much of this decision rests on determinate evidence". The
question is whether it also behaves like P(the decision is correct).

-----------------------------------------------------------------------------
WHAT IS COMPUTED

  reliability bins  Cases grouped by confidence; per bin, mean confidence vs
                    observed accuracy. A calibrated score has them equal.
  ECE               Expected Calibration Error: bin-size-weighted mean gap.
  MCE               Maximum Calibration Error: the worst single bin. Reported
                    alongside ECE because a small average can hide one badly
                    wrong region, and a reviewer meets individual cases, not
                    averages.
  Brier             Mean squared error of confidence against correctness.
                    Decomposes accuracy and calibration into one number.
  AUROC             DISCRIMINATION, which is a different property from
                    calibration and the distinction matters here: a score can be
                    badly calibrated (systematically too low) while still ranking
                    correct decisions above incorrect ones. A miscalibrated but
                    discriminative score is still useful for triage — route the
                    bottom decile to human review — whereas a calibrated but
                    non-discriminative one is not. Reporting only ECE would hide
                    that.
  isotonic fit      A monotone recalibration map learned on a TRAIN split and
                    evaluated on a held-out TEST split.

-----------------------------------------------------------------------------
WHY THE TRAIN/TEST SPLIT IS NOT OPTIONAL

Fitting a calibration map and reporting its ECE on the same data measures how
well isotonic regression can memorise 255 points, which is "very well" and means
nothing. Every post-calibration number here comes from data the map never saw.
Isotonic regression is especially prone to this: it is non-parametric and can
drive training-set ECE to nearly zero regardless of whether the score carries
signal.

-----------------------------------------------------------------------------
THE DEGENERATE CASE, STATED PLAINLY

On its production configuration the pipeline is 100% accurate on this corpus.
Calibration against correctness is then ILL-POSED:

  * every target is 1, so accuracy is 1.0 in every populated bin;
  * ECE reduces to |1 - mean(confidence)|, which measures only how far below 1.0
    the scores sit — i.e. underconfidence, not miscalibration in the usual sense;
  * isotonic regression fitted on all-positive labels maps every input to 1.0.
    That produces ECE = 0 and would let one write "after calibration, ECE fell to
    0.000". It would be meaningless, and reporting it would be misleading.

`CalibrationReport.degenerate` flags this, and `fit_isotonic` REFUSES to fit when
the target has one class. A calibration study needs cases the system gets wrong,
so the meaningful arm is the retrieval ablation (semantic-only routing), which
produces genuine errors. Both arms are reported: the degenerate one to establish
the score is not a probability, the ablation to measure whether it tracks
correctness once correctness varies.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

DEFAULT_BINS = 10
SPLIT_SEED = 20260730


@dataclass(frozen=True)
class CalibrationPoint:
    """One scored decision: the confidence emitted, and whether it was right."""

    case_id: str
    confidence: float
    correct: bool


class Bin(BaseModel):
    lo: float
    hi: float
    count: int
    mean_confidence: float
    accuracy: float

    @property
    def gap(self) -> float:
        return abs(self.accuracy - self.mean_confidence)


class CalibrationReport(BaseModel):
    n: int
    accuracy: float
    mean_confidence: float
    ece: float
    mce: float
    brier: float
    auroc: float | None            # None when one class is absent
    bins: list[Bin] = Field(default_factory=list)
    degenerate: bool = False       # target has a single class -> calibration ill-posed
    confidence_std: float = 0.0
    vacuous: bool = False          # near-constant scores: calibrated but uninformative
    notes: list[str] = Field(default_factory=list)

    @property
    def discriminates(self) -> bool:
        """Whether the score separates correct from incorrect better than chance.

        The decisive property, and independent of calibration. A score with
        AUROC ~ 0.5 cannot be repaired by recalibration: isotonic regression will
        map it to the base rate, which is perfectly calibrated and useless. ECE
        must never be reported without this alongside it."""
        return self.auroc is not None and self.auroc > 0.55


# =============================================================================
# Core metrics
# =============================================================================


def reliability_bins(points: list[CalibrationPoint],
                     n_bins: int = DEFAULT_BINS) -> list[Bin]:
    """Equal-width bins over [0, 1]. Empty bins are omitted.

    Equal-width (rather than equal-count) is the standard ECE formulation and is
    the right choice for reporting, because the bin edges stay comparable across
    systems and across runs. Equal-count bins would shift with the score
    distribution and make two arms' diagrams incommensurable.
    """
    buckets: list[list[CalibrationPoint]] = [[] for _ in range(n_bins)]
    for p in points:
        idx = min(int(p.confidence * n_bins), n_bins - 1)
        buckets[idx].append(p)

    out: list[Bin] = []
    for i, bucket in enumerate(buckets):
        if not bucket:
            continue
        out.append(Bin(
            lo=i / n_bins, hi=(i + 1) / n_bins, count=len(bucket),
            mean_confidence=sum(p.confidence for p in bucket) / len(bucket),
            accuracy=sum(p.correct for p in bucket) / len(bucket)))
    return out


def expected_calibration_error(points: list[CalibrationPoint],
                               n_bins: int = DEFAULT_BINS) -> float:
    if not points:
        return 0.0
    total = len(points)
    return sum(b.count / total * b.gap for b in reliability_bins(points, n_bins))


def maximum_calibration_error(points: list[CalibrationPoint],
                              n_bins: int = DEFAULT_BINS) -> float:
    bins = reliability_bins(points, n_bins)
    return max((b.gap for b in bins), default=0.0)


def brier_score(points: list[CalibrationPoint]) -> float:
    if not points:
        return 0.0
    return sum((p.confidence - float(p.correct)) ** 2 for p in points) / len(points)


def auroc(points: list[CalibrationPoint]) -> float | None:
    """P(confidence of a correct decision > confidence of an incorrect one).

    Computed as the normalised Mann-Whitney U statistic with half credit for ties,
    which is exact and needs no thresholding. Returns None when one class is
    missing — with no errors there is nothing to discriminate, and returning 0.5
    or 1.0 would both be misreadings.
    """
    correct = [p.confidence for p in points if p.correct]
    wrong = [p.confidence for p in points if not p.correct]
    if not correct or not wrong:
        return None
    wins = 0.0
    for c in correct:
        for w in wrong:
            if c > w:
                wins += 1.0
            elif c == w:
                wins += 0.5
    return wins / (len(correct) * len(wrong))


def analyse(points: list[CalibrationPoint], n_bins: int = DEFAULT_BINS,
            label: str = "") -> CalibrationReport:
    n = len(points)
    if n == 0:
        return CalibrationReport(n=0, accuracy=0.0, mean_confidence=0.0, ece=0.0,
                                 mce=0.0, brier=0.0, auroc=None,
                                 notes=["no points to analyse"])

    accuracy = sum(p.correct for p in points) / n
    mean_conf = sum(p.confidence for p in points) / n
    classes = {p.correct for p in points}
    degenerate = len(classes) == 1

    variance = sum((p.confidence - mean_conf) ** 2 for p in points) / n
    conf_std = math.sqrt(variance)
    # A near-constant score is trivially well-calibrated (it predicts the base
    # rate) and carries no information. This is the state isotonic regression
    # collapses to when the input has no signal, and the reason ECE alone is a
    # misleading headline.
    vacuous = conf_std < 0.02

    notes: list[str] = []
    if vacuous:
        notes.append(
            f"VACUOUS: confidence is effectively constant (sd = {conf_std:.4f}). A "
            f"constant score equal to the base rate is PERFECTLY CALIBRATED and "
            f"completely uninformative — a low ECE here means nothing. Judge this "
            f"arm on AUROC, not ECE.")

    computed_auroc = auroc(points)
    if computed_auroc is not None and computed_auroc <= 0.55:
        notes.append(
            f"NO DISCRIMINATION: AUROC = {computed_auroc:.3f} is at or near chance "
            f"(0.500). The score does not separate correct decisions from incorrect "
            f"ones, so recalibration cannot make it a useful probability — it can "
            f"only rescale it toward the base rate. Reporting an ECE improvement "
            f"without this caveat would misrepresent the result.")
    if degenerate:
        only = "correct" if classes == {True} else "incorrect"
        notes.append(
            f"DEGENERATE: every decision is {only}, so calibration against "
            f"correctness is ill-posed. ECE here reduces to |{accuracy:.0f} - "
            f"mean confidence| = {abs(accuracy - mean_conf):.3f}, which measures "
            f"only how far the scores sit from certainty — not miscalibration in "
            f"the usual sense. No isotonic fit is reported for this arm.")
    if mean_conf < accuracy - 0.05:
        notes.append(f"UNDERCONFIDENT: mean confidence {mean_conf:.3f} is well below "
                     f"observed accuracy {accuracy:.3f}. The score understates how "
                     f"often the system is right.")
    elif mean_conf > accuracy + 0.05:
        notes.append(f"OVERCONFIDENT: mean confidence {mean_conf:.3f} exceeds observed "
                     f"accuracy {accuracy:.3f} — the dangerous direction, since it "
                     f"invites unwarranted trust in automated decisions.")

    return CalibrationReport(
        n=n, accuracy=accuracy, mean_confidence=mean_conf,
        ece=expected_calibration_error(points, n_bins),
        mce=maximum_calibration_error(points, n_bins),
        brier=brier_score(points), auroc=computed_auroc,
        bins=reliability_bins(points, n_bins), degenerate=degenerate,
        confidence_std=conf_std, vacuous=vacuous, notes=notes)


# =============================================================================
# Isotonic regression (pool-adjacent-violators)
# =============================================================================


@dataclass
class IsotonicCalibrator:
    """Piecewise-constant monotone map learned by PAV.

    `xs`/`ys` are the fitted block boundaries and their values. Prediction is a
    step lookup, with linear interpolation between block centres so the map is
    continuous — a bare step function produces visible discontinuities in a
    reliability diagram that are artefacts of binning, not of the data.
    """

    xs: list[float] = field(default_factory=list)
    ys: list[float] = field(default_factory=list)

    def predict(self, x: float) -> float:
        if not self.xs:
            return x
        if x <= self.xs[0]:
            return self.ys[0]
        if x >= self.xs[-1]:
            return self.ys[-1]
        for i in range(1, len(self.xs)):
            if x <= self.xs[i]:
                x0, x1 = self.xs[i - 1], self.xs[i]
                y0, y1 = self.ys[i - 1], self.ys[i]
                if x1 == x0:
                    return y1
                t = (x - x0) / (x1 - x0)
                return y0 + t * (y1 - y0)
        return self.ys[-1]  # pragma: no cover - unreachable given the bounds above

    def apply(self, points: list[CalibrationPoint]) -> list[CalibrationPoint]:
        return [CalibrationPoint(p.case_id, self.predict(p.confidence), p.correct)
                for p in points]


def fit_isotonic(points: list[CalibrationPoint]) -> IsotonicCalibrator | None:
    """Fit a monotone confidence -> P(correct) map by pool-adjacent-violators.

    Returns None when the target has a single class. That refusal is deliberate:
    PAV on all-positive labels emits the constant 1.0, which scores ECE = 0 on any
    test set and would license the claim "calibration reduced ECE to zero" from a
    fit that learned nothing. A None result is the honest answer.

    Implemented directly rather than via scikit-learn so the algorithm is visible
    in the dissertation; tests assert it agrees with sklearn's IsotonicRegression.
    """
    if not points or len({p.correct for p in points}) < 2:
        return None

    ordered = sorted(points, key=lambda p: p.confidence)

    # Stack-based PAV. Each block is [count, sum_of_y]; its fitted value is the
    # mean. Pushing a point and then merging backwards while the previous block's
    # mean exceeds the current one enforces monotonicity in one pass.
    blocks: list[list[float]] = []
    for p in ordered:
        blocks.append([1.0, float(p.correct)])
        while len(blocks) >= 2 and (blocks[-2][1] / blocks[-2][0]) > (blocks[-1][1] / blocks[-1][0]):
            c2, s2 = blocks.pop()
            c1, s1 = blocks.pop()
            blocks.append([c1 + c2, s1 + s2])

    # Expand blocks back to a fitted value PER ORIGINAL POINT. This is the step
    # that a previous version got wrong: it kept only each block's right-hand x as
    # an interpolation node, which shifts the whole step function left and made the
    # map disagree with the reference implementation (caught by
    # test_isotonic_fit_matches_sklearn). Interpolating over (x_j, yhat_j) for every
    # j is what sklearn's IsotonicRegression does.
    ys: list[float] = []
    for count, total in blocks:
        ys.extend([total / count] * int(count))

    return IsotonicCalibrator(xs=[p.confidence for p in ordered], ys=ys)


# =============================================================================
# Splitting
# =============================================================================


def stratified_split(points: list[CalibrationPoint], test_fraction: float = 0.5,
                     seed: int = SPLIT_SEED
                     ) -> tuple[list[CalibrationPoint], list[CalibrationPoint]]:
    """Split preserving the correct/incorrect ratio.

    Stratification matters more than usual here: errors are the minority class, so
    an unstratified split can leave the test half with almost none and make
    post-calibration ECE unmeasurable. Deterministic given `seed`.
    """
    rng = random.Random(seed)
    train: list[CalibrationPoint] = []
    test: list[CalibrationPoint] = []
    for flag in (True, False):
        group = sorted([p for p in points if p.correct is flag], key=lambda p: p.case_id)
        rng.shuffle(group)
        cut = int(round(len(group) * test_fraction))
        test.extend(group[:cut])
        train.extend(group[cut:])
    return train, test


# =============================================================================
# Reporting
# =============================================================================


def render_reliability(report: CalibrationReport, title: str = "Calibration",
                       width: int = 40) -> str:
    """Text reliability diagram. Each row shows a bin's mean confidence against
    observed accuracy, so over/under-confidence is visible per region rather than
    collapsed into a single ECE figure."""
    out = ["", "=" * 78, f" {title}", "=" * 78, ""]
    out.append(f"  n = {report.n}    accuracy = {report.accuracy:.3f}    "
               f"mean confidence = {report.mean_confidence:.3f}")
    auroc_txt = f"{report.auroc:.3f}" if report.auroc is not None else "n/a (one class)"
    out.append(f"  ECE = {report.ece:.3f}    MCE = {report.mce:.3f}    "
               f"Brier = {report.brier:.3f}    AUROC = {auroc_txt}")
    out.append("")
    out.append("  bin          n   mean_conf   accuracy      gap   conf|acc")
    for b in report.bins:
        cbar = int(round(b.mean_confidence * width))
        abar = int(round(b.accuracy * width))
        # Two overlaid markers: 'c' where confidence sits, 'a' where accuracy does.
        line = [" "] * (width + 1)
        line[cbar] = "c"
        line[abar] = "A" if abar != cbar else "="
        out.append(f"  {b.lo:.1f}-{b.hi:.1f} {b.count:6}      {b.mean_confidence:.3f}"
                   f"      {b.accuracy:.3f}   {b.gap:+.3f}   |{''.join(line)}|")
    out.append("")
    out.append("  (c = mean confidence, A = observed accuracy, = coincident;"
               " A right of c means underconfident)")
    out.append("")
    for note in report.notes:
        out.append(f"  NOTE: {note}")
    if report.notes:
        out.append("")
    out.append("=" * 78)
    return "\n".join(out)


def compare_before_after(before: CalibrationReport, after: CalibrationReport) -> str:
    def arrow(a: float, b: float, lower_is_better: bool = True) -> str:
        if math.isclose(a, b, abs_tol=1e-9):
            return "unchanged"
        improved = (b < a) if lower_is_better else (b > a)
        return "improved" if improved else "WORSE"

    rows = [
        ("ECE", before.ece, after.ece, True),
        ("MCE", before.mce, after.mce, True),
        ("Brier", before.brier, after.brier, True),
    ]
    out = ["", "  Held-out test split, before vs after isotonic recalibration:", "",
           f"    {'metric':<8}{'before':>10}{'after':>10}   verdict"]
    for name, a, b, lower in rows:
        out.append(f"    {name:<8}{a:>10.3f}{b:>10.3f}   {arrow(a, b, lower)}")
    if before.auroc is not None and after.auroc is not None:
        out.append(f"    {'AUROC':<8}{before.auroc:>10.3f}{after.auroc:>10.3f}   "
                   "unchanged by construction (isotonic is monotone)")
    out.append("")
    out.append("    Isotonic regression is MONOTONE, so it cannot change the ranking "
               "of cases —")
    out.append("    discrimination (AUROC) is invariant and only calibration moves. "
               "Any apparent")
    out.append("    AUROC change is tie-handling at the block boundaries, not a real "
               "gain.")

    # The interpretation that decides whether the ECE gain means anything.
    if after.vacuous or not before.discriminates:
        out.append("")
        out.append("    !! THIS ECE IMPROVEMENT IS VACUOUS. The input score does not "
                   "discriminate")
        out.append("       (AUROC ~ 0.5), so isotonic regression has collapsed it "
                   "toward the base")
        out.append(f"       rate ({after.accuracy:.3f}). A constant predictor is "
                   "perfectly calibrated and")
        out.append("       carries no information. Do NOT report this as a "
                   "successfully calibrated")
        out.append("       confidence score.")
    return "\n".join(out)
