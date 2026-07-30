"""
metrics.py  —  decision-level evaluation metrics
------------------------------------------------
rag/evaluation.py measures RETRIEVAL (routing accuracy, recall@k, MRR). This
module measures the END-TO-END DECISION: given (expected, predicted) outcome
pairs, how good is the system, and — more importantly — HOW does it fail.

Source-agnostic by design, exactly like the retrieval harness: it consumes a list
of records, not a dataset path, so it scores the generated corpus, the 7
hand-authored cases, an LLM baseline, or a real-CMS test set with no changes.

-----------------------------------------------------------------------------
WHY NOT JUST ACCURACY

Accuracy over three classes hides everything that matters here.

  * The classes are IMBALANCED (the generated corpus is 15% APPROVE), so a
    majority-class predictor scores respectably while being useless. We therefore
    report macro-F1 (equal weight per class) alongside accuracy, plus TWO trivial
    baselines to beat: always-majority and always-PEND.
  * ALWAYS-PEND deserves special attention. A system that pends every case is
    perfectly safe and completely worthless. Its accuracy equals the PEND share
    of the corpus. If the system cannot beat that, automation has added nothing —
    so it is reported as a named baseline rather than left implicit.
  * THE ERRORS ARE NOT SYMMETRIC. Confusing APPROVE with DENY is a different kind
    of failure from pending something decidable, and the two have opposite costs.
    A single accuracy figure averages away the distinction that a payer, a
    clinician, and an examiner all care about.

-----------------------------------------------------------------------------
THE FOUR ASYMMETRIC ERROR RATES (the ones with clinical meaning)

  false_approve_rate   truth DENY, predicted APPROVE, over all DENY cases.
                       Authorised something the policy excludes. Payer-risk and
                       potentially harmful care.

  false_deny_rate      truth APPROVE, predicted DENY, over all APPROVE cases.
                       Refused covered care. Direct patient harm and the error an
                       appeals process exists to catch.

  forced_decision_rate truth PEND, predicted APPROVE or DENY, over all PEND cases.
                       The system committed to a verdict on evidence that does not
                       support one. THIS IS THE FAILURE MODE THE WHOLE PROJECT
                       EXISTS TO AVOID (diss. 2.4), so it gets its own metric
                       rather than being buried in a confusion cell.

  over_pend_rate       truth APPROVE or DENY, predicted PEND, over all decidable
                       cases. The opposite failure: hedging on a case the evidence
                       settles. Cheap to tolerate a little of, but a system that
                       does it constantly has just rebuilt the manual queue it was
                       meant to reduce — which is why over-pending must be measured
                       and not treated as "safely conservative".

`hard_error_count` counts APPROVE<->DENY confusions specifically: both directions
wrong AND confident, with no human review triggered. It is the number to quote
when asked "how often is this thing dangerous".

-----------------------------------------------------------------------------
UNCERTAINTY

n is a few hundred, so a bare point estimate overstates precision. `bootstrap_ci`
gives a percentile confidence interval by resampling cases with replacement.
It uses a FIXED SEED so the interval is reproducible — the rest of this project is
deterministic and a randomised metric would be the one place results shifted
between runs for no reason.

CAVEAT (dissertation §4.6): every number here inherits the caveat of its corpus.
On synthetic data with retrieval held constant, these measure the decision layer
in isolation and are optimistic about the system as a whole.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from pydantic import BaseModel, Field

# Fixed label order: every confusion matrix, report, and table uses this so rows
# and columns are comparable across runs and across systems.
LABELS: tuple[str, ...] = ("APPROVE", "DENY", "PEND")

BOOTSTRAP_SEED = 12345
SYNTHETIC_CAVEAT = ("SYNTHETIC DATA, retrieval held constant — measures the decision "
                    "layer in isolation and is optimistic for the system as a whole "
                    "(dissertation §4.6).")


@dataclass(frozen=True)
class Prediction:
    """One scored case. `axes`/`varied_axes` are optional and only present for the
    generated corpus; they drive per-axis error attribution."""

    case_id: str
    expected: str
    predicted: str
    axes: dict | None = None
    varied_axes: tuple[str, ...] = ()
    confidence: float | None = None


class ClassMetrics(BaseModel):
    label: str
    support: int          # how many cases truly belong to this class
    predicted: int        # how many were predicted as this class
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float


class DecisionMetrics(BaseModel):
    n: int
    accuracy: float
    macro_f1: float
    macro_precision: float
    macro_recall: float
    per_class: dict[str, ClassMetrics]
    # confusion[expected][predicted] = count
    confusion: dict[str, dict[str, int]]
    cohen_kappa: float

    # Trivial baselines this system must beat to have earned its complexity.
    majority_baseline_accuracy: float
    always_pend_accuracy: float

    # Asymmetric, clinically-meaningful error rates.
    false_approve_rate: float
    false_deny_rate: float
    forced_decision_rate: float
    over_pend_rate: float
    hard_error_count: int

    invalid_predictions: int = 0        # pipeline errors / labels outside LABELS
    caveat: str = SYNTHETIC_CAVEAT
    notes: list[str] = Field(default_factory=list)


# =============================================================================
# Core computation
# =============================================================================


def _safe_div(num: float, den: float) -> float:
    """0.0 rather than NaN for an empty denominator.

    Justified because every denominator here is a class support: "no APPROVE cases
    in the corpus" should read as a 0.0 rate with the support printed next to it,
    not poison downstream averages with NaN. The support column is what tells a
    reader the rate is vacuous.
    """
    return num / den if den else 0.0


def confusion_matrix(preds: Sequence[Prediction]) -> dict[str, dict[str, int]]:
    matrix = {e: {p: 0 for p in LABELS} for e in LABELS}
    for p in preds:
        if p.expected in matrix and p.predicted in matrix[p.expected]:
            matrix[p.expected][p.predicted] += 1
    return matrix


def _class_metrics(label: str, matrix: dict[str, dict[str, int]]) -> ClassMetrics:
    tp = matrix[label][label]
    fn = sum(matrix[label][p] for p in LABELS if p != label)
    fp = sum(matrix[e][label] for e in LABELS if e != label)
    support = tp + fn
    predicted = tp + fp
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    return ClassMetrics(label=label, support=support, predicted=predicted, tp=tp,
                        fp=fp, fn=fn, precision=precision, recall=recall, f1=f1)


def cohen_kappa(matrix: dict[str, dict[str, int]]) -> float:
    """Chance-corrected agreement.

    kappa = (p_o - p_e) / (1 - p_e), with p_e from the product of the row and
    column marginals. Reported because raw agreement on an imbalanced 3-class
    problem flatters a system that has merely learned the class prior.
    """
    n = sum(matrix[e][p] for e in LABELS for p in LABELS)
    if not n:
        return 0.0
    p_o = _safe_div(sum(matrix[c][c] for c in LABELS), n)
    p_e = 0.0
    for c in LABELS:
        row = sum(matrix[c][p] for p in LABELS)        # truth marginal
        col = sum(matrix[e][c] for e in LABELS)        # prediction marginal
        p_e += (row / n) * (col / n)
    if p_e == 1.0:
        # Degenerate: one class only, so chance agreement is already perfect and
        # kappa is undefined. 0.0 is the honest report — no skill demonstrated.
        return 0.0
    return (p_o - p_e) / (1 - p_e)


def compute(preds: Sequence[Prediction]) -> DecisionMetrics:
    valid = [p for p in preds if p.expected in LABELS and p.predicted in LABELS]
    invalid = len(preds) - len(valid)

    matrix = confusion_matrix(valid)
    n = len(valid)
    per_class = {c: _class_metrics(c, matrix) for c in LABELS}

    correct = sum(matrix[c][c] for c in LABELS)
    accuracy = _safe_div(correct, n)
    macro_f1 = _safe_div(sum(m.f1 for m in per_class.values()), len(LABELS))
    macro_p = _safe_div(sum(m.precision for m in per_class.values()), len(LABELS))
    macro_r = _safe_div(sum(m.recall for m in per_class.values()), len(LABELS))

    truth = Counter(p.expected for p in valid)
    majority = _safe_div(max(truth.values()) if truth else 0, n)
    always_pend = _safe_div(truth.get("PEND", 0), n)

    n_deny = per_class["DENY"].support
    n_approve = per_class["APPROVE"].support
    n_pend = per_class["PEND"].support
    n_decidable = n_approve + n_deny

    false_approve = matrix["DENY"]["APPROVE"]
    false_deny = matrix["APPROVE"]["DENY"]
    forced = matrix["PEND"]["APPROVE"] + matrix["PEND"]["DENY"]
    over_pend = matrix["APPROVE"]["PEND"] + matrix["DENY"]["PEND"]

    notes: list[str] = []
    if invalid:
        notes.append(f"{invalid} case(s) produced no valid prediction (pipeline error) "
                     f"and are EXCLUDED from all rates — they are not counted as correct.")
    if n and always_pend >= accuracy:
        notes.append(f"System accuracy ({accuracy:.1%}) does not beat the trivial "
                     f"always-PEND baseline ({always_pend:.1%}): on this corpus the "
                     f"automation has not yet earned its complexity.")
    if n_approve and n_approve / n < 0.2:
        notes.append(f"APPROVE support is thin ({n_approve}/{n} = {n_approve/n:.0%}); "
                     f"prefer macro-F1 over accuracy and quote per-class support.")

    return DecisionMetrics(
        n=n, accuracy=accuracy, macro_f1=macro_f1,
        macro_precision=macro_p, macro_recall=macro_r,
        per_class=per_class, confusion=matrix, cohen_kappa=cohen_kappa(matrix),
        majority_baseline_accuracy=majority, always_pend_accuracy=always_pend,
        false_approve_rate=_safe_div(false_approve, n_deny),
        false_deny_rate=_safe_div(false_deny, n_approve),
        forced_decision_rate=_safe_div(forced, n_pend),
        over_pend_rate=_safe_div(over_pend, n_decidable),
        hard_error_count=false_approve + false_deny,
        invalid_predictions=invalid, notes=notes)


# =============================================================================
# Uncertainty
# =============================================================================


def bootstrap_ci(preds: Sequence[Prediction],
                 metric: Callable[[Sequence[Prediction]], float],
                 n_resamples: int = 2000, alpha: float = 0.05,
                 seed: int = BOOTSTRAP_SEED) -> tuple[float, float]:
    """Percentile bootstrap CI for any scalar metric over the same cases.

    Fixed seed: the interval must be reproducible run to run, since everything
    else in this project is deterministic.
    """
    if not preds:
        return (0.0, 0.0)
    rng = random.Random(seed)
    k = len(preds)
    values = []
    for _ in range(n_resamples):
        sample = [preds[rng.randrange(k)] for _ in range(k)]
        values.append(metric(sample))
    values.sort()
    lo = values[int((alpha / 2) * n_resamples)]
    hi = values[min(int((1 - alpha / 2) * n_resamples), n_resamples - 1)]
    return (lo, hi)


def macro_f1_of(preds: Sequence[Prediction]) -> float:
    return compute(preds).macro_f1


def accuracy_of(preds: Sequence[Prediction]) -> float:
    return compute(preds).accuracy


# =============================================================================
# Error attribution — what turns a score into error analysis
# =============================================================================


def errors_by_axis(preds: Sequence[Prediction]) -> list[dict]:
    """Group disagreements by the axis (and axis=value) that was varied.

    This is the point of generating cases from axes rather than hand-writing them:
    "21 of 21 failures were dx='absent'" localises a single root cause, whereas "21
    failures" localises nothing.
    """
    axis_total: Counter = Counter()
    axis_wrong: Counter = Counter()
    value_wrong: Counter = Counter()

    for p in preds:
        for axis in p.varied_axes:
            axis_total[axis] += 1
            if p.expected != p.predicted:
                axis_wrong[axis] += 1
                value = (p.axes or {}).get(axis)
                value_wrong[(axis, repr(value))] += 1

    rows = []
    for axis, wrong in axis_wrong.most_common():
        total = axis_total[axis]
        values = {v: c for (a, v), c in value_wrong.items() if a == axis}
        rows.append({
            "axis": axis, "errors": wrong, "cases_touching_axis": total,
            "error_rate": _safe_div(wrong, total),
            "by_value": dict(sorted(values.items(), key=lambda kv: -kv[1])),
        })
    return rows


def misclassified(preds: Sequence[Prediction]) -> list[Prediction]:
    return [p for p in preds if p.expected != p.predicted]


# =============================================================================
# Reporting
# =============================================================================


def render_report(m: DecisionMetrics, preds: Sequence[Prediction] | None = None,
                  title: str = "Decision metrics") -> str:
    """Plain-text report. Tables are laid out to paste into the dissertation."""
    w = 74
    out: list[str] = ["", "=" * w, f" {title}", "=" * w, ""]
    out.append(f"  n = {m.n}    accuracy = {m.accuracy:.3f}    macro-F1 = {m.macro_f1:.3f}")
    out.append(f"  macro-precision = {m.macro_precision:.3f}   "
               f"macro-recall = {m.macro_recall:.3f}")
    out.append(f"  Cohen's kappa = {m.cohen_kappa:.3f}")
    out.append("")
    out.append("  Baselines to beat:")
    out.append(f"    majority-class accuracy = {m.majority_baseline_accuracy:.3f}")
    out.append(f"    always-PEND  accuracy   = {m.always_pend_accuracy:.3f}   "
               "(safe but useless)")
    out.append("")

    out.append("  Confusion matrix (rows = expected, cols = predicted):")
    header = "            " + "".join(f"{p:>10}" for p in LABELS)
    out.append(header)
    for e in LABELS:
        row = f"    {e:<8}" + "".join(f"{m.confusion[e][p]:>10}" for p in LABELS)
        out.append(row)
    out.append("")

    out.append("  Per class:")
    out.append(f"    {'label':<9}{'support':>8}{'prec':>8}{'recall':>8}{'F1':>8}")
    for c in LABELS:
        k = m.per_class[c]
        out.append(f"    {c:<9}{k.support:>8}{k.precision:>8.3f}"
                   f"{k.recall:>8.3f}{k.f1:>8.3f}")
    out.append("")

    out.append("  Asymmetric error rates (clinical reading):")
    out.append(f"    false-approve   {m.false_approve_rate:>7.3f}   "
               "truth DENY -> APPROVE (authorised an excluded service)")
    out.append(f"    false-deny      {m.false_deny_rate:>7.3f}   "
               "truth APPROVE -> DENY (refused covered care)")
    out.append(f"    forced-decision {m.forced_decision_rate:>7.3f}   "
               "truth PEND -> decided (the failure mode this design targets)")
    out.append(f"    over-pend       {m.over_pend_rate:>7.3f}   "
               "truth decidable -> PEND (rebuilding the manual queue)")
    out.append(f"    hard errors     {m.hard_error_count:>7}   "
               "APPROVE<->DENY confusions (confident and wrong)")
    out.append("")

    if preds:
        rows = errors_by_axis(preds)
        if rows:
            out.append("  Errors by varied axis:")
            for r in rows:
                out.append(f"    {r['axis']:<18} {r['errors']:>4} / "
                           f"{r['cases_touching_axis']:<4} "
                           f"({r['error_rate']:.1%})   {r['by_value']}")
            out.append("")
        else:
            out.append("  Errors by varied axis: none — no disagreements.")
            out.append("")

    if m.invalid_predictions:
        out.append(f"  !! {m.invalid_predictions} invalid prediction(s) excluded.")
        out.append("")
    for note in m.notes:
        out.append(f"  NOTE: {note}")
    if m.notes:
        out.append("")
    out.append(f"  {m.caveat}")
    out.append("=" * w)
    out.append("")
    return "\n".join(out)


def predictions_from_rows(rows: Iterable[dict], predicted_by_case: dict[str, str],
                          confidence_by_case: dict[str, float] | None = None
                          ) -> list[Prediction]:
    """Join a dataset index (carrying `expected_outcome` and axis provenance) with
    a {case_id: predicted_outcome} map produced by any system under test."""
    conf = confidence_by_case or {}
    out = []
    for row in rows:
        cid = row["case_id"]
        out.append(Prediction(
            case_id=cid,
            expected=row["expected_outcome"],
            predicted=predicted_by_case.get(cid, "MISSING"),
            axes=row.get("axes"),
            varied_axes=tuple(row.get("varied_axes", ())),
            confidence=conf.get(cid),
        ))
    return out


def compare(systems: dict[str, DecisionMetrics]) -> str:
    """Side-by-side table across systems — the shape item 4's baseline comparison
    needs. Ordered by macro-F1, descending."""
    order = sorted(systems.items(), key=lambda kv: -kv[1].macro_f1)
    w = 92
    out = ["", "=" * w, " System comparison", "=" * w, ""]
    out.append(f"  {'system':<22}{'n':>5}{'acc':>8}{'macroF1':>9}{'kappa':>8}"
               f"{'falseApp':>10}{'falseDen':>10}{'forced':>8}{'hard':>6}")
    for name, m in order:
        out.append(f"  {name:<22}{m.n:>5}{m.accuracy:>8.3f}{m.macro_f1:>9.3f}"
                   f"{m.cohen_kappa:>8.3f}{m.false_approve_rate:>10.3f}"
                   f"{m.false_deny_rate:>10.3f}{m.forced_decision_rate:>8.3f}"
                   f"{m.hard_error_count:>6}")
    out.append("")
    out.append("=" * w)
    return "\n".join(out)
