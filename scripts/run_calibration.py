"""
run_calibration.py
------------------
Calibration study for `Decision.evidence_completeness`.

Two arms, both required for an honest answer:

  hybrid    the production configuration (CPT routing + semantic grounding).
            100% accurate on this corpus, so calibration against correctness is
            DEGENERATE — reported to establish that the score is not a probability,
            not to claim a calibration result.

  semantic  the retrieval ablation (no CPT routing). Genuinely makes mistakes, so
            correctness varies and calibration is measurable. This is the arm the
            isotonic fit and the held-out ECE come from.

    python scripts/run_calibration.py                 # both arms
    python scripts/run_calibration.py --arm semantic  # just the ablation
    python scripts/run_calibration.py --bins 5        # coarser bins (small n)
    python scripts/run_calibration.py --json out.json

Rules-only (LLM off), so the whole study is deterministic and free.
"""

import argparse
import json
import sys

import _bootstrap  # noqa: F401  — puts src/ on sys.path when not pip-installed
from _corpus import add_corpus_args, apply_corpus_args
from _llm import add_llm_args, apply_llm_args

from pa_system.core.config import settings
from pa_system.core.llm import get_llm_provider
from pa_system.eval import calibration, dataset
from pa_system.graph import build_graph, run_case_graph

ARMS = {
    "hybrid": "CPT routing + semantic grounding (production configuration)",
    "semantic": "pure semantic retrieval, no CPT routing (ablation)",
}


def collect(mode: str, rows: list[dict], target: str,
            provider: str | None = None) -> list[calibration.CalibrationPoint]:
    """Run the pipeline in `mode` and pair each completeness score with correctness."""
    previous = settings.retrieval_mode
    settings.retrieval_mode = mode
    llm = get_llm_provider(provider or "none")
    points: list[calibration.CalibrationPoint] = []
    try:
        graph = build_graph(llm=llm)
        with dataset.using_dataset(target):
            for row in rows:
                try:
                    result = run_case_graph(row["case_id"], llm=llm, graph=graph)
                    outcome = result.decision.outcome.value
                    score = result.decision.evidence_completeness
                except Exception:  # noqa: BLE001
                    # A crash is not a low-completeness wrong answer. Score 0.0 with
                    # correct=False is the truthful encoding.
                    outcome, score = "ERROR", 0.0
                # CalibrationPoint.confidence is the generic "score under test";
                # what changed is only where the value comes from.
                points.append(calibration.CalibrationPoint(
                    case_id=row["case_id"], confidence=score,
                    correct=outcome == row["expected_outcome"]))
    finally:
        settings.retrieval_mode = previous
    return points


def run_arm(mode: str, rows: list[dict], target: str, bins: int,
            provider: str | None = None) -> dict:
    print(f"\n  scoring {len(rows)} cases in '{mode}' mode ...")
    points = collect(mode, rows, target, provider=provider)
    report = calibration.analyse(points, n_bins=bins)
    print(calibration.render_reliability(
        report, title=f"Calibration — {mode}: {ARMS[mode]}"))

    payload = {"mode": mode, "raw": json.loads(report.model_dump_json())}

    # -- isotonic recalibration on a held-out split ------------------------
    train, test = calibration.stratified_split(points)
    calibrator = calibration.fit_isotonic(train)
    if calibrator is None:
        print("\n  Isotonic fit SKIPPED: the training split has a single outcome "
              "class.")
        print("  PAV on all-correct labels returns the constant 1.0, which scores "
              "ECE = 0 on any")
        print("  test set while having learned nothing. Reporting that as "
              "'calibrated' would be")
        print("  misleading, so no fit is produced for this arm.\n")
        return payload

    before = calibration.analyse(test, n_bins=bins)
    after = calibration.analyse(calibrator.apply(test), n_bins=bins)
    print(f"\n  Isotonic fit on {len(train)} train / evaluated on {len(test)} "
          f"held-out test cases")
    print(calibration.compare_before_after(before, after))
    print(calibration.render_reliability(
        after, title=f"Calibration — {mode}, AFTER isotonic (held-out test)"))

    payload["test_before"] = json.loads(before.model_dump_json())
    payload["test_after"] = json.loads(after.model_dump_json())
    return payload


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=None)
    ap.add_argument("--arm", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--json", default=None)
    add_corpus_args(ap)
    add_llm_args(ap)
    args = ap.parse_args(argv)
    apply_corpus_args(args)
    selected = apply_llm_args(args)

    rows = dataset.load_index(args.data)
    target = args.data or str(dataset.DEFAULT_DIR)

    print("\n" + "=" * 78)
    print(" Evidence-completeness calibration study")
    print("=" * 78)
    print(f"  dataset: {target}  (n={len(rows)})")
    print("  score:   Decision.evidence_completeness = mean per-criterion certainty")
    print("           [x0.9 when coding warnings are present]")

    results = [run_arm(mode, rows, target, args.bins, provider=selected)
               for mode in args.arm]

    print("\n" + "=" * 78)
    print(" Summary")
    print("=" * 78)
    print(f"\n  {'arm':<10}{'n':>5}{'acc':>8}{'meanConf':>10}{'ECE':>8}{'MCE':>8}"
          f"{'Brier':>8}{'AUROC':>8}")
    for res in results:
        r = res["raw"]
        au = f"{r['auroc']:.3f}" if r["auroc"] is not None else "n/a"
        print(f"  {res['mode']:<10}{r['n']:>5}{r['accuracy']:>8.3f}"
              f"{r['mean_confidence']:>10.3f}{r['ece']:>8.3f}{r['mce']:>8.3f}"
              f"{r['brier']:>8.3f}{au:>8}")
    print()

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"dataset": target, "n": len(rows), "arms": results}, fh, indent=2)
        print(f"  [wrote] {args.json}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
