"""
run_eval.py
-----------
Run the pipeline over a labelled dataset and print decision-level metrics:
confusion matrix, per-class P/R/F1, macro-F1, Cohen's kappa, the four asymmetric
error rates, and per-axis error attribution.

    python scripts/run_eval.py                    # generated corpus (data/fhir_eval)
    python scripts/run_eval.py --demo             # the 7 hand-authored cases
    python scripts/run_eval.py --data DIR         # any dataset with a cases_index.json
    python scripts/run_eval.py --ci               # add bootstrap confidence intervals
    python scripts/run_eval.py --json out.json    # also dump machine-readable metrics

Runs rules-only (LLM forced to 'none') so results are deterministic and free.
Retrieval is exercised for real: each case is routed and grounded through the
compiled graph, exactly as the API would.
"""

import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401  — puts src/ on sys.path when not pip-installed

from pa_system.core.config import settings
from pa_system.core.llm import get_llm_provider
from pa_system.eval import dataset, metrics
from pa_system.graph import build_graph, run_case_graph
from pa_system.graph.workflow import PipelineFailure


def _load_rows(data_dir: str | None, demo: bool) -> tuple[list[dict], str]:
    if demo:
        path = Path(settings.fhir_dir) / "cases_index.json"
        return json.loads(path.read_text(encoding="utf-8")), str(Path(settings.fhir_dir))
    target = data_dir or str(dataset.DEFAULT_DIR)
    return dataset.load_index(target), target


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=None, help="dataset directory")
    ap.add_argument("--demo", action="store_true",
                    help="score the 7 hand-authored cases in data/fhir instead")
    ap.add_argument("--ci", action="store_true", help="bootstrap 95%% CIs (slower)")
    ap.add_argument("--json", default=None, help="write metrics as JSON to this path")
    ap.add_argument("--limit", type=int, default=None, help="score only the first N cases")
    ap.add_argument("--policies", default=None,
                    help="policy corpus directory (default data/policies). Use "
                         "data/policies_real to score the authentic-CMS arm — the "
                         "swap the README promises should need no code change.")
    ap.add_argument("--collection", default=None,
                    help="Chroma collection name. Give the real corpus its OWN "
                         "collection so the two indexes never mix.")
    args = ap.parse_args(argv)

    if args.policies:
        settings.policies_dir = args.policies
    if args.collection:
        settings.collection_name = args.collection

    rows, target = _load_rows(args.data, args.demo)
    if args.limit:
        rows = rows[: args.limit]

    llm = get_llm_provider("none")
    graph = build_graph(llm=llm)

    predicted: dict[str, str] = {}
    confidence: dict[str, float] = {}
    failures: list[str] = []

    print(f"\nScoring {len(rows)} cases from {target} (LLM off) ...")
    # `using_dataset` scopes settings.fhir_dir so request_from_case/evidence_for_case
    # resolve against the dataset under test, then restores it.
    with dataset.using_dataset(target):
        for i, row in enumerate(rows, start=1):
            cid = row["case_id"]
            try:
                result = run_case_graph(cid, llm=llm, graph=graph)
                predicted[cid] = result.decision.outcome.value
                confidence[cid] = result.decision.evidence_completeness
            except (PipelineFailure, Exception) as exc:  # noqa: BLE001
                # Recorded as an invalid prediction, never silently as a wrong
                # answer: a crash and a misclassification are different failures.
                failures.append(f"{cid}: {type(exc).__name__}: {exc}")
                predicted[cid] = "ERROR"
            if i % 50 == 0:
                print(f"  ... {i}/{len(rows)}")

    preds = metrics.predictions_from_rows(rows, predicted, confidence)
    m = metrics.compute(preds)
    print(metrics.render_report(m, preds, title=f"Decision metrics — {Path(target).name}"))

    if args.ci:
        lo_f1, hi_f1 = metrics.bootstrap_ci(preds, metrics.macro_f1_of)
        lo_ac, hi_ac = metrics.bootstrap_ci(preds, metrics.accuracy_of)
        print(f"  bootstrap 95% CI (2000 resamples, seed={metrics.BOOTSTRAP_SEED}):")
        print(f"    macro-F1  {m.macro_f1:.3f}  [{lo_f1:.3f}, {hi_f1:.3f}]")
        print(f"    accuracy  {m.accuracy:.3f}  [{lo_ac:.3f}, {hi_ac:.3f}]\n")

    if failures:
        print(f"  {len(failures)} pipeline failure(s):")
        for f in failures[:10]:
            print(f"    {f}")
        print()

    wrong = metrics.misclassified(preds)
    if wrong:
        print(f"  {len(wrong)} misclassified case(s), first 20:")
        for p in wrong[:20]:
            varied = "; ".join(f"{a}={(p.axes or {}).get(a)!r}" for a in p.varied_axes)
            print(f"    {p.case_id:<14} expected {p.expected:<8} got {p.predicted:<8} "
                  f"{varied or '(baseline)'}")
        print()

    if args.json:
        Path(args.json).write_text(m.model_dump_json(indent=2), encoding="utf-8")
        print(f"  [wrote] {args.json}\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
