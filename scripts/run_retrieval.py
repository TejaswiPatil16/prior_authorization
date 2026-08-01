"""
run_retrieval.py
----------------
The EYEBALL CLI. Runs the Policy Retrieval Agent over the synthetic cases so you
can SEE which policy chunks come back, then prints a metrics summary comparing
the two retrieval modes (hybrid vs pure-semantic — the ablation).

Run from the project root (after build_index.py):
    python scripts/run_retrieval.py                # both modes + per-case detail
    python scripts/run_retrieval.py --mode semantic
    python scripts/run_retrieval.py --quiet        # metrics only
"""

import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401  — puts src/ on sys.path when not pip-installed
from _corpus import add_corpus_args, apply_corpus_args

from pa_system.agents.policy_retrieval import request_from_case, retrieve
from pa_system.core.config import settings
from pa_system.rag import evaluation
from pa_system.rag.loaders import SyntheticTxtLoader


def _case_ids() -> list[str]:
    cases = json.loads((Path(settings.fhir_dir) / "cases_index.json").read_text(encoding="utf-8"))
    return [c["case_id"] for c in cases], {c["case_id"]: c["expected_outcome"] for c in cases}


def show_case(case_id: str, expected: str, mode: str):
    req = request_from_case(case_id)
    res = retrieve(req, mode=mode)
    print(f"\n── {case_id}  (expected decision: {expected}) ──")
    print(f"   query     : {req.clinical_text}")
    cand = ", ".join(f"{c.policy_id}[{c.tier},{c.score:.2f}]" for c in res.candidate_policies)
    print(f"   routing   : {res.routing_method}  ->  {cand or '(none)'}")
    print(f"   top-{settings.top_k} semantic matches (grounding):")
    for rc in res.top_matches:
        print(f"     {rc.score:5.2f}  {rc.chunk.policy_id} · {rc.chunk.label():12s} "
              f"{rc.chunk.text[:70]}...")
    crit = [c.label() for c in res.applicable_criteria]
    print(f"   applicable criteria (completeness): {crit or '(none)'}")
    for note in res.notes:
        print(f"   ⚠ note: {note}")


def show_metrics(mode: str, labels_path: str | None = None):
    m = evaluation.evaluate(mode, labels_path=labels_path)
    # n is printed FIRST and on every line. These metrics are computed over the
    # labelled retrieval set, which is much smaller than the decision corpus (7
    # labelled cases against 255 generated ones). Reporting "recall@4 = 71%"
    # without its n invites the reader to assume the larger number; 5/7 and
    # 181/255 are not the same claim.
    print(f"\n  mode={mode:9s} | n={m['n']:<4d} routing={m['routing_accuracy']:.0%}  "
          f"recall@{settings.top_k}={m['recall_at_k']:.0%}  "
          f"MRR={m['mrr']:.2f}  completeness={m['completeness_cover']:.0%}")
    if m["n"] < 30:
        print(f"    !! n={m['n']} — too small for a percentage to be meaningful. "
              f"recall@{settings.top_k} is "
              f"{round(m['recall_at_k'] * m['n'])}/{m['n']} cases. Quote the "
              f"fraction, not the percentage.")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["hybrid", "semantic", "both"], default="both")
    ap.add_argument("--quiet", action="store_true", help="metrics only, skip per-case detail")
    ap.add_argument("--labels", default=None,
                    help="retrieval ground-truth file (default "
                         "<fhir_dir>/retrieval_labels.json). Every metric below is "
                         "computed over THIS file, so n is the number of labelled "
                         "cases — not the size of the decision corpus.")
    add_corpus_args(ap)
    args = ap.parse_args()
    apply_corpus_args(args)

    modes = ["hybrid", "semantic"] if args.mode == "both" else [args.mode]

    # sanity: index must exist
    from pa_system.rag import vector_store
    if vector_store.get_collection().count() == 0:
        print("\n  Index is empty. Run:  python scripts/build_index.py\n")
        return 1

    print("\n=== Policy Retrieval — synthetic cases ===")
    print(f"  corpus: {len(SyntheticTxtLoader().load())} policies")

    ids, expected = _case_ids()
    if not args.quiet:
        detail_mode = "hybrid" if "hybrid" in modes else modes[0]
        print(f"\n  Per-case detail (mode={detail_mode}):")
        for cid in ids:
            show_case(cid, expected[cid], detail_mode)

    print("\n=== Retrieval metrics ===")
    print(f"  ⚠ {evaluation.SYNTHETIC_CAVEAT}")
    for mode in modes:
        show_metrics(mode, args.labels)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
