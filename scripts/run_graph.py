"""
run_graph.py
------------
Run all synthetic cases THROUGH THE COMPILED LANGGRAPH (Phase 4) and print each
case's outcome vs the expected_outcome, plus whether the conditional PEND edge
fired. Deterministic and free (forces LLM_PROVIDER=none).

    python scripts/run_graph.py
"""

import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401  — puts src/ on sys.path when not pip-installed
from _llm import add_llm_args, apply_llm_args, describe

from pa_system.core.config import settings  # noqa: E402
from pa_system.core.llm import get_llm_provider  # noqa: E402
from pa_system.graph import build_graph, run_case_graph  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    add_llm_args(ap)
    args = ap.parse_args(argv)
    selected = apply_llm_args(args)

    cases = json.loads((Path(settings.fhir_dir) / "cases_index.json").read_text(encoding="utf-8"))
    llm = get_llm_provider(selected or "none")
    graph = build_graph(llm=llm)

    print("\n=== Prior Authorization — COMPILED LANGGRAPH on synthetic cases ===")
    print(f"    {describe(llm)}\n")
    header = f"  {'CASE':10} {'EXPECTED':9} {'ACTUAL':9} {'CONF':6} {'PEND-EDGE':10} PATH"
    print(header)
    print("  " + "-" * (len(header) - 2))

    passed = 0
    for c in cases:
        r = run_case_graph(c["case_id"], llm=llm, graph=graph)
        actual = r.decision.outcome.value
        ok = actual == c["expected_outcome"]
        passed += ok
        pend = "yes" if "pend_review" in r.trace else "no"
        print(f"  {c['case_id']:10} {c['expected_outcome']:9} {actual:9} "
              f"{r.decision.evidence_completeness:<6.2f} {pend:10} {'>'.join(r.trace)}"
              f"  {'OK' if ok else 'MISMATCH'}")

    total = len(cases)
    print(f"\n  Summary: {passed}/{total} cases match expected outcome "
          f"({'ALL PASS' if passed == total else 'FAILURES PRESENT'}).\n")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
