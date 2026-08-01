"""
run_pipeline.py
---------------
Run the full retrieval -> validation -> coding -> decision -> explanation chain
on ALL synthetic cases and print each case's outcome vs the expected_outcome from
cases_index.json, followed by a pass/fail summary.

Rules-only and deterministic: forces LLM_PROVIDER=none regardless of .env, so
this prints the same result on any machine, cost-free.

Run from the project root:
    python scripts/run_pipeline.py           # summary table
    python scripts/run_pipeline.py --explain # also print each explanation
"""

import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401  — puts src/ on sys.path when not pip-installed
from _llm import add_llm_args, apply_llm_args, describe

from pa_system.agents.pipeline import run_case  # noqa: E402
from pa_system.core.config import settings  # noqa: E402
from pa_system.core.llm import get_llm_provider  # noqa: E402


def main(show_explain: bool = False, argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--explain", action="store_true", help="print each explanation")
    add_llm_args(ap)
    args = ap.parse_args(argv)
    selected = apply_llm_args(args)
    show_explain = show_explain or args.explain

    cases = json.loads((Path(settings.fhir_dir) / "cases_index.json").read_text(encoding="utf-8"))
    llm = get_llm_provider(selected or "none")

    print("\n=== Prior Authorization — full pipeline on synthetic cases ===")
    print(f"    {describe(llm)}\n")
    header = f"  {'CASE':10} {'EXPECTED':9} {'ACTUAL':9} {'CONF':6} {'RULE':28} MATCH"
    print(header)
    print("  " + "-" * (len(header) - 2))

    passed = 0
    for case in cases:
        cid = case["case_id"]
        expected = case["expected_outcome"]
        result = run_case(cid, llm=llm)
        actual = result.decision.outcome.value
        ok = actual == expected
        passed += ok
        print(f"  {cid:10} {expected:9} {actual:9} "
              f"{result.decision.evidence_completeness:<6.2f} {result.decision.precedence_rule:28} "
              f"{'OK' if ok else 'MISMATCH'}")
        if show_explain:
            print("\n" + "\n".join("      " + ln for ln in result.explanation.text.splitlines()) + "\n")

    total = len(cases)
    print("\n  Summary: "
          f"{passed}/{total} cases match expected outcome "
          f"({'ALL PASS' if passed == total else 'FAILURES PRESENT'}).\n")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
