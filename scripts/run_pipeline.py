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

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pa_system.agents.pipeline import run_case          # noqa: E402
from pa_system.core.config import settings              # noqa: E402
from pa_system.core.llm import get_llm_provider         # noqa: E402


def main(show_explain: bool = False) -> int:
    cases = json.loads((Path(settings.fhir_dir) / "cases_index.json").read_text(encoding="utf-8"))
    llm = get_llm_provider("none")  # deterministic, free

    print("\n=== Prior Authorization — full pipeline on synthetic cases ===")
    print(f"    LLM provider: none (rules-only, deterministic)\n")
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
              f"{result.decision.confidence:<6.2f} {result.decision.precedence_rule:28} "
              f"{'OK' if ok else 'MISMATCH'}")
        if show_explain:
            print("\n" + "\n".join("      " + ln for ln in result.explanation.text.splitlines()) + "\n")

    total = len(cases)
    print("\n  Summary: "
          f"{passed}/{total} cases match expected outcome "
          f"({'ALL PASS' if passed == total else 'FAILURES PRESENT'}).\n")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main(show_explain="--explain" in sys.argv))
