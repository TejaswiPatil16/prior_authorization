"""
run_graph.py
------------
Run all synthetic cases THROUGH THE COMPILED LANGGRAPH (Phase 4) and print each
case's outcome vs the expected_outcome, plus whether the conditional PEND edge
fired. Deterministic and free (forces LLM_PROVIDER=none).

    python scripts/run_graph.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pa_system.core.config import settings          # noqa: E402
from pa_system.core.llm import get_llm_provider      # noqa: E402
from pa_system.graph import build_graph, run_case_graph  # noqa: E402


def main() -> int:
    cases = json.loads((Path(settings.fhir_dir) / "cases_index.json").read_text(encoding="utf-8"))
    llm = get_llm_provider("none")
    graph = build_graph(llm=llm)

    print("\n=== Prior Authorization — COMPILED LANGGRAPH on synthetic cases ===")
    print("    LLM provider: none (rules-only, deterministic)\n")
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
              f"{r.decision.confidence:<6.2f} {pend:10} {'>'.join(r.trace)}"
              f"  {'OK' if ok else 'MISMATCH'}")

    total = len(cases)
    print(f"\n  Summary: {passed}/{total} cases match expected outcome "
          f"({'ALL PASS' if passed == total else 'FAILURES PRESENT'}).\n")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
