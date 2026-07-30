"""
generate_eval_cases.py
----------------------
Generate the labelled evaluation dataset into data/fhir_eval/.

Replaces the 7 hand-authored cases (which stay put in data/fhir/ as the demo
corpus) with a combinatorially-derived set whose ground truth comes from an
INDEPENDENT oracle — see src/pa_system/eval/case_spec.py for why the oracle
deliberately duplicates the policy thresholds instead of reusing the system's
rules.

    python scripts/generate_eval_cases.py            # write the dataset
    python scripts/generate_eval_cases.py --coverage # just show the axis table
    python scripts/generate_eval_cases.py --out DIR  # write somewhere else

Deterministic: no RNG, so re-running produces byte-identical output.
"""

import argparse
import sys

import _bootstrap  # noqa: F401  — puts src/ on sys.path when not pip-installed

from pa_system.eval import dataset


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None, help="output directory (default data/fhir_eval)")
    ap.add_argument("--coverage", action="store_true",
                    help="print the axis/case coverage table and exit")
    args = ap.parse_args(argv)

    if args.coverage:
        print("\n=== Evaluation coverage ===\n")
        for line in dataset.coverage_report():
            print("  " + line)
        print()
        return 0

    print("\n=== Generating evaluation dataset ===\n")
    summary = dataset.write(args.out)

    print(f"  wrote {summary['n']} cases to {summary['dir']}")
    print(f"  outcome distribution: {summary['distribution']}")
    print()
    for pid, counts in sorted(summary["per_policy"].items()):
        total = sum(counts.values())
        detail = "  ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        print(f"  {pid:12} n={total:4}   {detail}")

    # A degenerate split would make accuracy meaningless (predicting the majority
    # class would score well), so surface it loudly rather than let it pass.
    dist = summary["distribution"]
    if dist:
        share = max(dist.values()) / summary["n"]
        print(f"\n  majority class = {share:.0%} of the set", end="")
        print("  <-- WARNING: heavily skewed" if share > 0.6 else "  (reasonably balanced)")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
