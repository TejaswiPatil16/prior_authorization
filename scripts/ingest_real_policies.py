"""
ingest_real_policies.py
-----------------------
Ingest the authentic CMS documents in data/policies_real/ and REPORT WHAT BREAKS.

    python scripts/ingest_real_policies.py            # ingest + degradation report
    python scripts/ingest_real_policies.py --write    # also write .txt + policy_index.json
    python scripts/ingest_real_policies.py --show LCD-L37848   # dump one policy's chunks

The README commits to a staged corpus: build on clean synthetic policies, then swap
in real CMS documents. This script is the swap, and — more importantly — the
measurement of it. A "generalises to authentic coverage language" claim is only
worth something if the failures are reported too, so the comparison table below
puts synthetic and real side by side on the same metrics.

WHAT TO LOOK AT
  criteria found      real policies should yield criteria; zero means the chunker
                      did not recognise the document's enumeration style at all
  strategy used       marker vs recursive. A drop to recursive means no
                      criterion-like units were found and the text was split
                      structurally instead — retrievable, but not one-criterion-
                      per-chunk, which is the property the design depends on
  conditional logic   real policies nest "any 1 of the following" inside "all of
                      the following". The retriever has always FLAGGED this; the
                      criterion-group model added in core/criteria_logic.py is what
                      finally acts on it
  oversize            more criteria than settings.max_criteria_inline, i.e. the
                      point where dumping every criterion downstream stops scaling
"""

import argparse
import sys
from collections import Counter

import _bootstrap  # noqa: F401  — puts src/ on sys.path when not pip-installed

from pa_system.core.config import settings
from pa_system.rag.chunker import chunk_policy
from pa_system.rag.cms_loader import CmsPdfLoader
from pa_system.rag.loaders import SyntheticTxtLoader


def _chunk_stats(policies) -> dict:
    stats = {}
    for raw in policies:
        chunks = chunk_policy(raw)
        criteria = [c for c in chunks if c.section == "criterion"]
        stats[raw.policy_id] = {
            "chunks": len(chunks),
            "criteria": len(criteria),
            "strategies": Counter(c.chunk_strategy for c in chunks),
            "markers": Counter(c.marker_style for c in chunks if c.marker_style),
            "conditional": sum(1 for c in chunks if c.has_conditional_logic),
            "sections": Counter(c.section for c in chunks),
            "mean_chars": (sum(len(c.text) for c in chunks) // len(chunks)) if chunks else 0,
            "max_chars": max((len(c.text) for c in chunks), default=0),
            "oversize": len(criteria) > settings.max_criteria_inline,
            "chunk_objs": chunks,
        }
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true",
                    help="write extracted .txt files and policy_index.json")
    ap.add_argument("--show", default=None, help="dump every chunk of one policy")
    args = ap.parse_args(argv)

    print("\n" + "=" * 78)
    print(" Real CMS policy ingestion")
    print("=" * 78)

    loader = CmsPdfLoader()
    try:
        real = loader.load()
    except FileNotFoundError as exc:
        print(f"\n  {exc}\n")
        return 2

    # ---- extraction report -------------------------------------------------
    print("\n  EXTRACTION\n")
    for rep in loader.reports:
        print(f"  {rep.policy_id}  ({rep.source_pages} pages)")
        print(f"     raw -> clean          {rep.raw_chars:,} -> {rep.clean_chars:,} chars")
        print(f"     coverage section      "
              f"{'FOUND' if rep.coverage_section_found else 'NOT FOUND'}"
              f"  ({rep.coverage_chars:,} chars)"
              + (f"  via '{rep.coverage_heading_used}'" if rep.coverage_heading_used else ""))
        print(f"     documentation section {'found' if rep.documentation_found else 'not found'}")
        print(f"     codes                 {rep.cpt_codes_found} CPT/HCPCS, "
              f"{rep.icd10_codes_found} ICD-10"
              + (f"  (from {rep.codes_from})" if rep.codes_from else ""))
        print(f"     cleanup applied       {rep.nbsp_replaced} nbsp, "
              f"{rep.ligatures_normalised} ligatures, {rep.lines_rejoined} lines rejoined")
        for warning in rep.warnings:
            print(f"     !! {warning}")
        print()

    # ---- chunking: synthetic vs real --------------------------------------
    synthetic = SyntheticTxtLoader().load()
    syn_stats = _chunk_stats(synthetic)
    real_stats = _chunk_stats(real)

    print("  CHUNKING — synthetic (control) vs real\n")
    header = (f"  {'policy':<14}{'chunks':>7}{'criteria':>9}{'cond':>6}"
              f"{'mean':>7}{'max':>7}  {'strategy':<12}{'markers'}")
    print(header)
    print("  " + "-" * (len(header) - 2))

    def _row(label, stats):
        for pid, s in stats.items():
            strategy = "+".join(sorted(s["strategies"]))
            markers = ",".join(f"{k}:{v}" for k, v in s["markers"].most_common(3))
            flag = "  <-- OVERSIZE" if s["oversize"] else ""
            print(f"  {pid:<14}{s['chunks']:>7}{s['criteria']:>9}{s['conditional']:>6}"
                  f"{s['mean_chars']:>7}{s['max_chars']:>7}  {strategy:<12}{markers}{flag}")

    print("  -- SYNTHETIC --")
    _row("syn", syn_stats)
    print("\n  -- REAL CMS --")
    _row("real", real_stats)

    # ---- the degradation summary ------------------------------------------
    def _agg(stats):
        n = len(stats) or 1
        return {
            "criteria": sum(s["criteria"] for s in stats.values()),
            "per_policy": sum(s["criteria"] for s in stats.values()) / n,
            "mean_chars": sum(s["mean_chars"] for s in stats.values()) // n,
            "max_chars": max((s["max_chars"] for s in stats.values()), default=0),
            "conditional": sum(s["conditional"] for s in stats.values()),
            "recursive": sum(1 for s in stats.values() if "recursive" in s["strategies"]),
            "zero": sum(1 for s in stats.values() if s["criteria"] == 0),
        }

    syn, rl = _agg(syn_stats), _agg(real_stats)
    print("\n\n  DEGRADATION SUMMARY\n")
    print(f"  {'metric':<38}{'synthetic':>12}{'real':>12}")
    print("  " + "-" * 60)
    print(f"  {'policies':<38}{len(syn_stats):>12}{len(real_stats):>12}")
    print(f"  {'criteria extracted (total)':<38}{syn['criteria']:>12}{rl['criteria']:>12}")
    print(f"  {'criteria per policy (mean)':<38}{syn['per_policy']:>12.1f}{rl['per_policy']:>12.1f}")
    print(f"  {'mean chunk length (chars)':<38}{syn['mean_chars']:>12}{rl['mean_chars']:>12}")
    print(f"  {'longest chunk (chars)':<38}{syn['max_chars']:>12}{rl['max_chars']:>12}")
    print(f"  {'chunks with conditional logic':<38}{syn['conditional']:>12}{rl['conditional']:>12}")
    print(f"  {'policies needing recursive fallback':<38}{syn['recursive']:>12}{rl['recursive']:>12}")
    print(f"  {'policies yielding ZERO criteria':<38}{syn['zero']:>12}{rl['zero']:>12}")

    print("\n  READING THIS TABLE")
    if rl["zero"]:
        print(f"    {rl['zero']} real policy/policies yielded NO criteria. The marker")
        print("    chunker did not recognise their enumeration style; those documents")
        print("    cannot currently be evaluated criterion-by-criterion.")
    if rl["conditional"] > syn["conditional"]:
        print("    Real policies carry more conditional logic than synthetic ones. This")
        print("    is the disjunctive structure that motivated core/criteria_logic.py:")
        print("    a flat conjunctive reading would invert the coverage decision.")
    if rl["max_chars"] > syn["max_chars"] * 1.5:
        print("    Real chunks are markedly longer. Long chunks embed less precisely,")
        print("    so retrieval quality is expected to drop — measure it with")
        print("    scripts/run_retrieval.py before claiming otherwise.")
    print()

    # ---- optional dump -----------------------------------------------------
    if args.show:
        target = real_stats.get(args.show)
        if not target:
            print(f"  Unknown policy '{args.show}'. Known: {', '.join(real_stats)}\n")
            return 1
        print("=" * 78)
        print(f" Chunks of {args.show}")
        print("=" * 78 + "\n")
        for chunk in target["chunk_objs"]:
            label = chunk.label()
            flag = " [conditional]" if chunk.has_conditional_logic else ""
            print(f"  --- {label} ({chunk.section}, {chunk.marker_style}){flag}")
            print(f"      {chunk.text[:600]}")
            print()

    if args.write:
        paths = loader.write_clean_text(real)
        index = loader.write_policy_index(real)
        print("  WROTE")
        for p in paths:
            print(f"     {p}")
        print(f"     {index}")
        print("\n  Point settings.policies_dir at data/policies_real/ (and use a distinct")
        print("  collection_name) to run the whole pipeline on real policies — no agent")
        print("  code changes.\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
