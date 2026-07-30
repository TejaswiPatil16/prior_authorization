"""
run_baselines.py
----------------
Compare the agentic pipeline against two LLM baselines on the labelled dataset.

    B1 llm_only     all policy documents + record -> one call (no retrieval)
    B2 rag_single   retrieved top-k + record      -> one call (no agents)
    B3 agentic      the 5-agent rules-first pipeline

    python scripts/run_baselines.py --sample 60          # stratified subsample
    python scripts/run_baselines.py --systems B3         # B3 only (free, no API)
    python scripts/run_baselines.py --sample 60 --determinism 20 --repeats 3
    python scripts/run_baselines.py --all --json out.json

QUOTA. B1 and B2 each cost one API call per case, so the full 255-case corpus is
~510 calls per pass and the Gemini free tier rate-limits below that. Defaults are
therefore a STRATIFIED SUBSAMPLE (--sample), responses are cached on disk
(data/llm_cache/), and the reported n is whatever was actually scored. Use --all
only if your quota allows it.

Stratification keeps the APPROVE/DENY/PEND proportions of the full corpus, so the
subsample's class balance — and therefore macro-F1 — stays comparable to the
full-corpus B3 numbers.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401  — puts src/ on sys.path when not pip-installed

from pa_system.core.config import settings
from pa_system.core.llm import get_llm_provider
from pa_system.eval import baselines, dataset, metrics
from pa_system.eval.llm_cache import CachingProvider

SYSTEMS = ("B1", "B2", "B3")


def stratified_sample(rows: list[dict], n: int, seed: int = 4242) -> list[dict]:
    """Preserve the corpus class balance. Deterministic given `seed`."""
    import random

    if n >= len(rows):
        return rows
    by_class: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_class[row["expected_outcome"]].append(row)

    rng = random.Random(seed)
    picked: list[dict] = []
    total = len(rows)
    for _label, group in sorted(by_class.items()):
        take = max(1, round(n * len(group) / total))
        ordered = sorted(group, key=lambda r: r["case_id"])
        rng.shuffle(ordered)
        picked.extend(ordered[:take])
    return sorted(picked, key=lambda r: r["case_id"])


def build_systems(names: list[str], llm_cached, llm_none):
    built = {}
    for name in names:
        if name == "B1":
            built[name] = baselines.LLMOnlyBaseline(llm_cached)
        elif name == "B2":
            built[name] = baselines.RagSingleCallBaseline(llm_cached)
        elif name == "B3":
            built[name] = baselines.AgenticPipeline(llm_none)
    return built


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=None)
    ap.add_argument("--sample", type=int, default=60,
                    help="stratified subsample size (default 60; use --all for everything)")
    ap.add_argument("--all", action="store_true", help="score every case (quota-hungry)")
    ap.add_argument("--systems", nargs="+", default=list(SYSTEMS), choices=SYSTEMS)
    ap.add_argument("--determinism", type=int, default=0,
                    help="measure determinism on this many cases (0 = skip)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--no-cache", action="store_true", help="bypass the response cache")
    ap.add_argument("--budget", type=int, default=None,
                    help="max LIVE API calls this run (set to your daily quota, e.g. 20). "
                         "Cache hits are free and do not count. Re-run tomorrow to resume.")
    ap.add_argument("--model", default=None,
                    help="override the provider's model for this run. Lets the same "
                         "study be repeated on a second model without editing .env; "
                         "the response cache is keyed by model name, so the two sets "
                         "of results never mix.")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    # Applied BEFORE the provider is constructed so settings.active_model — which
    # keys the cache and is recorded in the results — reflects the override.
    if args.model:
        provider_name = (settings.llm_provider or "none").lower()
        if provider_name == "openai":
            settings.openai_model = args.model
        elif provider_name == "gemini":
            settings.gemini_model = args.model

    rows = dataset.load_index(args.data)
    target = args.data or str(dataset.DEFAULT_DIR)
    if not args.all:
        rows = stratified_sample(rows, args.sample)
        # Write the chosen sample to disk. stratified_sample is deterministic, so
        # this is provenance rather than state — but a multi-day run MUST score the
        # identical cases each day or the accumulated cache describes a moving
        # target, and the final table would mix different samples.
        manifest = Path(target) / "baseline_sample.json"
        manifest.write_text(json.dumps(
            {"n": len(rows), "seed": 4242, "strategy": "stratified",
             "case_ids": [r["case_id"] for r in rows]}, indent=2), encoding="utf-8")

    needs_api = any(s in ("B1", "B2") for s in args.systems)
    # Honour LLM_PROVIDER rather than forcing gemini: the baseline study runs on
    # whichever provider has quota, and that choice is recorded in the results.
    raw_llm = get_llm_provider() if needs_api else get_llm_provider("none")
    if needs_api and not raw_llm.enabled:
        print(f"\n  ERROR: B1/B2 need a working LLM. provider disabled: "
              f"{raw_llm.last_error}\n  Run scripts/check_env.py, or pass "
              f"--systems B3 to score the agentic pipeline only.\n")
        return 2
    llm_cached = CachingProvider(raw_llm, read=not args.no_cache,
                                 model=settings.active_model,
                                 max_live_calls=args.budget)
    llm_none = get_llm_provider("none")

    systems = build_systems(args.systems, llm_cached, llm_none)
    print(f"\nScoring {len(rows)} cases from {target}")
    print(f"  systems: {', '.join(systems)}")
    if needs_api:
        print(f"  provider: {raw_llm.name}")
        print(f"  model:   {settings.active_model}  (temperature 0.0, cached)")
    print()

    all_results: dict[str, list[baselines.BaselineResult]] = {}
    computed: dict[str, metrics.DecisionMetrics] = {}
    scored_rows: dict[str, list[dict]] = {}
    crit_index = baselines.valid_criteria_index()

    with dataset.using_dataset(target):
        for name, system in systems.items():
            print(f"  running {name} ({system.description}) ...")
            results = []
            for i, row in enumerate(rows, start=1):
                results.append(system.run(row["case_id"]))
                if i % 20 == 0:
                    print(f"    ... {i}/{len(rows)}")
                # A per-DAY quota does not recover mid-run. Stop immediately rather
                # than manufacture hundreds of ERROR rows that would look like a
                # model reliability problem instead of an account limit.
                if llm_cached.stop_requested() and name in ("B1", "B2"):
                    why = ("daily API quota exhausted" if llm_cached.quota_exhausted
                           else f"per-run budget of {args.budget} live calls spent")
                    print(f"    !! {why} after {i}/{len(rows)} cases; stopping {name}.")
                    print("       Cached results are kept — re-run tomorrow and it "
                          "resumes where it stopped.")
                    break
            all_results[name] = results

            # Score ONLY the cases this system actually attempted. If a quota stop
            # cut the run short, treating the remainder as MISSING would report a
            # reliability failure that is really an account limit — and would
            # silently compare systems at different sample sizes.
            attempted = {r.case_id for r in results}
            rows_scored = [r for r in rows if r["case_id"] in attempted]
            predicted = {r.case_id: r.outcome for r in results}
            preds = metrics.predictions_from_rows(rows_scored, predicted)
            computed[f"{name}_{system.name.split('_', 1)[1]}"] = metrics.compute(preds)
            scored_rows[name] = rows_scored

        # -- comparison table ------------------------------------------------
        scored = {k: v for k, v in computed.items() if v.n > 0}
        empty = [k for k, v in computed.items() if v.n == 0]
        if scored:
            print(metrics.compare(scored))
        if empty:
            print(f"\n  NOT YET SCORED (no data — quota/budget): {', '.join(empty)}")
            print("  Re-run to spend a fresh daily allowance; cached cases replay free.\n")

        # -- per-system detail ----------------------------------------------
        for name, system in systems.items():
            results = all_results[name]
            key = f"{name}_{system.name.split('_', 1)[1]}"
            m = computed[key]
            if m.n == 0:
                print(f"  {name}: 0/{len(rows)} cases scored — skipping report.\n")
                continue
            predicted = {r.case_id: r.outcome for r in results}
            preds = metrics.predictions_from_rows(scored_rows[name], predicted)
            print(metrics.render_report(m, preds, title=f"{name} — {system.description}"))

            audit = baselines.audit_citations(results, crit_index)
            print(f"  Citation audit ({name}):")
            print(f"    citations made        {audit.total_citations}")
            print(f"    valid                 {audit.valid}")
            print(f"    unknown policy id     {audit.unknown_policy}")
            print(f"    nonexistent criterion {audit.nonexistent_criterion}")
            print(f"    citation precision    {audit.citation_precision:.3f}")
            print(f"    decisions with a fabricated citation "
                  f"{audit.results_with_any_bad_citation}/{audit.scored_results} "
                  f"({audit.fabrication_rate:.1%})")
            print(f"    decisions with NO citation at all    "
                  f"{audit.results_with_no_citation}/{audit.scored_results}")
            for ex in audit.examples[:5]:
                print(f"      e.g. {ex}")

            unparseable = [r for r in results if r.outcome == "UNPARSEABLE"]
            errored = [r for r in results if r.outcome == "ERROR"]
            if unparseable or errored:
                print(f"    unparseable responses {len(unparseable)}   "
                      f"provider errors {len(errored)}")
                for r in (unparseable + errored)[:3]:
                    print(f"      {r.case_id}: {r.parse_error}")
            mean_latency = sum(r.latency_s for r in results) / len(results) if results else 0
            print(f"    mean latency          {mean_latency:.2f}s\n")

        # -- determinism -----------------------------------------------------
        if args.determinism and not getattr(llm_cached, "quota_exhausted", False):
            sample = [r["case_id"] for r in rows[: args.determinism]]
            print("=" * 74)
            print(f" Determinism — {len(sample)} cases x {args.repeats} repeats "
                  f"(temperature 0.0, distinct calls)")
            print("=" * 74 + "\n")
            for name, system in systems.items():
                rep = baselines.measure_determinism(system, sample, args.repeats)
                print(f"  {name:<4} unstable {rep.unstable_cases}/{rep.cases} "
                      f"({rep.instability_rate:.1%})")
                for ex in rep.examples[:5]:
                    print(f"        {ex}")
            print()

    if needs_api:
        print(f"  cache: {llm_cached.stats()}\n")

    if args.json:
        payload = {
            "n": len(rows), "dataset": target,
            "model": settings.active_model if needs_api else None,
            "provider": raw_llm.name if needs_api else None,
            "systems": {k: json.loads(v.model_dump_json()) for k, v in computed.items()},
        }
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        print(f"  [wrote] {args.json}\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
