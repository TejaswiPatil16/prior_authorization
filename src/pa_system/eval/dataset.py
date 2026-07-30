"""
dataset.py  —  write / load a generated evaluation dataset
----------------------------------------------------------
The generated cases go in their OWN directory (default data/fhir_eval/), never
mixed into data/fhir/. Two reasons:

  * The 7 hand-authored cases are still the demo corpus and are asserted by name
    and by distribution (tests/test_pipeline_e2e.py checks exactly 3 APPROVE /
    2 DENY / 2 PEND). Appending 200 generated cases to that index would break
    those tests and destroy the narrated demo.
  * Keeping them separate makes the two corpora independently reportable: the
    hand-authored 7 are a sanity/demo set, the generated set is the statistical
    one. Conflating them would let a good result on one hide a bad result on the
    other.

Because request_from_case() and evidence_for_case() read `settings.fhir_dir`,
switching corpora is a config change, not a code change — `using_dataset()` below
does it as a scoped context manager so a test or metrics run can never leak the
override into unrelated code.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from pa_system.core.config import settings
from pa_system.eval.case_spec import (
    POLICIES,
    CaseSpec,
    PolicySpec,
    all_specs,
    run_oracle,
)

DEFAULT_DIR = Path(settings.project_root) / "data" / "fhir_eval"
# Authentic-CMS arm. Separate directory AND separate policy corpus:
# these cases only route correctly against data/policies_real/.
REAL_DIR = Path(settings.project_root) / "data" / "fhir_eval_real"


@dataclass
class GeneratedCase:
    case_id: str
    policy_id: str
    bundle: dict
    index_row: dict


def build_case(policy: PolicySpec, spec: CaseSpec) -> GeneratedCase:
    """Build one case: bundle + index row carrying the label AND its provenance.

    The row records the axis values and which axes were varied, not just the
    expected outcome. That is what makes error analysis possible later — a
    disagreement can be attributed to `imaging=undated` rather than just counted.
    """
    oracle = run_oracle(policy, spec)
    resources = policy.build(spec.axes)
    bundle = {"resourceType": "Bundle", "type": "collection",
              "entry": [{"resource": r} for r in resources]}
    row = {
        "case_id": spec.case_id,
        "policy_id": policy.policy_id,
        "requested_service": {"cpt": policy.cpt, "display": policy.service},
        # `expected_outcome` keeps the same key as data/fhir/cases_index.json so
        # every existing consumer (the API's /cases, run_pipeline.py, the graph
        # runner) works against this corpus with no changes.
        "expected_outcome": oracle.outcome.value,
        "expected_verdicts": {str(k): v.value for k, v in sorted(oracle.verdicts.items())},
        "expected_coding": oracle.coding,
        "rationale": oracle.reason,
        "axes": {k: spec.axes[k] for k in sorted(spec.axes)},
        "varied_axes": list(spec.varied),
        "variation": spec.describe(),
        "file": f"{spec.case_id}.json",
    }
    return GeneratedCase(spec.case_id, policy.policy_id, bundle, row)


def generate(registry: dict[str, PolicySpec] | None = None) -> list[GeneratedCase]:
    """All cases for a registry, in deterministic order."""
    return [build_case(policy, spec) for policy, spec in all_specs(registry)]


def write(out_dir: Path | str | None = None,
          registry: dict[str, PolicySpec] | None = None) -> dict:
    """Generate and write the dataset. Returns a summary dict for the CLI."""
    out = Path(out_dir or DEFAULT_DIR)
    out.mkdir(parents=True, exist_ok=True)

    # Remove previously generated files so a shrinking axis set cannot leave
    # orphans behind that the index no longer references.
    for stale in out.glob("EV-*.json"):
        stale.unlink()

    cases = generate(registry)
    for c in cases:
        (out / c.index_row["file"]).write_text(
            json.dumps(c.bundle, indent=2), encoding="utf-8")

    index = [c.index_row for c in cases]
    (out / "cases_index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")

    counts: dict[str, int] = {}
    per_policy: dict[str, dict[str, int]] = {}
    for row in index:
        counts[row["expected_outcome"]] = counts.get(row["expected_outcome"], 0) + 1
        pp = per_policy.setdefault(row["policy_id"], {})
        pp[row["expected_outcome"]] = pp.get(row["expected_outcome"], 0) + 1

    return {"dir": str(out), "n": len(index), "distribution": counts,
            "per_policy": per_policy}


def load_index(data_dir: Path | str | None = None) -> list[dict]:
    path = Path(data_dir or DEFAULT_DIR) / "cases_index.json"
    if not path.exists():
        raise FileNotFoundError(
            f"No generated dataset at {path}. Run: python scripts/generate_eval_cases.py")
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def using_dataset(data_dir: Path | str | None = None):
    """Temporarily point `settings.fhir_dir` at a generated dataset.

    Scoped and restored in a `finally`, so an exception mid-evaluation cannot
    leave the process pointing at the eval corpus — which would silently change
    what every later call to request_from_case() loads.
    """
    target = str(Path(data_dir or DEFAULT_DIR))
    previous = settings.fhir_dir
    settings.fhir_dir = target
    try:
        yield target
    finally:
        settings.fhir_dir = previous


def coverage_report(registry: dict[str, PolicySpec] | None = None) -> list[str]:
    """Per-policy axis and case counts — the "what was actually covered" table for
    the dissertation's evaluation-design section."""
    lines = []
    reg = registry or POLICIES
    for pid, policy in reg.items():
        specs = [s for p, s in all_specs(reg) if p.policy_id == pid]
        axes = ", ".join(f"{k}({len(v)})" for k, v in policy.axes.items())
        lines.append(f"{pid} [{policy.tag}] cpt={policy.cpt}  cases={len(specs)}")
        lines.append(f"    axes: {axes}")
    return lines
