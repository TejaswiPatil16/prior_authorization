"""
Generator / oracle tests.

WHAT THESE DO NOT DO: they do not assert that the oracle agrees with the
pipeline. Agreement is the RESULT being measured, not a property to be enforced.
Asserting it here would mean that the moment the system and the oracle diverged,
the suite would fail rather than the metrics reporting a finding — and the
temptation would then be to "fix" the oracle until it matched, which is exactly
how an evaluation becomes circular.

So these tests check STRUCTURE (bundles extract, labels are well-formed, the
generation is deterministic) plus a handful of spot-checks whose correct answer
is obvious by inspection of the policy, which is how we get evidence the oracle
is sane without letting it be defined by the implementation.
"""

import ast
import json
from pathlib import Path

import pytest

from pa_system.core.contracts import Outcome, Verdict
from pa_system.eval import case_spec, dataset
from pa_system.eval.case_spec import POLICIES, derive_outcome, enumerate_specs, run_oracle
from pa_system.fhir.extractor import extract_evidence

ROOT = Path(__file__).resolve().parents[1]


# =============================================================================
# The independence guard — protects the validity of the whole experiment
# =============================================================================

def test_oracle_does_not_import_the_systems_decision_logic():
    """The oracle must derive labels from the policy independently.

    If case_spec.py ever imports criteria_rules, criteria_logic, decision or
    policy_logic, ground truth becomes a function of the code under test and the
    measured accuracy becomes meaningless (trivially ~100%). This is a structural
    assertion because a comment cannot stop a well-meaning refactor.

    CORPUS_AS_OF is the one allowed import from an agent module: it is a shared
    constant, not decision logic, and duplicating it would let the generator's
    dates silently drift from the validator's recency windows.

    Checked against the parsed IMPORT STATEMENTS, not the raw text — the module
    docstring necessarily names these modules to explain why it avoids them, and a
    substring scan flags that prose as a violation.
    """
    tree = ast.parse(Path(case_spec.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            imported.add(module)
            imported.update(f"{module}.{alias.name}" for alias in node.names)

    forbidden = {"criteria_rules", "criteria_logic", "decision", "policy_logic"}
    offenders = sorted(
        name for name in imported
        if any(part in forbidden for part in name.split("."))
    )
    assert not offenders, (
        f"case_spec.py imports {offenders}; the oracle must stay independent of "
        "the pipeline's decision logic or the measured accuracy is circular")

    # The single permitted agent import, asserted explicitly so that widening it
    # is a deliberate edit to this test rather than an accident.
    agent_imports = {n for n in imported if n.startswith("pa_system.agents")}
    assert agent_imports == {
        "pa_system.agents.clinical_validation",
        "pa_system.agents.clinical_validation.CORPUS_AS_OF",
    }, f"unexpected agent imports in the oracle: {sorted(agent_imports)}"


# =============================================================================
# Structure
# =============================================================================

def test_every_generated_bundle_extracts_without_error():
    for policy, spec in case_spec.all_specs():
        bundle = {"resourceType": "Bundle", "type": "collection",
                  "entry": [{"resource": r} for r in policy.build(spec.axes)]}
        evidence = extract_evidence(bundle, case_id=spec.case_id)
        assert evidence.case_id == spec.case_id


def test_case_ids_are_unique_and_stable():
    specs = [s for _, s in case_spec.all_specs()]
    ids = [s.case_id for s in specs]
    assert len(ids) == len(set(ids))
    assert all(s.case_id for s in specs), "every spec must carry an id"


def test_generation_is_deterministic():
    """No RNG anywhere: regenerating must be byte-identical or results are not
    reproducible across runs."""
    first = [c.index_row for c in dataset.generate()]
    second = [c.index_row for c in dataset.generate()]
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_every_case_has_a_well_formed_label():
    for policy, spec in case_spec.all_specs():
        result = run_oracle(policy, spec)
        assert isinstance(result.outcome, Outcome)
        assert result.coding in {"clean", "error", "indeterminate"}
        assert result.reason
        assert result.verdicts, "a case with no criterion verdicts cannot be labelled"


def test_each_case_records_which_axes_it_varied():
    """Error analysis depends on this: a disagreement must be attributable to an
    axis, not just counted."""
    for policy, spec in case_spec.all_specs():
        row = dataset.build_case(policy, spec).index_row
        assert set(row["varied_axes"]) <= set(policy.axes)
        for name in row["varied_axes"]:
            assert row["axes"][name] != policy.axes[name][0], (
                f"{spec.case_id}: {name} listed as varied but equals the baseline")


def test_dataset_is_written_separately_from_the_demo_corpus():
    """The 7 hand-authored cases must stay untouched — tests assert them by name
    and by distribution, and the narrated demo depends on them."""
    assert dataset.DEFAULT_DIR.name == "fhir_eval"
    demo = json.loads((ROOT / "data" / "fhir" / "cases_index.json").read_text(encoding="utf-8"))
    assert len(demo) == 7
    assert {c["case_id"] for c in demo} == {f"CASE-00{i}" for i in range(1, 8)}


# =============================================================================
# Oracle spot-checks — answers obvious from the policy text
# =============================================================================

@pytest.mark.parametrize("policy_id", list(POLICIES))
def test_baseline_case_is_approve(policy_id):
    """The first value of every axis is chosen to be satisfying, so the baseline
    must be APPROVE. If it is not, the axis defaults are wrong."""
    policy = POLICIES[policy_id]
    baseline = enumerate_specs(policy)[0]
    assert baseline.varied == ()
    assert run_oracle(policy, baseline).outcome == Outcome.APPROVE


@pytest.mark.parametrize("months,expected", [
    (7, Verdict.MET), (6, Verdict.MET),          # ">= 6 months" — 6 qualifies
    (5, Verdict.NOT_MET), (2, Verdict.NOT_MET),
    (None, Verdict.INDETERMINATE),               # absent != failed
])
def test_lcd001_therapy_threshold_boundary(months, expected):
    policy = POLICIES["LCD-PA-001"]
    axes = {**{k: v[0] for k, v in policy.axes.items()}, "therapy_months": months}
    assert run_oracle(policy, case_spec.CaseSpec("LCD-PA-001", axes)).verdicts[2] == expected


@pytest.mark.parametrize("imaging,expected", [
    ("recent", Verdict.MET),
    ("boundary_in", Verdict.MET),        # exactly 12 months — "within 12" includes it
    ("boundary_out", Verdict.NOT_MET),   # 13 months
    ("stale", Verdict.NOT_MET),
    ("undated", Verdict.INDETERMINATE),  # present but unverifiable
    ("absent", Verdict.INDETERMINATE),
])
def test_lcd001_imaging_recency_boundary(imaging, expected):
    policy = POLICIES["LCD-PA-001"]
    axes = {**{k: v[0] for k, v in policy.axes.items()}, "imaging": imaging}
    assert run_oracle(policy, case_spec.CaseSpec("LCD-PA-001", axes)).verdicts[1] == expected


def test_lcd002_conditional_criterion_is_not_applicable_on_the_red_flag_path():
    """The one conditional in the corpus: with qualifying neurological findings the
    conservative-therapy precondition does not apply."""
    policy = POLICIES["LCD-PA-002"]
    axes = {"dx": "radiculopathy", "exam": "positive", "therapy_weeks": None}
    result = run_oracle(policy, case_spec.CaseSpec("LCD-PA-002", axes))
    assert result.verdicts[2] == Verdict.NOT_APPLICABLE
    # ...and an undocumented therapy duration therefore must NOT cause a PEND.
    assert result.outcome == Outcome.APPROVE


def test_lcd002_conditional_criterion_applies_without_red_flags():
    policy = POLICIES["LCD-PA-002"]
    axes = {"dx": "ddd", "exam": "negative", "therapy_weeks": None}
    result = run_oracle(policy, case_spec.CaseSpec("LCD-PA-002", axes))
    assert result.verdicts[2] == Verdict.INDETERMINATE


def test_ncd003_either_branch_of_an_or_criterion_satisfies_it():
    """C2 is "3+ injections/day OR a pump"; C3 is "4+ fingersticks OR hypoglycemia
    history". Either branch alone must satisfy."""
    policy = POLICIES["NCD-PA-003"]
    base = {k: v[0] for k, v in policy.axes.items()}
    pump = run_oracle(policy, case_spec.CaseSpec("NCD-PA-003", {**base, "insulin": "pump"}))
    inj = run_oracle(policy, case_spec.CaseSpec("NCD-PA-003", {**base, "insulin": 3}))
    assert pump.verdicts[2] == inj.verdicts[2] == Verdict.MET

    hypo = run_oracle(policy, case_spec.CaseSpec("NCD-PA-003", {**base, "testing": "hypoglycemia"}))
    sticks = run_oracle(policy, case_spec.CaseSpec("NCD-PA-003", {**base, "testing": 4}))
    assert hypo.verdicts[3] == sticks.verdicts[3] == Verdict.MET


# =============================================================================
# The precedence ladder, transcribed independently in derive_outcome
# =============================================================================

def test_not_met_outranks_indeterminate():
    outcome, _ = derive_outcome({1: Verdict.NOT_MET, 2: Verdict.INDETERMINATE}, "clean")
    assert outcome == Outcome.DENY


def test_indeterminate_pends():
    outcome, _ = derive_outcome({1: Verdict.MET, 2: Verdict.INDETERMINATE}, "clean")
    assert outcome == Outcome.PEND


def test_not_applicable_is_excluded_from_the_required_set():
    outcome, _ = derive_outcome({1: Verdict.MET, 2: Verdict.NOT_APPLICABLE}, "clean")
    assert outcome == Outcome.APPROVE


def test_coding_error_denies_but_ranks_below_a_failed_criterion():
    assert derive_outcome({1: Verdict.MET}, "error")[0] == Outcome.DENY
    # A NOT_MET criterion is cited in preference to the coding flag.
    outcome, why = derive_outcome({1: Verdict.NOT_MET}, "error")
    assert outcome == Outcome.DENY and "NOT_MET" in why


def test_missing_diagnosis_pends_rather_than_denies():
    """Recorded PREDICTION (see case_spec docstring): the policy-correct answer
    for an empty record is PEND. medical_coding.py currently raises an
    `icd_not_covered` ERROR here, which would make it DENY. The oracle follows the
    policy, so any disagreement is a finding about the coding agent."""
    outcome, _ = derive_outcome({1: Verdict.INDETERMINATE}, "indeterminate")
    assert outcome == Outcome.PEND
