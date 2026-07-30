"""
Digitised real-policy criteria — LCD L37848 (Lumbar Spinal Fusion).

Every threshold asserted here is quoted verbatim in the rule it tests, and the
quotes come from the ingested document (data/policies_real/raw/L37848.pdf,
rev. eff. 2023-01-01), not from memory.

WHY THESE MATTER MORE THAN THE SYNTHETIC RULE TESTS
The synthetic criteria were authored to be machine-checkable, so digitising them
was transcription. These were written by CMS for human reviewers, and they carry
structure the synthetic set never had:

  * the four indications are ALTERNATIVES ("A patient must have at least 1 of the
    following"), so each must be independently sufficient — the boundary tests
    below are what stop a regression from quietly making them jointly required;
  * indication 2 mixes operators — (a AND b) AND (c OR d OR e) — inside a single
    criterion, which flat evaluation cannot express;
  * indication 1 has a nine-way disjunction over causes.

The INDETERMINATE cases are as important as the MET/NOT_MET ones. Real indications
rest on judgements structured FHIR does not carry, and the contract is that the
rule declines to decide rather than guessing. Each such test names the evidence
that was missing.
"""

from datetime import date

import pytest

from pa_system.agents.criteria_rules import get_rule
from pa_system.core.contracts import EvidenceItem, FhirEvidence, Verdict

AS_OF = date(2026, 7, 8)


def _obs(label, value=None, numeric=None, unit=None):
    return EvidenceItem(resource_type="Observation", label=label, value=value,
                        numeric_value=numeric, unit=unit)


def _cond(code, display):
    return EvidenceItem(resource_type="Condition", label=display, code=code,
                        code_system="ICD-10", value=display)


def _run(criterion_no, **buckets):
    rule = get_rule("LCD-L37848", criterion_no)
    assert rule is not None, f"L37848 criterion {criterion_no} is not digitised"
    return rule(FhirEvidence(case_id="X", **buckets), AS_OF)


# =============================================================================
# Indication 1 — instability due to any 1 of nine causes
# =============================================================================

@pytest.mark.parametrize("code,display,cause", [
    ("Q76.2", "Congenital spondylolisthesis", "congenital"),
    ("S32.010A", "Fracture of first lumbar vertebra", "fracture"),
    ("M43.16", "Spondylolisthesis, lumbar region", "degenerative"),
    ("C79.51", "Secondary malignant neoplasm of bone", "tumor"),
    ("M46.26", "Osteomyelitis of vertebra, lumbar region", "infection"),
    ("M96.1", "Postlaminectomy syndrome", "iatrogenic"),
])
def test_l37848_c1_any_single_cause_satisfies_the_indication(code, display, cause):
    """"instability due to any 1 of the following" — the nine causes are
    alternatives. Requiring more than one would deny covered patients."""
    out = _run(1, observations=[_obs("Lumbar instability", "5mm translation on "
                                     "flexion-extension radiographs")],
               conditions=[_cond(code, display)])
    assert out.verdict == Verdict.MET, f"{cause} alone should satisfy indication 1"
    assert cause in out.rationale


def test_l37848_c1_needs_instability_evidence_not_just_a_cause():
    """Both halves are required: the indication is instability DUE TO a cause, not
    the cause alone."""
    out = _run(1, conditions=[_cond("M43.16", "Spondylolisthesis, lumbar region")])
    assert out.verdict == Verdict.INDETERMINATE
    assert any("instability" in m for m in out.missing_evidence)


def test_l37848_c1_not_met_when_cause_is_outside_the_nine():
    """Instability from something the policy does not list is a definite NOT_MET,
    not an unknown — the list is exhaustive."""
    out = _run(1, observations=[_obs("Lumbar instability", "translation noted")],
               conditions=[_cond("E11.9", "Type 2 diabetes mellitus")])
    assert out.verdict == Verdict.NOT_MET
    assert "no qualifying cause" in out.rationale


# =============================================================================
# Indication 2 — (a AND b) AND (c OR d OR e)
# =============================================================================

def _deformity(nonop_months=18, imbalance=None, progression=None, curvature=None,
               functional=True):
    obs = []
    if functional:
        obs.append(_obs("Functional limitation in daily activities",
                        "limited by back pain"))
    if nonop_months is not None:
        obs.append(_obs("Non-operative treatment duration", str(nonop_months),
                        nonop_months, "months"))
    if imbalance is not None:
        obs.append(_obs("Sagittal imbalance", str(imbalance), imbalance, "cm"))
    if progression is not None:
        obs.append(_obs("Deformity progression", str(progression), progression, "degrees"))
    if curvature is not None:
        obs.append(_obs("Cobb angle", str(curvature), curvature, "degrees"))
    return obs


@pytest.mark.parametrize("kwargs,label", [
    ({"imbalance": 5}, "imbalance exactly 5 cm ('at least 5 cm')"),
    ({"progression": 10}, "progression exactly 10 degrees ('at least 10')"),
    ({"curvature": 31}, "curvature 31 degrees ('greater than 30')"),
])
def test_l37848_c2_any_one_severity_measure_suffices(kwargs, label):
    """"Any 1 of these 3 criteria must be met" — c, d and e are alternatives."""
    out = _run(2, observations=_deformity(**kwargs))
    assert out.verdict == Verdict.MET, label


def test_l37848_c2_curvature_boundary_is_strictly_greater_than_30():
    """The policy says "greater than 30 degrees", not "at least". 30 exactly fails."""
    assert _run(2, observations=_deformity(curvature=30)).verdict == Verdict.NOT_MET
    assert _run(2, observations=_deformity(curvature=31)).verdict == Verdict.MET


def test_l37848_c2_imbalance_boundary_is_at_least_5():
    assert _run(2, observations=_deformity(imbalance=4.9)).verdict == Verdict.NOT_MET
    assert _run(2, observations=_deformity(imbalance=5)).verdict == Verdict.MET


def test_l37848_c2_mandatory_pair_gates_the_severity_measures():
    """(a AND b) are mandatory: a qualifying severity measure cannot rescue a
    patient who has not completed a year of non-operative treatment."""
    out = _run(2, observations=_deformity(nonop_months=6, curvature=45))
    assert out.verdict == Verdict.NOT_MET
    assert "< 12" in out.rationale


def test_l37848_c2_one_year_boundary():
    assert _run(2, observations=_deformity(nonop_months=11, curvature=45)
                ).verdict == Verdict.NOT_MET
    assert _run(2, observations=_deformity(nonop_months=12, curvature=45)
                ).verdict == Verdict.MET


def test_l37848_c2_missing_mandatory_evidence_is_indeterminate_not_denied():
    out = _run(2, observations=_deformity(functional=False, curvature=45))
    assert out.verdict == Verdict.INDETERMINATE
    assert any("functional limitation" in m for m in out.missing_evidence)


def test_l37848_c2_no_severity_measure_documented_is_indeterminate():
    """Mandatory pair satisfied but none of c/d/e recorded — unknown, not failed."""
    out = _run(2, observations=_deformity())
    assert out.verdict == Verdict.INDETERMINATE
    assert any("imbalance" in m for m in out.missing_evidence)


def test_l37848_c2_all_severity_measures_below_threshold_is_not_met():
    out = _run(2, observations=_deformity(imbalance=2, progression=3, curvature=10))
    assert out.verdict == Verdict.NOT_MET
    assert "threshold" in out.rationale


# =============================================================================
# Indication 3 — all four conditions required
# =============================================================================

def _pseudarthrosis(months=24, include=("pain", "since", "pseudo", "conservative")):
    obs = []
    if "pain" in include:
        obs.append(_obs("Post-operative pain reduction", "initial relief for 4 months"))
    if "since" in include and months is not None:
        obs.append(_obs("Months since prior spine surgery", str(months), months, "months"))
    if "pseudo" in include:
        obs.append(_obs("Radiographic pseudarthrosis", "nonunion at L4-L5 on CT"))
    if "conservative" in include:
        obs.append(_obs("Conservative treatment", "PT, injections, NSAIDs exhausted"))
    return obs


def test_l37848_c3_all_four_conditions_met():
    assert _run(3, observations=_pseudarthrosis()).verdict == Verdict.MET


@pytest.mark.parametrize("drop", ["pain", "since", "pseudo", "conservative"])
def test_l37848_c3_any_missing_condition_is_indeterminate(drop):
    """"if the following conditions are all met" — every one is required, and an
    undocumented one is unknown rather than failed."""
    include = tuple(x for x in ("pain", "since", "pseudo", "conservative") if x != drop)
    out = _run(3, observations=_pseudarthrosis(include=include))
    assert out.verdict == Verdict.INDETERMINATE
    assert out.missing_evidence


def test_l37848_c3_one_year_since_prior_surgery_boundary():
    assert _run(3, observations=_pseudarthrosis(months=11)).verdict == Verdict.NOT_MET
    assert _run(3, observations=_pseudarthrosis(months=12)).verdict == Verdict.MET


# =============================================================================
# Indication 4 — symptomatic compression
# =============================================================================

def test_l37848_c4_symptomatic_compression_is_met():
    out = _run(4, observations=[_obs("Neural compression",
                                     "L5 nerve root compression with radicular pain")])
    assert out.verdict == Verdict.MET


def test_l37848_c4_incidental_compression_is_not_met():
    """"SYMPTOMATIC compression" — the policy does not cover incidental findings,
    and treating an incidental one as qualifying would authorise unnecessary
    surgery."""
    out = _run(4, observations=[_obs("Neural compression",
                                     "incidental canal narrowing, asymptomatic")])
    assert out.verdict == Verdict.NOT_MET


def test_l37848_c4_absent_compression_is_indeterminate():
    out = _run(4)
    assert out.verdict == Verdict.INDETERMINATE


# =============================================================================
# The whole policy: alternatives really are alternatives
# =============================================================================

def test_meeting_only_indication_4_establishes_coverage():
    """End-to-end through the declared structure. A patient with symptomatic neural
    compression and nothing else is COVERED — this is the inversion that flat
    conjunctive evaluation produced before criterion groups existed."""
    from pa_system.agents.policy_logic import logic_for
    from pa_system.core.contracts import CriterionValidation
    from pa_system.core.criteria_logic import evaluate

    evidence = FhirEvidence(case_id="X", observations=[
        _obs("Neural compression", "L5 root compression with radicular pain")])

    verdicts = []
    for number in (1, 2, 3, 4):
        outcome = get_rule("LCD-L37848", number)(evidence, AS_OF)
        verdicts.append(CriterionValidation(
            policy_id="LCD-L37848", criterion_no=number,
            criterion_label=f"Criterion {number}", criterion_text="...",
            source_file="L37848.pdf", verdict=outcome.verdict, method=outcome.method,
            certainty=outcome.certainty))

    assert verdicts[3].verdict == Verdict.MET
    assert [v.verdict for v in verdicts[:3]] == [Verdict.INDETERMINATE] * 3

    result = evaluate(logic_for("LCD-L37848", [1, 2, 3, 4]), verdicts)
    assert result.verdict == Verdict.MET, (
        "indication 4 alone must establish coverage — the other three are "
        "alternatives, not additional requirements")
    assert result.driving_criteria == [4]
