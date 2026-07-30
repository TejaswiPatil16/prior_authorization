"""
case_spec.py  —  evidence axes, FHIR construction, and the GROUND-TRUTH ORACLE
-----------------------------------------------------------------------------
Replaces hand-authoring cases with a declarative one. A CaseSpec is a point in a
small space of evidence AXES ("therapy_months = 5", "imaging = undated"), and
from that single point we derive TWO things independently:

    1. the FHIR bundle    (build_resources)
    2. the expected label (oracle)

-----------------------------------------------------------------------------
THE ONE RULE THAT MAKES THIS EVALUATION WORTH ANYTHING

The oracle NEVER imports agents.criteria_rules, core.criteria_logic, or anything
else the pipeline uses to decide. It re-derives the expected verdict from the
POLICY TEXT, and its thresholds are transcribed a second time, by hand, here.

That duplication is not an oversight to be refactored away — it IS the
experiment. If the oracle called the system's own rules, agreement would be
guaranteed by construction and the measured accuracy would be exactly 100% while
telling us nothing. Two independent transcriptions of the same policy give a
real, falsifiable comparison: where they disagree, either the implementation or
the oracle is wrong about the policy, and both are worth knowing.

Anyone tempted to "remove the duplication" should read this paragraph first.

-----------------------------------------------------------------------------
WHY AXES AND NOT MORE HAND-WRITTEN CASES

The original corpus was 7 cases, each written to pass. Two problems: N=7 supports
no statistics, and cases authored by the same person who wrote the rules test
that person's consistency, not the system's correctness. Axes fix both:

  * COVERAGE IS ARGUABLE. Every case names exactly which axis values it varies
    from a satisfying baseline, so a disagreement is attributable ("9 of 12
    failures were on imaging=undated") instead of anecdotal. That is what turns a
    results chapter into error analysis.
  * BOUNDARIES ARE EXPLICIT. Numeric axes carry values just below, at, and above
    each policy threshold (5 / 6 / 7 months against a ">= 6 months" rule), which
    is where off-by-one errors live and where hand-authored cases never go.
  * SIZE COMES FREE. Pairwise (2-way) combinatorial coverage over these axes
    yields ~200 cases, a standard and citable test-design strategy rather than an
    arbitrary pile.

-----------------------------------------------------------------------------
WHAT THE ORACLE DELIBERATELY DOES *NOT* MIRROR

The oracle encodes what the POLICY requires, not what the implementation happens
to do. Two places where we expect that to produce disagreement, on purpose:

  * NO DOCUMENTED DIAGNOSIS. medical_coding.py flags an `icd_not_covered` ERROR
    when no documented diagnosis is in the policy's covered set — and an empty
    record trivially satisfies "none are covered", so a bundle with no Condition
    at all currently produces DENY. The policy-correct answer is PEND: nothing
    was documented, so nothing can be concluded. The oracle says PEND. Any
    resulting disagreement is a real finding about the coding agent, not oracle
    noise.
  * CONTRADICTORY EVIDENCE. A coded radiculopathy diagnosis alongside a
    "no focal deficit" exam is contradictory. The oracle follows the policy (a
    coded qualifying diagnosis satisfies the criterion) and does not attempt
    reconciliation. Reconciling contradictory evidence is out of scope for the
    MVP and is flagged as such rather than silently resolved.

Both are predictions recorded BEFORE running the comparison, which is what stops
post-hoc rationalisation of whatever the numbers turn out to be.

-----------------------------------------------------------------------------
SCOPE: retrieval is held constant. Every generated case requests a CPT that
routes deterministically (tier `cpt_exact`) to its intended policy, so the
measured decision accuracy is not confounded by retrieval error. Retrieval is
measured separately by rag/evaluation.py.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from itertools import combinations
from typing import Any

# Reference "now". Must match agents.clinical_validation.CORPUS_AS_OF or recency
# windows shift under the generated dates. Imported rather than restated so the
# two can never drift.
from pa_system.agents.clinical_validation import CORPUS_AS_OF as AS_OF
from pa_system.core.contracts import Outcome, Verdict

# =============================================================================
# Dates
# =============================================================================


def months_before(n: int) -> str:
    """ISO date `n` calendar months before AS_OF, always on day 1.

    Day 1 is deliberate. The recency helper the rules use subtracts a month when
    `as_of.day < d.day`; pinning the day below AS_OF's day (8) removes that
    correction, so "n months before" means exactly n months of elapsed time and
    the boundary cases (12 vs 13) are unambiguous instead of off-by-one.
    """
    total = (AS_OF.year * 12 + AS_OF.month - 1) - n
    return date(total // 12, total % 12 + 1, 1).isoformat()


# =============================================================================
# FHIR resource builders (mirrors the shapes in scripts/generate_fhir.py, which
# defines the input-shape contract that fhir/extractor.py reads)
# =============================================================================


def patient(pid: str) -> dict:
    return {"resourceType": "Patient", "id": pid, "name": "Synthetic Eval",
            "birthDate": "1970-01-01"}


def condition(code: str, display: str, onset: str | None = None) -> dict:
    r: dict[str, Any] = {
        "resourceType": "Condition",
        "code": {"coding": [{"system": "ICD-10", "code": code, "display": display}]},
    }
    if onset:
        r["onsetDateTime"] = onset
    return r


def observation(name: str, value: Any, unit: str | None = None,
                eff: str | None = None) -> dict:
    r: dict[str, Any] = {
        "resourceType": "Observation",
        "code": {"text": name},
        "valueQuantity": {"value": value, "unit": unit} if unit else {"value": value},
    }
    if eff:
        r["effectiveDateTime"] = eff
    return r


def medication(name: str) -> dict:
    return {"resourceType": "MedicationRequest",
            "medicationCodeableConcept": {"text": name}, "status": "active"}


def encounter(kind: str, when: str | None) -> dict:
    r: dict[str, Any] = {"resourceType": "Encounter", "class": kind, "status": "finished"}
    if when:
        r["period"] = {"start": when}
    return r


# =============================================================================
# Spec
# =============================================================================


@dataclass(frozen=True)
class CaseSpec:
    policy_id: str
    axes: dict[str, Any]
    varied: tuple[str, ...] = ()      # axis names differing from the baseline
    case_id: str = ""

    def describe(self) -> str:
        if not self.varied:
            return "baseline (all criteria satisfiable)"
        return "; ".join(f"{k}={self.axes[k]!r}" for k in self.varied)


@dataclass
class OracleResult:
    """Expected labels for a spec, derived from the policy text."""

    verdicts: dict[int, Verdict]
    coding: str                       # "clean" | "error" | "indeterminate"
    outcome: Outcome
    reason: str


@dataclass
class PolicySpec:
    policy_id: str
    cpt: str                          # routes deterministically to this policy
    service: str
    axes: dict[str, list[Any]]        # first value of each list = baseline
    build: Callable[[dict], list[dict]]
    oracle: Callable[[dict], tuple[dict[int, Verdict], str, str]]
    tag: str
    covered_icd10: list[str] = field(default_factory=list)


# --- shared outcome derivation (the precedence ladder, transcribed once) ------

def derive_outcome(verdicts: dict[int, Verdict], coding: str) -> tuple[Outcome, str]:
    """Combine expected criterion verdicts + coding status into the expected
    outcome.

    This restates the ladder documented in agents/decision.py rather than calling
    it, for the independence reason in the module docstring. All three synthetic
    policies are CONJUNCTIVE, so combination here is plain all-of; a disjunctive
    real policy needs its own any-of combination written alongside its criteria.
    """
    required = {n: v for n, v in verdicts.items() if v != Verdict.NOT_APPLICABLE}
    if any(v == Verdict.NOT_MET for v in required.values()):
        failed = sorted(n for n, v in required.items() if v == Verdict.NOT_MET)
        return Outcome.DENY, f"criteria {failed} NOT_MET"
    if coding == "error":
        return Outcome.DENY, "coding mismatch (documented diagnosis not covered)"
    unknown = sorted(n for n, v in required.items() if v == Verdict.INDETERMINATE)
    if unknown:
        return Outcome.PEND, f"criteria {unknown} INDETERMINATE"
    if coding == "indeterminate":
        return Outcome.PEND, "no diagnosis documented — nothing to evaluate coding against"
    if not required:
        return Outcome.PEND, "no applicable criteria"
    return Outcome.APPROVE, "all required criteria MET, coding consistent"


# =============================================================================
# LCD-PA-001 — Lumbar Spinal Fusion
#   C1 qualifying spinal dx CONFIRMED by MRI/CT within 12 months
#   C2 >= 6 months conservative therapy
#   C3 pain >= 3 months AND a validated functional assessment
#   C4 imaging findings correlate with symptoms
# =============================================================================

_DX_001 = {
    "spondylolisthesis": ("M43.16", "Spondylolisthesis, lumbar region"),
    "low_back_pain": ("M54.5", "Low back pain"),        # NOT in covered set
}
_IMG_AGE = {"recent": 2, "stale": 18, "boundary_in": 12, "boundary_out": 13}


def _build_001(a: dict) -> list[dict]:
    out = [patient("ev001")]
    if a["dx"] != "absent":
        code, display = _DX_001[a["dx"]]
        out.append(condition(code, display, months_before(8)))
    if a["imaging"] != "absent":
        narrative = {
            "correlating": "spondylolisthesis L4-L5 correlating with symptoms",
            "incidental": "incidental disc bulge, does not correlate with symptoms",
            "silent": "disc space narrowing at L4-L5",
        }[a["narrative"]]
        eff = None if a["imaging"] == "undated" else months_before(_IMG_AGE[a["imaging"]])
        out.append(observation("MRI lumbar spine", narrative, eff=eff))
    if a["therapy_months"] is not None:
        out.append(observation("Conservative therapy duration months",
                               a["therapy_months"], "months"))
    if a["pain_months"] is not None:
        out.append(observation("Pain duration months", a["pain_months"], "months"))
    if a["functional"]:
        out.append(observation("Oswestry Disability Index", 58, "percent"))
    return out


def _oracle_001(a: dict) -> tuple[dict[int, Verdict], str, str]:
    v: dict[int, Verdict] = {}
    notes = []

    # C1: needs BOTH a qualifying dx and dated confirming imaging within 12 months.
    qualifying = a["dx"] == "spondylolisthesis"
    if not qualifying or a["imaging"] == "absent":
        v[1] = Verdict.INDETERMINATE
        notes.append("C1: qualifying diagnosis and/or imaging not documented")
    elif a["imaging"] == "undated":
        v[1] = Verdict.INDETERMINATE
        notes.append("C1: imaging undated, recency unverifiable")
    elif _IMG_AGE[a["imaging"]] <= 12:
        v[1] = Verdict.MET
    else:
        v[1] = Verdict.NOT_MET
        notes.append("C1: confirming imaging older than 12 months")

    # C2: >= 6 months conservative therapy.
    t = a["therapy_months"]
    if t is None:
        v[2] = Verdict.INDETERMINATE
        notes.append("C2: conservative therapy not documented")
    else:
        v[2] = Verdict.MET if t >= 6 else Verdict.NOT_MET

    # C3: pain >= 3 months AND a validated functional assessment.
    p = a["pain_months"]
    if p is None or not a["functional"]:
        v[3] = Verdict.INDETERMINATE
        notes.append("C3: pain duration and/or functional assessment missing")
    else:
        v[3] = Verdict.MET if p >= 3 else Verdict.NOT_MET

    # C4: imaging findings must correlate with symptoms (free text).
    if a["imaging"] == "absent":
        v[4] = Verdict.INDETERMINATE
        notes.append("C4: no imaging narrative")
    elif a["narrative"] == "correlating":
        v[4] = Verdict.MET
    elif a["narrative"] == "incidental":
        v[4] = Verdict.NOT_MET
        notes.append("C4: findings incidental / not correlated")
    else:
        # Narrative silent on correlation. Rules-only cannot conclude; the policy
        # requires correlation to be documented, so this is genuinely unknown.
        v[4] = Verdict.INDETERMINATE
        notes.append("C4: narrative silent on symptom correlation")

    coding = _coding_status(a["dx"], _DX_001, ["M48.06", "M43.16", "M51.16"])
    return v, coding, "; ".join(notes)


# =============================================================================
# LCD-PA-002 — Lumbar Spine MRI
#   C1 low back pain WITH neurological signs OR red-flag features
#   C2 CONDITIONAL: for non-red-flag presentations, >= 4 weeks conservative therapy
#   C3 documentation: the neurological findings must be on file
# =============================================================================

_DX_002 = {
    "radiculopathy": ("M54.16", "Radiculopathy, lumbar region"),   # neuro-qualifying
    "ddd": ("M51.16", "Degenerative disc disease, lumbar"),        # covered, non-neuro
    "low_back_pain": ("M54.5", "Low back pain"),                   # NOT covered
}
_EXAM_TEXT = {
    "positive": "left L5 motor weakness 4/5, decreased sensation",
    "negative": "no focal deficit",
}


def _build_002(a: dict) -> list[dict]:
    out = [patient("ev002")]
    code, display = _DX_002[a["dx"]]
    out.append(condition(code, display, months_before(2)))
    if a["exam"] != "absent":
        out.append(observation("Neurological exam", _EXAM_TEXT[a["exam"]],
                               eff=months_before(1)))
    if a["therapy_weeks"] is not None:
        out.append(observation("Conservative therapy duration weeks",
                               a["therapy_weeks"], "weeks"))
    return out


def _oracle_002(a: dict) -> tuple[dict[int, Verdict], str, str]:
    v: dict[int, Verdict] = {}
    notes = []

    # A coded radiculopathy diagnosis satisfies the neurological requirement on
    # its own; otherwise a positive exam does. See the docstring note on
    # contradictory evidence (coded dx + negative exam) — the policy is followed,
    # not reconciled.
    neuro = a["dx"] == "radiculopathy" or a["exam"] == "positive"

    if a["exam"] == "absent" and a["dx"] != "radiculopathy":
        v[1] = Verdict.INDETERMINATE
        notes.append("C1: no exam and no qualifying diagnosis")
    elif neuro:
        v[1] = Verdict.MET
    else:
        v[1] = Verdict.NOT_MET
        notes.append("C1: no neurological signs or red flags")

    # C2 is conditional on the presentation being non-red-flag.
    if neuro:
        v[2] = Verdict.NOT_APPLICABLE
    else:
        w = a["therapy_weeks"]
        if w is None:
            v[2] = Verdict.INDETERMINATE
            notes.append("C2: non-red-flag presentation, therapy not documented")
        else:
            v[2] = Verdict.MET if w >= 4 else Verdict.NOT_MET

    # C3 is pure documentation: is an exam on file at all?
    if a["exam"] == "absent":
        v[3] = Verdict.INDETERMINATE
        notes.append("C3: no documented neurological examination")
    else:
        v[3] = Verdict.MET

    coding = _coding_status(a["dx"], _DX_002, ["M54.16", "M51.16", "G55"])
    return v, coding, "; ".join(notes)


# =============================================================================
# NCD-PA-003 — Continuous Glucose Monitoring
#   C1 confirmed type 1 or type 2 diabetes
#   C2 intensive insulin regimen: >= 3 injections/day OR an insulin pump
#   C3 frequent self-testing: >= 4 fingersticks/day OR problematic hypoglycemia
#   C4 in-person evaluation within the preceding 6 months
# =============================================================================

_DX_003 = {
    "type1": ("E10.9", "Type 1 diabetes mellitus"),
    "type2": ("E11.9", "Type 2 diabetes mellitus"),
}
_ENC_AGE = {"recent": 2, "stale": 9, "boundary_in": 6, "boundary_out": 7}


def _build_003(a: dict) -> list[dict]:
    out = [patient("ev003")]
    if a["dx"] != "absent":
        code, display = _DX_003[a["dx"]]
        out.append(condition(code, display, months_before(30)))
    if a["insulin"] == "pump":
        out.append(medication("Insulin pump therapy"))
    elif a["insulin"] is not None:
        out.append(medication("Insulin glargine"))
        out.append(observation("Insulin injections per day", a["insulin"], "count"))
    if a["testing"] == "hypoglycemia":
        out.append(condition("E16.2", "Hypoglycemia, unspecified", months_before(4)))
    elif a["testing"] is not None:
        out.append(observation("Fingerstick tests per day", a["testing"], "count"))
    if a["encounter"] != "absent":
        when = None if a["encounter"] == "undated" else months_before(_ENC_AGE[a["encounter"]])
        out.append(encounter("in-person", when))
    return out


def _oracle_003(a: dict) -> tuple[dict[int, Verdict], str, str]:
    v: dict[int, Verdict] = {}
    notes = []

    if a["dx"] == "absent":
        v[1] = Verdict.INDETERMINATE
        notes.append("C1: no diabetes diagnosis documented")
    else:
        v[1] = Verdict.MET

    ins = a["insulin"]
    if ins == "pump":
        v[2] = Verdict.MET
    elif ins is None:
        v[2] = Verdict.INDETERMINATE
        notes.append("C2: insulin regimen not documented")
    else:
        v[2] = Verdict.MET if ins >= 3 else Verdict.NOT_MET

    test = a["testing"]
    if test == "hypoglycemia":
        v[3] = Verdict.MET
    elif test is None:
        v[3] = Verdict.INDETERMINATE
        notes.append("C3: testing frequency and hypoglycemia history both absent")
    else:
        v[3] = Verdict.MET if test >= 4 else Verdict.NOT_MET

    enc = a["encounter"]
    if enc == "absent":
        v[4] = Verdict.INDETERMINATE
        notes.append("C4: no in-person evaluation documented")
    elif enc == "undated":
        v[4] = Verdict.INDETERMINATE
        notes.append("C4: in-person evaluation undated")
    elif _ENC_AGE[enc] <= 6:
        v[4] = Verdict.MET
    else:
        v[4] = Verdict.NOT_MET
        notes.append("C4: most recent in-person evaluation older than 6 months")

    # Hypoglycemia alone documents a condition, but not a COVERED one.
    if a["dx"] == "absent":
        coding = "indeterminate" if a["testing"] != "hypoglycemia" else "error"
    else:
        coding = "clean"
    return v, coding, "; ".join(notes)


# =============================================================================
# Shared coding oracle
# =============================================================================


def _coding_status(dx_key: str, dx_table: dict, covered: list[str]) -> str:
    """Expected coding status from the documented diagnosis alone.

    "indeterminate" (not "error") when NOTHING is documented — see the docstring:
    an empty record cannot be a coverage mismatch, only an unanswered question.
    """
    if dx_key == "absent":
        return "indeterminate"
    code = dx_table[dx_key][0]
    return "clean" if code in covered else "error"


# =============================================================================
# Policy registry
# =============================================================================

POLICIES: dict[str, PolicySpec] = {
    "LCD-PA-001": PolicySpec(
        policy_id="LCD-PA-001", cpt="22612", service="Lumbar spinal fusion", tag="FUS",
        covered_icd10=["M48.06", "M43.16", "M51.16"],
        axes={
            # First value of each list is the BASELINE (a satisfiable case).
            "dx": ["spondylolisthesis", "low_back_pain", "absent"],
            "imaging": ["recent", "boundary_in", "boundary_out", "stale", "undated", "absent"],
            "narrative": ["correlating", "incidental", "silent"],
            "therapy_months": [7, 6, 5, 2, None],
            "pain_months": [9, 3, 1, None],
            "functional": [True, False],
        },
        build=_build_001, oracle=_oracle_001),
    "LCD-PA-002": PolicySpec(
        policy_id="LCD-PA-002", cpt="72148", service="MRI lumbar spine without contrast",
        tag="MRI", covered_icd10=["M54.16", "M51.16", "G55"],
        axes={
            "dx": ["radiculopathy", "ddd", "low_back_pain"],
            "exam": ["positive", "negative", "absent"],
            "therapy_weeks": [6, 4, 2, None],
        },
        build=_build_002, oracle=_oracle_002),
    "NCD-PA-003": PolicySpec(
        policy_id="NCD-PA-003", cpt="95250", service="Continuous glucose monitoring setup",
        tag="CGM", covered_icd10=["E10.9", "E11.9", "E11.65"],
        axes={
            "dx": ["type1", "type2", "absent"],
            "insulin": ["pump", 4, 3, 2, None],
            "testing": [5, 4, "hypoglycemia", 2, None],
            "encounter": ["recent", "boundary_in", "boundary_out", "stale", "undated", "absent"],
        },
        build=_build_003, oracle=_oracle_003),
}


# =============================================================================
# Spec enumeration: baseline + one-axis + pairwise (2-way) coverage
# =============================================================================


def _baseline(axes: dict[str, list]) -> dict:
    return {k: v[0] for k, v in axes.items()}


def enumerate_specs(policy: PolicySpec) -> list[CaseSpec]:
    """Baseline, every single-axis perturbation, then every 2-way combination.

    Pairwise rather than the full cartesian product: the full grid for
    LCD-PA-001 is 6x6x3x5x4x2 = 4320 cases, which is slow to evaluate and
    dominated by redundant triples. 2-way coverage is the standard combinatorial
    test-design compromise and catches interaction bugs (e.g. "undated imaging
    AND missing therapy") while staying enumerable and explainable.

    Deterministic ordering — no RNG anywhere — so regenerating the dataset gives
    byte-identical output and results stay reproducible.
    """
    base = _baseline(policy.axes)
    names = list(policy.axes)
    specs: list[CaseSpec] = [CaseSpec(policy.policy_id, dict(base), ())]

    # One axis at a time.
    for name in names:
        for value in policy.axes[name][1:]:
            specs.append(CaseSpec(policy.policy_id, {**base, name: value}, (name,)))

    # Two axes at a time.
    for a, b in combinations(names, 2):
        for va in policy.axes[a][1:]:
            for vb in policy.axes[b][1:]:
                specs.append(CaseSpec(policy.policy_id, {**base, a: va, b: vb}, (a, b)))

    # Assign stable ids in enumeration order.
    return [CaseSpec(s.policy_id, s.axes, s.varied, f"EV-{policy.tag}-{i:04d}")
            for i, s in enumerate(specs, start=1)]


def run_oracle(policy: PolicySpec, spec: CaseSpec) -> OracleResult:
    verdicts, coding, reason = policy.oracle(spec.axes)
    outcome, why = derive_outcome(verdicts, coding)
    detail = f"{why}" + (f" — {reason}" if reason else "")
    return OracleResult(verdicts=verdicts, coding=coding, outcome=outcome, reason=detail)


def all_specs() -> list[tuple[PolicySpec, CaseSpec]]:
    out: list[tuple[PolicySpec, CaseSpec]] = []
    for policy in POLICIES.values():
        out.extend((policy, s) for s in enumerate_specs(policy))
    return out
