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
    # How this policy combines its criteria. Conjunctive by default; a real
    # disjunctive policy passes combine_any_of. Transcribed from the policy text,
    # never imported from the pipeline's own structure model.
    combine: Callable[[dict[int, Verdict]], tuple[Verdict, str]] | None = None


# --- shared outcome derivation (the precedence ladder, transcribed once) ------

def combine_all_of(verdicts: dict[int, Verdict]) -> tuple[Verdict, str]:
    """CONJUNCTIVE combination — every criterion required.

    Transcribed a second time here, deliberately. Importing core.criteria_logic
    would make the oracle's structural reasoning a function of the code under test,
    which is precisely what tests/test_case_spec.py forbids: the whole point is two
    independent readings of the same policy.
    """
    live = {n: v for n, v in verdicts.items() if v != Verdict.NOT_APPLICABLE}
    if not live:
        return Verdict.NOT_APPLICABLE, "no applicable criteria"
    failed = sorted(n for n, v in live.items() if v == Verdict.NOT_MET)
    if failed:
        return Verdict.NOT_MET, f"criteria {failed} NOT_MET"
    unknown = sorted(n for n, v in live.items() if v == Verdict.INDETERMINATE)
    if unknown:
        return Verdict.INDETERMINATE, f"criteria {unknown} INDETERMINATE"
    return Verdict.MET, "all required criteria MET"


def combine_any_of(verdicts: dict[int, Verdict]) -> tuple[Verdict, str]:
    """DISJUNCTIVE combination — at least one criterion suffices.

    Required by real LCD L37848: "A patient must have at least 1 of the following:".

    The short-circuit is the substance: ONE established indication settles coverage
    and any unresolved alternatives become irrelevant. Reading it the other way —
    pending because indication 3 is undocumented when indication 1 is already
    satisfied — demands evidence the policy never asked for, and is the
    over-cautious failure a conservative implementer naturally writes.
    """
    live = {n: v for n, v in verdicts.items() if v != Verdict.NOT_APPLICABLE}
    if not live:
        return Verdict.NOT_APPLICABLE, "no applicable criteria"
    met = sorted(n for n, v in live.items() if v == Verdict.MET)
    if met:
        return Verdict.MET, f"criterion {met[0]} establishes coverage (any-of)"
    unknown = sorted(n for n, v in live.items() if v == Verdict.INDETERMINATE)
    if unknown:
        return Verdict.INDETERMINATE, f"no indication established; {unknown} unresolved"
    return Verdict.NOT_MET, "every indication failed"


def derive_outcome(verdicts: dict[int, Verdict], coding: str,
                   combine: Callable[[dict[int, Verdict]], tuple[Verdict, str]] | None = None
                   ) -> tuple[Outcome, str]:
    """Combine expected criterion verdicts + coding status into the expected outcome.

    Restates the ladder documented in agents/decision.py rather than calling it, for
    the independence reason in the module docstring. `combine` defaults to
    conjunctive because all three synthetic policies are; a disjunctive real policy
    passes `combine_any_of` (see PolicySpec.combine).
    """
    verdict, why = (combine or combine_all_of)(verdicts)

    if verdict == Verdict.NOT_MET:
        return Outcome.DENY, why
    if coding == "error":
        return Outcome.DENY, "coding mismatch (documented diagnosis not covered)"
    if verdict == Verdict.INDETERMINATE:
        return Outcome.PEND, why
    if coding == "indeterminate":
        return Outcome.PEND, "no diagnosis documented — nothing to evaluate coding against"
    if verdict == Verdict.NOT_APPLICABLE:
        return Outcome.PEND, "no applicable criteria"
    return Outcome.APPROVE, f"{why}, coding consistent"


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

# =============================================================================
# REAL CMS POLICY — LCD L37848, Lumbar Spinal Fusion
# -----------------------------------------------------------------------------
# The first DISJUNCTIVE policy in the corpus, and the reason the oracle needed
# `combine_any_of`. Its four indications are alternative routes to coverage, so the
# axes are shaped differently from the synthetic policies: instead of varying each
# criterion of a conjunctive set, each axis controls whether ONE indication is
# satisfiable, and the case is covered if ANY of them is.
#
# That shape is what makes these cases worth generating. The synthetic corpus can
# never produce a case where "criterion 2 is unresolved but the request is still
# approved", because in a conjunctive policy an unresolved criterion always PENDs.
# Here it is the normal outcome, and it exercises the strong-OR short-circuit on
# authentic policy structure.
#
# Thresholds transcribed from data/policies_real/raw/L37848.pdf a SECOND time —
# independently of agents/criteria_rules.py, per the module docstring.
# =============================================================================

# (icd10, display, is_a_qualifying_instability_cause, is_in_the_policy_covered_set)
#
# THE FOURTH FIELD EXISTS BECAUSE THE ORACLE WAS WRONG ABOUT IT.
# The first version used C79.51 (secondary malignant neoplasm of bone) for "tumor"
# and assumed coverage, reasoning that "Tumor" is one of the nine instability causes
# indication 1 lists. All 12 tumor cases disagreed with the system, which said DENY.
#
# Diagnosis: the system was right. L37848's billing article (A56396) lists PRIMARY
# spinal tumours — C41.2 vertebral column, C70.1 spinal meninges, C72.0/C72.1 spinal
# cord and cauda equina — and C79.51, metastatic disease TO bone, is not among them.
# A cause being clinically qualifying does not make every code for it covered; the
# clinical criterion and the covered-code list are separate gates, and the oracle had
# collapsed them.
#
# The fix keeps BOTH: a covered tumour code that should APPROVE, and the uncovered
# one that should DENY. That boundary is now a deliberate test rather than an
# accident, and it is the clearest evidence in the project that the oracle is
# genuinely independent — a mirror of the implementation could not have been wrong
# here, and could not have been caught.
_L37848_DX = {
    "degenerative": ("M43.16", "Spondylolisthesis, lumbar region", True, True),
    "fracture": ("S32.010A", "Fracture of first lumbar vertebra", True, True),
    "tumor": ("C41.2", "Malignant neoplasm of vertebral column", True, True),
    "tumor_secondary": ("C79.51", "Secondary malignant neoplasm of bone", True, False),
    "unlisted": ("E11.9", "Type 2 diabetes mellitus", False, False),
}


def _build_l37848(a: dict) -> list[dict]:
    out = [patient("ev-fus-real")]

    code, display, _, _ = _L37848_DX[a["dx"]]
    out.append(condition(code, display, months_before(10)))

    if a["instability"] != "absent":
        out.append(observation("Lumbar instability",
                               "5 mm translation on flexion-extension radiographs",
                               eff=months_before(2)))

    if a["deformity"] != "absent":
        if a["deformity"] != "no_functional":
            out.append(observation("Functional limitation in daily activities",
                                   "limited by back pain"))
        months = {"qualifying": 18, "short_nonop": 6, "boundary_nonop": 12,
                  "no_severity": 18, "below_severity": 18, "no_functional": 18}[a["deformity"]]
        out.append(observation("Non-operative treatment duration", months, "months"))
        curvature = {"qualifying": 45, "short_nonop": 45, "boundary_nonop": 45,
                     "below_severity": 20, "no_severity": None, "no_functional": 45}[a["deformity"]]
        if curvature is not None:
            out.append(observation("Cobb angle", curvature, "degrees"))

    if a["pseudarthrosis"] != "absent":
        out.append(observation("Post-operative pain reduction", "initial relief 4 months"))
        out.append(observation("Radiographic pseudarthrosis", "nonunion at L4-L5 on CT"))
        out.append(observation("Conservative treatment", "PT, injections exhausted"))
        months = {"qualifying": 24, "too_recent": 6}[a["pseudarthrosis"]]
        out.append(observation("Months since prior spine surgery", months, "months"))

    if a["compression"] != "absent":
        narrative = {"symptomatic": "L5 nerve root compression with radicular pain",
                     "incidental": "incidental canal narrowing, asymptomatic"}[a["compression"]]
        out.append(observation("Neural compression", narrative, eff=months_before(1)))

    return out


def _oracle_l37848(a: dict) -> tuple[dict[int, Verdict], str, str]:
    v: dict[int, Verdict] = {}
    notes = []
    _, _, qualifying_cause, code_is_covered = _L37848_DX[a["dx"]]

    # -- Indication 1: instability DUE TO one of nine listed causes --------
    if a["instability"] == "absent":
        v[1] = Verdict.INDETERMINATE
        notes.append("I1: no instability finding")
    elif qualifying_cause:
        v[1] = Verdict.MET
    else:
        v[1] = Verdict.NOT_MET
        notes.append("I1: instability present but cause not among the nine listed")

    # -- Indication 2: (functional AND >=1yr non-op) AND (>=5cm | >=10deg | >30deg)
    deformity = a["deformity"]
    if deformity == "absent":
        v[2] = Verdict.INDETERMINATE
        notes.append("I2: no deformity workup documented")
    elif deformity == "no_functional":
        v[2] = Verdict.INDETERMINATE
        notes.append("I2: functional limitation not documented")
    elif deformity == "short_nonop":
        v[2] = Verdict.NOT_MET
        notes.append("I2: 6 months non-operative treatment < 1 year required")
    elif deformity == "no_severity":
        v[2] = Verdict.INDETERMINATE
        notes.append("I2: no severity measure documented")
    elif deformity == "below_severity":
        v[2] = Verdict.NOT_MET
        notes.append("I2: Cobb 20 deg does not exceed 30")
    else:                                    # qualifying | boundary_nonop
        v[2] = Verdict.MET                   # 12 months satisfies "at least 1 year"

    # -- Indication 3: all four conditions ---------------------------------
    if a["pseudarthrosis"] == "absent":
        v[3] = Verdict.INDETERMINATE
        notes.append("I3: no revision-surgery workup documented")
    elif a["pseudarthrosis"] == "too_recent":
        v[3] = Verdict.NOT_MET
        notes.append("I3: 6 months since prior surgery < 1 year required")
    else:
        v[3] = Verdict.MET

    # -- Indication 4: SYMPTOMATIC compression -----------------------------
    if a["compression"] == "absent":
        v[4] = Verdict.INDETERMINATE
        notes.append("I4: no neural compression documented")
    elif a["compression"] == "incidental":
        v[4] = Verdict.NOT_MET
        notes.append("I4: compression documented as incidental/asymptomatic")
    else:
        v[4] = Verdict.MET

    # Coding is a SEPARATE gate from the clinical criteria: a diagnosis can be a
    # qualifying instability cause and still sit outside the policy's covered
    # ICD-10 set (see the note on _L37848_DX — this is where the oracle was wrong).
    coding = "clean" if code_is_covered else "error"
    return v, coding, "; ".join(notes)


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
# REAL-POLICY registry — kept SEPARATE from the synthetic one.
#
# Not merged, for two reasons that both matter:
#   1. Routing. A real case requests CPT 22612 against data/policies_real'
#      policy_index.json; a synthetic case requests it against data/policies'.
#      Mixing them in one dataset would mean one corpus cannot route both.
#   2. Reporting. The synthetic corpus is the CLEAN CONTROL. Conflating the two
#      would let a good result on synthetic policies hide a poor one on authentic
#      coverage language, which is exactly the comparison this arm exists to make.
#
# Generated into data/fhir_eval_real/ via scripts/generate_eval_cases.py --real.
# =============================================================================

REAL_POLICIES: dict[str, PolicySpec] = {
    "LCD-L37848": PolicySpec(
        policy_id="LCD-L37848", cpt="22612",
        service="Lumbar spinal fusion (arthrodesis, posterior/posterolateral)",
        tag="RFUS",
        # The 5 CPTs the paired billing article A56396 actually lists, and the
        # instability-cause diagnoses used by the axes below. Both extracted at
        # ingestion, not hand-typed.
        covered_icd10=["M43.16", "S32.010A", "C79.51"],
        # DISJUNCTIVE. This is the field the synthetic policies never needed.
        combine=combine_any_of,
        axes={
            # First value of each axis is the baseline. The baseline satisfies
            # indication 1 ONLY — every other indication is undocumented and
            # therefore INDETERMINATE. Under any-of that is still APPROVE, which is
            # the strong-OR short-circuit exercised on a real policy: a case the
            # synthetic corpus is structurally incapable of producing.
            "instability": ["present", "absent"],
            "dx": ["degenerative", "fracture", "tumor", "tumor_secondary", "unlisted"],
            "deformity": ["absent", "qualifying", "boundary_nonop", "short_nonop",
                          "below_severity", "no_severity", "no_functional"],
            "pseudarthrosis": ["absent", "qualifying", "too_recent"],
            "compression": ["absent", "symptomatic", "incidental"],
        },
        build=_build_l37848, oracle=_oracle_l37848),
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
    outcome, why = derive_outcome(verdicts, coding, combine=policy.combine)
    detail = f"{why}" + (f" — {reason}" if reason else "")
    return OracleResult(verdicts=verdicts, coding=coding, outcome=outcome, reason=detail)


def all_specs(registry: dict[str, PolicySpec] | None = None
              ) -> list[tuple[PolicySpec, CaseSpec]]:
    """Every (policy, spec) pair for a registry. Defaults to the SYNTHETIC policies;
    pass REAL_POLICIES for the authentic-CMS arm. The two are never merged — see the
    note on REAL_POLICIES."""
    out: list[tuple[PolicySpec, CaseSpec]] = []
    for policy in (registry or POLICIES).values():
        out.extend((policy, s) for s in enumerate_specs(policy))
    return out
