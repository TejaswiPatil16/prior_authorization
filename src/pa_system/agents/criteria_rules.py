"""
criteria_rules.py  —  digitized coverage criteria (the grounding bridge)
------------------------------------------------------------------------
Each coverage criterion in a policy is FREE TEXT ("...at least 6 months of
conservative therapy..."). To judge it deterministically we need a machine-
evaluable predicate over the FHIR evidence. This module IS that digitization:
one small, auditable rule per (policy_id, criterion_no), whose thresholds and
code sets are transcribed directly from the policy chunk text.

WHY THIS IS GROUNDED, NOT HARD-CODED ANSWERS:
  - A rule maps to a specific criterion (by number) and encodes ONLY what that
    criterion's text says (the "6 months", the "type 1 or 2 diabetes" code set).
    It never encodes a per-case answer; it reads the FHIR bundle and applies the
    stated threshold. Feed it different evidence and the verdict changes.
  - Missing evidence -> INDETERMINATE, always. A rule never guesses.
  - Where a criterion turns on FREE-TEXT interpretation (e.g. "imaging findings
    must correlate with symptoms"), the rule does a conservative keyword check
    and, if that is inconclusive, sets `needs_llm` with a precise question. The
    Clinical Validation Agent then either asks the (optional) LLM to interpret
    the grounded finding text, or — LLM off — leaves it INDETERMINATE.

WHY IT LIVES IN ITS OWN MODULE (not inside the agent): the agent is a thin
orchestrator (retrieve criteria -> run rule -> attach provenance); the domain
knowledge is here, testable in isolation, and the seam where real CMS criteria
would be digitized. Rule THRESHOLDS are the only policy-specific constants in
the system.

NOTE (out of scope / future phase): in a real system this digitization is
authored and validated by clinical staff (or LLM-drafted then human-reviewed),
and versioned alongside the policy. Nested conditional logic ("if A unless B")
is handled here only for the one conditional criterion we actually have
(LCD-PA-002 C2); a general conditional-logic engine is a later phase — the
Phase-2 retriever already FLAGS such policies.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import date, datetime
from typing import Optional

from pydantic import BaseModel, Field

from pa_system.core.contracts import EvidenceItem, FhirEvidence, Verdict

# Certainty weights per evidence type. Deliberately coarse and UNCALIBRATED:
# a numeric/coded match is a hard fact (1.0); a free-text keyword match is a
# softer read (0.75); a conditional waiver is high but not certain (0.9).
C_NUMERIC = 1.0
C_CODED = 1.0
C_TEXT = 0.75
C_CONDITIONAL = 0.9


class RuleOutcome(BaseModel):
    """What a criterion rule returns. The agent enriches this with policy
    provenance to build a CriterionValidation. Kept separate from the contract
    so rules stay decoupled from retrieval."""

    verdict: Verdict
    method: str                         # "numeric" | "coded" | "text" | "conditional"
    certainty: float
    evidence_used: list[EvidenceItem] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    rationale: str = ""
    needs_llm: bool = False             # free-text interpretation could help
    llm_question: Optional[str] = None


# --- small constructors for the recurring verdict shapes -------------------

def _indeterminate(missing: list[str], why: str, needs_llm: bool = False,
                   question: str | None = None, method: str = "none") -> RuleOutcome:
    """An INDETERMINATE outcome, tagged with the KIND of check that could not be
    completed.

    `method` was previously hardcoded to "numeric" here, which mislabelled EVERY
    indeterminate verdict regardless of origin — a free-text criterion whose
    narrative was silent got recorded as having been decided numerically. `method`
    is an audit field and a reportable statistic ("what share of verdicts rested on
    hard numeric evidence?"), so a wrong value corrupts both the explanation line
    and any method breakdown in the results chapter. Default is now "none": no
    check completed, which is the truthful fallback.
    """
    return RuleOutcome(
        verdict=Verdict.INDETERMINATE, method=method, certainty=0.0,
        missing_evidence=missing, rationale=why,
        needs_llm=needs_llm, llm_question=question)


def _met(method: str, certainty: float, evidence: list[EvidenceItem], why: str) -> RuleOutcome:
    return RuleOutcome(verdict=Verdict.MET, method=method, certainty=certainty,
                       evidence_used=evidence, rationale=why)


def _not_met(method: str, certainty: float, evidence: list[EvidenceItem], why: str) -> RuleOutcome:
    return RuleOutcome(verdict=Verdict.NOT_MET, method=method, certainty=certainty,
                       evidence_used=evidence, rationale=why)


# --- date helpers (deterministic; `as_of` is injected, never date.today() here) ---

def _parse_date(s: str | None) -> Optional[date]:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "")).date()
    except ValueError:
        try:
            return datetime.strptime(s[:10], "%Y-%m-%d").date()
        except ValueError:
            return None


def _within_months(d: Optional[date], months: int, as_of: date) -> Optional[bool]:
    """True if `d` is within the trailing `months` of `as_of`; False if older;
    None if the date is missing, unparseable, or IN THE FUTURE (-> the caller
    treats None as INDETERMINATE).

    A future-dated clinical event used to return True ("still counts as recent").
    That was wrong in the unsafe direction: an imaging study dated after the
    request date is a data-quality defect, and silently accepting it as recent
    means a record could satisfy a recency requirement with an impossible date. The
    correct response is to decline to judge and let the case PEND for human review.

    No case in either corpus relies on the old behaviour — every generated and
    hand-authored date is at or before CORPUS_AS_OF — so this tightens the rule
    without changing any existing label.
    """
    if d is None:
        return None
    if d > as_of:
        return None  # impossible date: refuse to judge rather than accept it
    elapsed = (as_of.year - d.year) * 12 + (as_of.month - d.month) - (1 if as_of.day < d.day else 0)
    return elapsed <= months


# ===========================================================================
# LCD-PA-001 — Lumbar Spinal Fusion
# ===========================================================================

def _lcd001_c1(ev: FhirEvidence, as_of: date) -> RuleOutcome:
    """C1: qualifying spinal diagnosis (spondylolisthesis / stenosis / DDD)
    CONFIRMED by advanced imaging (MRI/CT) within the preceding 12 months."""
    dx = ev.conditions_matching(
        code_prefixes=["M43", "M48", "M51"],
        keywords=["spondylolisthesis", "stenosis", "degenerative disc"])
    img = ev.find_observation("mri") or ev.find_observation("ct")
    missing = []
    if not dx:
        missing.append("qualifying spinal diagnosis (spondylolisthesis/stenosis/DDD)")
    if not img:
        missing.append("advanced imaging (MRI/CT) report")
    if missing:
        return _indeterminate(missing, "diagnosis and/or confirming imaging not documented",
                              method="coded")
    recent = _within_months(_parse_date(img.date), 12, as_of)
    if recent is None:
        return _indeterminate(["imaging date"], "imaging present but undated — recency unverifiable",
                              method="coded")
    used = [dx[0], img]
    if recent:
        return _met("coded", C_CODED, used,
                    "qualifying diagnosis confirmed by imaging within 12 months")
    return _not_met("coded", C_CODED, used, "confirming imaging older than 12 months")


def _lcd001_c2(ev: FhirEvidence, as_of: date) -> RuleOutcome:
    """C2: >= 6 months of conservative therapy documented."""
    obs = ev.find_observation("conservative therapy")
    if obs is None or obs.numeric_value is None:
        return _indeterminate(
            ["conservative therapy duration (months)"],
            "conservative therapy duration not documented — cannot determine",
            method="numeric")
    if obs.numeric_value >= 6:
        return _met("numeric", C_NUMERIC, [obs],
                    f"conservative therapy {obs.numeric_value:g} months >= 6")
    return _not_met("numeric", C_NUMERIC, [obs],
                    f"conservative therapy {obs.numeric_value:g} months < 6 required")


def _lcd001_c3(ev: FhirEvidence, as_of: date) -> RuleOutcome:
    """C3: persistent disabling pain >= 3 months, documented by a validated
    functional assessment (e.g. Oswestry Disability Index)."""
    pain = ev.find_observation("pain", "month")
    fa = (ev.find_observation("oswestry") or ev.find_observation("disability index")
          or ev.find_observation("functional"))
    missing = []
    if pain is None or pain.numeric_value is None:
        missing.append("pain duration (months)")
    if fa is None:
        missing.append("validated functional assessment")
    if missing:
        return _indeterminate(missing, "pain duration and/or functional assessment not documented",
                              method="numeric")
    if pain.numeric_value >= 3:
        return _met("numeric", C_NUMERIC, [pain, fa],
                    f"disabling pain {pain.numeric_value:g} months >= 3, functional assessment present")
    return _not_met("numeric", C_NUMERIC, [pain, fa],
                    f"pain duration {pain.numeric_value:g} months < 3 required")


def _lcd001_c4(ev: FhirEvidence, as_of: date) -> RuleOutcome:
    """C4: imaging findings must CORRELATE with symptoms (free-text finding)."""
    img = ev.find_observation("mri") or ev.find_observation("ct") or ev.find_observation("imaging")
    if img is None or not img.value:
        return _indeterminate(["imaging findings narrative"],
                              "no imaging narrative to assess symptom correlation",
                              method="text")
    text = img.value.lower()
    if "incidental" in text or "no correlat" in text or "does not correlate" in text:
        return _not_met("text", C_TEXT, [img], "imaging findings incidental / not correlated with symptoms")
    if "correlat" in text:
        return _met("text", C_TEXT, [img], "imaging findings documented as correlating with symptoms")
    # Inconclusive free text: this is exactly where an optional LLM can help.
    return _indeterminate(
        [], "imaging narrative does not state symptom correlation explicitly",
        method="text", needs_llm=True,
        question=(f"Do these imaging findings correlate with the patient's symptoms? "
                  f"Findings: '{img.value}'. Answer MET, NOT_MET, or INDETERMINATE."))


# ===========================================================================
# LCD-PA-002 — Lumbar Spine MRI
# ===========================================================================

def _neuro_positive(ev: FhirEvidence) -> tuple[bool, list[EvidenceItem]]:
    """Shared helper: does the record show qualifying neurological signs or
    red-flag features? Both C1 and the C2 conditional read this the same way, so
    the logic lives in one place. Returns (positive, evidence_used)."""
    dx = ev.conditions_matching(code_prefixes=["M54.1", "G55"], keywords=["radiculopathy"])
    exam = ev.find_observation("neuro")
    used: list[EvidenceItem] = list(dx)
    positive = bool(dx)
    if exam and exam.value:
        used.append(exam)
        t = exam.value.lower()
        pos = re.search(r"weakness|radiculopath|decreased sensation|sensory (loss|deficit)|"
                        r"cauda equina|malignan|infection", t)
        neg = re.search(r"no (focal )?deficit|no focal|normal|unremarkable|without deficit|none", t)
        if pos and not neg:
            positive = True
    return positive, used


def _lcd002_c1(ev: FhirEvidence, as_of: date) -> RuleOutcome:
    """C1: low back pain WITH neurological signs (radiculopathy / motor weakness /
    sensory deficit) OR red-flag features (malignancy / infection / cauda equina)."""
    exam = ev.find_observation("neuro")
    dx = ev.conditions_matching(code_prefixes=["M54.1", "G55"], keywords=["radiculopathy"])
    if exam is None and not dx:
        return _indeterminate(["neurological examination findings"],
                              "no neurological examination or qualifying diagnosis documented",
                              method="text")
    positive, used = _neuro_positive(ev)
    if positive:
        return _met("coded" if dx else "text", C_CODED if dx else C_TEXT, used,
                    "qualifying neurological signs or red-flag features present")
    return _not_met("text", C_TEXT, used,
                    "no neurological signs or red-flag features documented")


def _lcd002_c2(ev: FhirEvidence, as_of: date) -> RuleOutcome:
    """C2: '*For non-red-flag presentations*, >= 4 weeks of conservative therapy'.
    This criterion is CONDITIONAL: when qualifying neurological/red-flag findings
    are present (C1's fast path), the conservative-therapy precondition does not
    apply -> NOT_APPLICABLE. This is the one nested conditional in the corpus."""
    positive, used = _neuro_positive(ev)
    if positive:
        return RuleOutcome(
            verdict=Verdict.NOT_APPLICABLE, method="conditional", certainty=C_CONDITIONAL,
            evidence_used=used,
            rationale=("conservative-therapy precondition applies only to non-red-flag "
                       "presentations; qualifying neurological/red-flag findings are present"))
    ct = ev.find_observation("conservative therapy")
    if ct is None or ct.numeric_value is None:
        return _indeterminate(["conservative therapy duration (weeks)"],
                              "non-red-flag presentation but conservative therapy not documented",
                              method="numeric")
    if ct.numeric_value >= 4:
        return _met("numeric", C_NUMERIC, [ct], f"conservative therapy {ct.numeric_value:g} weeks >= 4")
    return _not_met("numeric", C_NUMERIC, [ct], f"conservative therapy {ct.numeric_value:g} weeks < 4 required")


def _lcd002_c3(ev: FhirEvidence, as_of: date) -> RuleOutcome:
    """C3 (documentation): the record must document the specific neurological
    findings or red-flag indicators. Satisfied when a neurological examination is
    on file (its content is what C1 judges)."""
    exam = ev.find_observation("neuro")
    if exam is None or not exam.value:
        return _indeterminate(["neurological examination documentation"],
                              "no documented neurological examination in the record",
                              method="text")
    return _met("text", C_TEXT, [exam], "neurological examination findings are documented")


# ===========================================================================
# NCD-PA-003 — Continuous Glucose Monitoring
# ===========================================================================

def _ncd003_c1(ev: FhirEvidence, as_of: date) -> RuleOutcome:
    """C1: confirmed diagnosis of type 1 or type 2 diabetes mellitus."""
    dx = ev.conditions_matching(code_prefixes=["E10", "E11"], keywords=["diabetes"])
    if not dx:
        return _indeterminate(["diabetes diagnosis (type 1 or 2)"],
                              "no diabetes diagnosis documented", method="coded")
    return _met("coded", C_CODED, [dx[0]], f"diabetes diagnosis documented ({dx[0].code})")


def _ncd003_c2(ev: FhirEvidence, as_of: date) -> RuleOutcome:
    """C2: intensive insulin regimen = >= 3 injections/day OR an insulin pump."""
    pump = ev.medications_matching(["insulin pump", "pump"])
    if pump:
        return _met("coded", C_CODED, [pump[0]], "on insulin pump therapy")
    inj = ev.find_observation("insulin", "injection")
    if inj is None or inj.numeric_value is None:
        return _indeterminate(["insulin regimen (injections/day or pump)"],
                              "insulin regimen not documented", method="numeric")
    if inj.numeric_value >= 3:
        return _met("numeric", C_NUMERIC, [inj], f"{inj.numeric_value:g} insulin injections/day >= 3")
    return _not_met("numeric", C_NUMERIC, [inj],
                    f"{inj.numeric_value:g} injections/day < 3 and no pump — not intensive")


def _ncd003_c3(ev: FhirEvidence, as_of: date) -> RuleOutcome:
    """C3: frequent self-testing = >= 4 fingersticks/day OR a history of
    problematic hypoglycemia."""
    hypo = (ev.conditions_matching(keywords=["hypoglycemia"]) or
            ([ev.find_observation("hypoglycemia")] if ev.find_observation("hypoglycemia") else []))
    if hypo:
        return _met("text", C_TEXT, [hypo[0]], "history of problematic hypoglycemia documented")
    fs = ev.find_observation("fingerstick")
    if fs is None or fs.numeric_value is None:
        return _indeterminate(
            ["glucose self-testing frequency (fingersticks/day) or hypoglycemia history"],
            "glucose-testing frequency not documented and no hypoglycemia history",
            method="numeric")
    if fs.numeric_value >= 4:
        return _met("numeric", C_NUMERIC, [fs], f"{fs.numeric_value:g} fingerstick tests/day >= 4")
    return _not_met("numeric", C_NUMERIC, [fs],
                    f"{fs.numeric_value:g} fingersticks/day < 4 and no hypoglycemia history")


def _ncd003_c4(ev: FhirEvidence, as_of: date) -> RuleOutcome:
    """C4: in-person evaluation by the treating practitioner within the 6 months
    prior to the request."""
    encounters = ev.encounters_matching(class_contains="person")
    if not encounters:
        return _indeterminate(["in-person evaluation within 6 months"],
                              "no in-person evaluation documented", method="numeric")
    # Most recent dated in-person encounter.
    dated = [(e, _parse_date(e.date)) for e in encounters]
    dated = [(e, d) for e, d in dated if d is not None]
    if not dated:
        return _indeterminate(["in-person evaluation date"],
                              "in-person evaluation present but undated — recency unverifiable",
                              method="numeric")
    enc, d = max(dated, key=lambda pair: pair[1])
    if _within_months(d, 6, as_of):
        return _met("numeric", C_NUMERIC, [enc], f"in-person evaluation on {d.isoformat()} within 6 months")
    return _not_met("numeric", C_NUMERIC, [enc], f"most recent in-person evaluation {d.isoformat()} > 6 months ago")


# Registry: (policy_id, criterion_no) -> rule. This is the digitized criteria
# table — the only place policy thresholds live.
# ===========================================================================
# REAL CMS POLICY — LCD L37848, Lumbar Spinal Fusion (Palmetto GBA)
# ---------------------------------------------------------------------------
# Digitised from data/policies_real/raw/L37848.pdf (retrieved 2026-07-30,
# rev. eff. 2023-01-01), not from memory. Every threshold below appears verbatim
# in the source; the quote is given above the rule that encodes it.
#
# WHAT MAKES THESE DIFFERENT FROM THE SYNTHETIC RULES
# The synthetic criteria were written to be machine-checkable, so each maps to one
# measurement. Real indications do not: each of these four is an ALTERNATIVE route
# to coverage (see policy_logic.POLICY_LOGIC["LCD-L37848"] — the policy says "A
# patient must have at least 1 of the following"), and each carries its own
# internal and/or structure that the rule must evaluate as a unit.
#
# That internal logic lives HERE rather than in the criterion tree because the
# chunker keeps a criterion's sub-items inside its chunk — splitting them into
# separate retrievable criteria would destroy the one-criterion-per-chunk property
# the retrieval design depends on. So: the tree combines criteria, a rule evaluates
# one criterion including its sub-structure.
#
# HONESTY: real indications lean on clinical judgement that structured FHIR fields
# do not capture ("symptomatic", "clear radiographic evidence"). Where a rule
# cannot decide from coded/numeric evidence it returns INDETERMINATE and PENDs for
# human review rather than guessing — the same contract as the synthetic rules, and
# it fires far more often here. That rate is a finding, not a defect.
# ===========================================================================

# The nine causes L37848 lists under indication 1, with the ICD-10 chapters that
# encode them. Transcribed from: "instability due to any 1 of the following:
# a. Congenital deformities, b. Trauma, c. Fractures, d. Chronic degenerative
# conditions, e. Tumor, f. Infection, g. Erosive conditions, h. Space-occupying
# lesions, or i. Iatrogenic causes".
_L37848_INSTABILITY_CAUSES = {
    "congenital": (["Q76", "Q67"], ["congenital"]),
    "trauma": (["S32", "S33"], ["trauma", "traumatic"]),
    "fracture": (["S22", "S32", "M48.5", "M80"], ["fracture"]),
    "degenerative": (["M43", "M47", "M51"], ["degenerative", "spondylolisthesis",
                                             "spondylosis"]),
    "tumor": (["C41", "C79", "D16"], ["tumor", "tumour", "neoplasm", "metasta"]),
    "infection": (["M46", "M49"], ["infection", "osteomyelitis", "discitis"]),
    "erosive": (["M45", "M46.9"], ["erosive"]),
    "space_occupying": (["D32", "D33"], ["space-occupying", "lesion"]),
    "iatrogenic": (["M96"], ["iatrogenic", "post-surgical", "postsurgical"]),
}


def _l37848_c1(ev: FhirEvidence, as_of: date) -> RuleOutcome:
    """Indication 1: "Radiographic or clinical evidence of instability due to any 1
    of the following" (nine causes, a-i).

    TWO parts, both required: evidence OF instability, and a qualifying CAUSE. The
    causes are disjunctive among themselves — this is the "any 1 of" nested inside
    the criterion, evaluated here rather than by the criterion tree.
    """
    instability = (ev.find_observation("instability")
                   or ev.find_observation("flexion", "extension")
                   or ev.find_observation("translation"))
    matched: list[str] = []
    used: list[EvidenceItem] = []
    for cause, (prefixes, keywords) in _L37848_INSTABILITY_CAUSES.items():
        hits = ev.conditions_matching(code_prefixes=prefixes, keywords=keywords)
        if hits:
            matched.append(cause)
            used.append(hits[0])

    if instability is None:
        return _indeterminate(
            ["radiographic or clinical evidence of spinal instability"],
            "no instability finding documented", method="text")
    used.insert(0, instability)
    if not matched:
        return _not_met("coded", C_CODED, used,
                        "instability documented but no qualifying cause among the nine "
                        "listed (congenital/trauma/fracture/degenerative/tumor/"
                        "infection/erosive/space-occupying/iatrogenic)")
    return _met("coded", C_CODED, used,
                f"instability documented with qualifying cause(s): {', '.join(matched)}")


def _l37848_c2(ev: FhirEvidence, as_of: date) -> RuleOutcome:
    """Indication 2: "Symptomatic spinal deformity (in the absence of instability or
    neural compression) which meets the following criteria:
        Both of the first 2 criteria must be met:
          a. Functional limitation in daily activities due to back pain ... and
          b. Nonresponse to at least 1 year of non-operative treatment
        Any 1 of these 3 criteria must be met:
          c. Sagittal or coronal imbalance by at least 5 cm ...
          d. Progression of deformity by at least 10 degrees, or
          e. Scoliotic curvature of greater than 30 degrees"

    An all_of over (a AND b) combined with an any_of over (c OR d OR e) — the
    mixed-operator nesting that flat criterion evaluation cannot express.
    """
    functional = ev.find_observation("functional limitation")
    nonop = ev.find_observation("non-operative treatment") or ev.find_observation(
        "nonoperative treatment")
    imbalance = ev.find_observation("imbalance")
    progression = ev.find_observation("deformity progression")
    curvature = ev.find_observation("cobb") or ev.find_observation("scoliotic curvature")

    missing: list[str] = []
    if functional is None:
        missing.append("functional limitation in daily activities")
    if nonop is None or nonop.numeric_value is None:
        missing.append("duration of non-operative treatment (months)")
    if missing:
        return _indeterminate(missing, "deformity indication: mandatory sub-criteria "
                                       "(a, b) not documented", method="numeric")

    used = [functional, nonop]
    # "at least 1 year" -> 12 months.
    if nonop.numeric_value < 12:
        return _not_met("numeric", C_NUMERIC, used,
                        f"non-operative treatment {nonop.numeric_value:g} months < 12 "
                        f"('at least 1 year') required")

    # Any 1 of c/d/e. Thresholds verbatim: >= 5 cm, >= 10 degrees, > 30 degrees.
    severity: list[str] = []
    if imbalance is not None and imbalance.numeric_value is not None:
        used.append(imbalance)
        if imbalance.numeric_value >= 5:
            severity.append(f"imbalance {imbalance.numeric_value:g} cm >= 5")
    if progression is not None and progression.numeric_value is not None:
        used.append(progression)
        if progression.numeric_value >= 10:
            severity.append(f"progression {progression.numeric_value:g} deg >= 10")
    if curvature is not None and curvature.numeric_value is not None:
        used.append(curvature)
        if curvature.numeric_value > 30:
            severity.append(f"curvature {curvature.numeric_value:g} deg > 30")

    documented = [o for o in (imbalance, progression, curvature)
                  if o is not None and o.numeric_value is not None]
    if severity:
        return _met("numeric", C_NUMERIC, used,
                    "functional limitation + >= 1 year non-operative treatment, with "
                    + "; ".join(severity))
    if not documented:
        return _indeterminate(
            ["sagittal/coronal imbalance (cm), deformity progression (degrees), or "
             "scoliotic curvature (degrees)"],
            "deformity indication: none of the three severity measures documented",
            method="numeric")
    return _not_met("numeric", C_NUMERIC, used,
                    "no severity measure reaches its threshold (imbalance >= 5 cm, "
                    "progression >= 10 deg, or curvature > 30 deg)")


def _l37848_c3(ev: FhirEvidence, as_of: date) -> RuleOutcome:
    """Indication 3: "Revision surgery for pseudarthrosis following an initial spine
    surgery if the following conditions are all met.
        a. The patient had a period of reduced pain initially following surgery and
        b. The time since the prior surgery has been at least 1 year and
        c. There is clear radiographic evidence of pseudarthrosis and
        d. The patient has exhausted available conservative treatment measures"

    All four required — an internal all_of.
    """
    reduced_pain = ev.find_observation("post-operative pain reduction") or \
        ev.find_observation("postoperative pain reduction")
    since_surgery = ev.find_observation("months since prior spine surgery") or \
        ev.find_observation("since prior surgery")
    pseudarthrosis = (ev.find_observation("pseudarthrosis")
                      or (ev.conditions_matching(keywords=["pseudarthrosis"]) or [None])[0])
    conservative = ev.find_observation("conservative treatment")

    missing: list[str] = []
    if reduced_pain is None:
        missing.append("period of reduced pain following the initial surgery")
    if since_surgery is None or since_surgery.numeric_value is None:
        missing.append("time since prior spine surgery (months)")
    if pseudarthrosis is None:
        missing.append("radiographic evidence of pseudarthrosis")
    if conservative is None:
        missing.append("record of conservative treatment measures tried")
    if missing:
        return _indeterminate(missing, "pseudarthrosis revision: required conditions "
                                       "not all documented", method="numeric")

    used = [reduced_pain, since_surgery, pseudarthrosis, conservative]
    if since_surgery.numeric_value < 12:
        return _not_met("numeric", C_NUMERIC, used,
                        f"{since_surgery.numeric_value:g} months since prior surgery "
                        f"< 12 ('at least 1 year') required")
    return _met("numeric", C_NUMERIC, used,
                "reduced-pain interval, >= 1 year since prior surgery, radiographic "
                "pseudarthrosis, and conservative measures exhausted")


def _l37848_c4(ev: FhirEvidence, as_of: date) -> RuleOutcome:
    """Indication 4: "Symptomatic compression of neural elements for which disc
    excision is necessary for decompression." """
    compression = (ev.find_observation("neural compression")
                   or ev.find_observation("nerve root compression")
                   or (ev.conditions_matching(
                       code_prefixes=["M48.06", "M51.1", "G55"],
                       keywords=["compression", "stenosis", "radiculopathy"]) or [None])[0])
    if compression is None:
        return _indeterminate(["symptomatic compression of neural elements"],
                              "no neural compression documented", method="coded")
    text = (compression.value or compression.label or "").lower()
    # "Symptomatic" is load-bearing: the policy does not cover incidental findings.
    if "asymptomatic" in text or "incidental" in text:
        return _not_met("text", C_TEXT, [compression],
                        "neural compression documented as asymptomatic/incidental; the "
                        "indication requires SYMPTOMATIC compression")
    return _met("coded", C_CODED, [compression],
                "symptomatic compression of neural elements documented")


RuleFn = Callable[[FhirEvidence, date], RuleOutcome]

RULES: dict[tuple[str, int], RuleFn] = {
    ("LCD-PA-001", 1): _lcd001_c1,
    ("LCD-PA-001", 2): _lcd001_c2,
    ("LCD-PA-001", 3): _lcd001_c3,
    ("LCD-PA-001", 4): _lcd001_c4,
    ("LCD-PA-002", 1): _lcd002_c1,
    ("LCD-PA-002", 2): _lcd002_c2,
    ("LCD-PA-002", 3): _lcd002_c3,
    # --- REAL CMS: LCD L37848, Lumbar Spinal Fusion ---
    # Four ALTERNATIVE indications. The registry is keyed by (policy_id,
    # criterion_no), which is safe here because L37848's numbering is unique —
    # unlike L33822 and NCD 220.2, whose subsections restart at 1 and would collide
    # in this dict exactly as they collided in the verdict map (see
    # core/criteria_logic.collapse_duplicate_numbers). Those two are deliberately
    # NOT registered until sub-policy scoping exists.
    ("LCD-L37848", 1): _l37848_c1,
    ("LCD-L37848", 2): _l37848_c2,
    ("LCD-L37848", 3): _l37848_c3,
    ("LCD-L37848", 4): _l37848_c4,

    ("NCD-PA-003", 1): _ncd003_c1,
    ("NCD-PA-003", 2): _ncd003_c2,
    ("NCD-PA-003", 3): _ncd003_c3,
    ("NCD-PA-003", 4): _ncd003_c4,
}


def get_rule(policy_id: str, criterion_no: Optional[int]) -> Optional[RuleFn]:
    """Return the digitized rule for a criterion, or None if this criterion has
    not been digitized (the agent then tries the LLM path, else INDETERMINATE)."""
    if criterion_no is None:
        return None
    return RULES.get((policy_id, criterion_no))
