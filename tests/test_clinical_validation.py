"""
Clinical Validation tests.

The digitized criteria (criteria_rules) are tested DIRECTLY against extracted
evidence — no index needed — because they are the correctness core: this is
where MET / NOT_MET / INDETERMINATE is decided. The single most important
property of the whole system is asserted here: MISSING evidence -> INDETERMINATE
(never a false NOT_MET, never a guessed MET).

The agent-level test (needs retrieval) confirms the same verdicts flow through
with policy provenance attached.
"""

from datetime import date

import pytest

from pa_system.agents.clinical_validation import CORPUS_AS_OF as AS_OF
from pa_system.agents import criteria_rules
from pa_system.core.contracts import Verdict
from pa_system.fhir.extractor import evidence_for_case


def _run(policy_id, crit_no, case_id):
    rule = criteria_rules.get_rule(policy_id, crit_no)
    return rule(evidence_for_case(case_id), AS_OF)


# ---- LCD-PA-001 (lumbar fusion) ------------------------------------------

def test_c2_met_when_therapy_exceeds_threshold():
    out = _run("LCD-PA-001", 2, "CASE-001")   # 7 months >= 6
    assert out.verdict == Verdict.MET and out.method == "numeric"


def test_c2_not_met_when_therapy_below_threshold():
    out = _run("LCD-PA-001", 2, "CASE-002")   # 2 months < 6
    assert out.verdict == Verdict.NOT_MET


def test_c2_indeterminate_when_therapy_undocumented():
    """THE key property: CASE-003 documents no conservative therapy -> the
    criterion is INDETERMINATE, not a wrong NOT_MET or MET."""
    out = _run("LCD-PA-001", 2, "CASE-003")
    assert out.verdict == Verdict.INDETERMINATE
    assert out.certainty == 0.0
    assert out.missing_evidence  # names what was missing


def test_c1_recency_uses_injected_as_of_not_wall_clock():
    """Determinism: with a far-future as_of, the same imaging is 'older than 12
    months' -> NOT_MET. Proves the recency check is driven by the injected date,
    so tests never drift with the real clock."""
    ev = evidence_for_case("CASE-001")
    rule = criteria_rules.get_rule("LCD-PA-001", 1)
    assert rule(ev, AS_OF).verdict == Verdict.MET
    assert rule(ev, date(2030, 1, 1)).verdict == Verdict.NOT_MET


# ---- LCD-PA-002 (MRI) — the conditional criterion -------------------------

def test_c1_met_with_neuro_signs_and_not_met_without():
    assert _run("LCD-PA-002", 1, "CASE-004").verdict == Verdict.MET      # motor weakness
    assert _run("LCD-PA-002", 1, "CASE-005").verdict == Verdict.NOT_MET  # no focal deficit


def test_c2_not_applicable_for_neuro_presentation():
    """Conditional handling: the conservative-therapy precondition does not apply
    when qualifying neurological findings are present."""
    out = _run("LCD-PA-002", 2, "CASE-004")
    assert out.verdict == Verdict.NOT_APPLICABLE and out.method == "conditional"


# ---- NCD-PA-003 (CGM) -----------------------------------------------------

def test_c2_met_by_pump_or_injection_count():
    assert _run("NCD-PA-003", 2, "CASE-006").verdict == Verdict.MET   # insulin pump
    assert _run("NCD-PA-003", 2, "CASE-007").verdict == Verdict.MET   # 3 injections/day


def test_c3_indeterminate_when_testing_frequency_undocumented():
    """CASE-007: fingerstick frequency is not documented -> INDETERMINATE (this
    is the driver of its PEND), never a guessed verdict."""
    out = _run("NCD-PA-003", 3, "CASE-007")
    assert out.verdict == Verdict.INDETERMINATE
    assert out.missing_evidence


# ---- agent level: verdicts flow through WITH provenance --------------------

def test_agent_attaches_policy_provenance(built_index, none_llm):
    from pa_system.agents.clinical_validation import ClinicalValidationAgent
    from pa_system.agents.policy_retrieval import request_from_case, retrieve

    res = retrieve(request_from_case("CASE-003"))
    crits = ClinicalValidationAgent(llm=none_llm, as_of=AS_OF).validate(res, evidence_for_case("CASE-003"))
    assert crits, "expected criterion validations"
    for c in crits:
        assert c.policy_id and c.source_file and c.criterion_label  # provenance intact
    c2 = next(c for c in crits if c.criterion_no == 2)
    assert c2.verdict == Verdict.INDETERMINATE
