"""
Medical Coding tests — no index needed. We build a minimal RetrievalResult
(only governing_policy_id matters to this agent) so the coding logic is tested in
isolation from retrieval.
"""

from pa_system.agents.medical_coding import MedicalCodingAgent
from pa_system.core.contracts import PARequest, PolicyCandidate, RetrievalResult
from pa_system.fhir.extractor import evidence_for_case


def _retrieval(policy_id: str, request: PARequest) -> RetrievalResult:
    return RetrievalResult(
        request=request,
        candidate_policies=[PolicyCandidate(policy_id=policy_id, score=1.0, tier="cpt_exact")],
        routing_method="cpt_exact",
    )


def test_clean_coding_has_no_flags():
    req = PARequest(case_id="CASE-001", cpts=["22612"], requested_service="Lumbar spinal fusion",
                    icd10=["M43.16"], clinical_text="x")
    result = MedicalCodingAgent().validate(req, _retrieval("LCD-PA-001", req), evidence_for_case("CASE-001"))
    assert result.consistent and not result.flags


def test_diagnosis_not_in_covered_set_is_error_flag():
    """CASE-005: low back pain M54.5 is NOT in LCD-PA-002's covered ICD-10 set ->
    an `error` flag (a coding mismatch can independently deny)."""
    req = PARequest(case_id="CASE-005", cpts=["72148"], requested_service="MRI lumbar spine",
                    icd10=["M54.5"], clinical_text="x")
    result = MedicalCodingAgent().validate(req, _retrieval("LCD-PA-002", req), evidence_for_case("CASE-005"))
    assert result.has_error
    assert any(f.type == "icd_not_covered" for f in result.flags)


def test_requested_cpt_not_covered_is_error():
    req = PARequest(case_id="CASE-001", cpts=["99999"], requested_service="x",
                    icd10=["M43.16"], clinical_text="x")
    result = MedicalCodingAgent().validate(req, _retrieval("LCD-PA-001", req), evidence_for_case("CASE-001"))
    assert any(f.type == "cpt_not_covered" and f.severity == "error" for f in result.flags)


def test_request_diagnosis_absent_from_record_is_warning():
    """A code billed on the request but not documented as a Condition -> a
    `warning` (unconfirmable -> should PEND, not deny)."""
    req = PARequest(case_id="CASE-001", cpts=["22612"], requested_service="x",
                    icd10=["M43.16", "M99.9"], clinical_text="x")
    result = MedicalCodingAgent().validate(req, _retrieval("LCD-PA-001", req), evidence_for_case("CASE-001"))
    flags = [f for f in result.flags if f.type == "icd_not_in_record"]
    assert flags and flags[0].severity == "warning" and "M99.9" in flags[0].codes
