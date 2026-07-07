"""
FHIR extractor tests — no index/model needed (pure JSON parsing).
Assert that bundles become typed, queryable evidence, that numeric vs free-text
observation values are separated, and that MISSING evidence is simply absent
(the downstream rules turn absence into INDETERMINATE, never a crash).
"""

from pa_system.fhir.extractor import evidence_for_case


def test_extracts_typed_evidence_case001():
    ev = evidence_for_case("CASE-001")
    # Conditions carry ICD-10 code + display.
    assert any(c.code == "M43.16" for c in ev.conditions)
    # Numeric observation parsed into numeric_value with unit.
    ct = ev.find_observation("conservative therapy")
    assert ct is not None and ct.numeric_value == 7.0 and ct.unit == "months"
    # Free-text finding stays a string with numeric_value None (not a false 0).
    mri = ev.find_observation("mri")
    assert mri is not None and mri.numeric_value is None
    assert "correlat" in (mri.value or "").lower()
    # Medication + procedure extracted.
    assert ev.medications_matching(["naproxen"])
    assert any(p.code == "97110" for p in ev.procedures)


def test_missing_evidence_is_absent_not_error_case003():
    ev = evidence_for_case("CASE-003")
    # CASE-003 documents no conservative therapy at all -> the observation is
    # simply not there (this is what drives INDETERMINATE downstream).
    assert ev.find_observation("conservative therapy") is None


def test_encounter_class_and_date_case006():
    ev = evidence_for_case("CASE-006")
    enc = ev.encounters_matching(class_contains="person")
    assert len(enc) == 1
    assert enc[0].date == "2026-04-02"
