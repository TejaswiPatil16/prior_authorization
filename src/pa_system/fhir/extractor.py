"""
extractor.py  —  FHIR bundle -> typed, queryable FhirEvidence
-------------------------------------------------------------
The EXTRACTION SEAM for the clinical side, mirroring loaders.py on the policy
side. Everything downstream (Clinical Validation, Medical Coding) reasons over
`FhirEvidence`, never over raw bundle JSON. Swapping the synthetic bundles for a
real FHIR server later changes ONLY this module.

WHY A DEDICATED, EXPLICIT EXTRACTOR (not ad-hoc dict-digging in each agent):
  - It is independently testable: given a bundle, assert exactly which typed
    EvidenceItems come out.
  - Missing/oddly-shaped fields are handled in ONE place and turned into absent
    evidence, so a downstream rule sees "no observation" (-> INDETERMINATE)
    rather than raising a KeyError deep inside an agent.

INPUT-SHAPE CONTRACT (what the synthetic bundles guarantee, and what a real
FHIR adapter must reproduce): a Bundle with `entry[].resource`, each resource a
FHIR resource dict. We read the fields we need defensively; unknown resource
types are ignored (recorded nowhere) rather than crashing.

NOTE (out of scope, MVP): we do NOT validate against the FHIR schema, resolve
references, or handle CodeableConcept.coding arrays with multiple systems beyond
the first. Real EHR integration (diss. 4.8) is explicitly out of scope.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from pa_system.core.config import settings
from pa_system.core.contracts import EvidenceItem, FhirEvidence


def _coerce_number(value: Any) -> Optional[float]:
    """Return a float if `value` is numeric or a numeric string, else None.
    The synthetic bundles sometimes carry a free-text finding inside
    valueQuantity.value (e.g. an MRI narrative) — that correctly yields None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _first_coding(resource: dict) -> dict:
    return (resource.get("code", {}) or {}).get("coding", [{}])[0] or {}


def _condition(resource: dict) -> EvidenceItem:
    coding = _first_coding(resource)
    return EvidenceItem(
        resource_type="Condition",
        label=coding.get("display") or "Condition",
        code=coding.get("code"),
        code_system=coding.get("system"),
        value=coding.get("display"),
        date=resource.get("onsetDateTime"),
        status=resource.get("clinicalStatus"),
    )


def _procedure(resource: dict) -> EvidenceItem:
    coding = _first_coding(resource)
    return EvidenceItem(
        resource_type="Procedure",
        label=coding.get("display") or "Procedure",
        code=coding.get("code"),
        code_system=coding.get("system"),
        value=coding.get("display"),
        date=resource.get("performedDateTime"),
        status=resource.get("status"),
    )


def _observation(resource: dict) -> EvidenceItem:
    # Observations are labelled by code.text in the synthetic corpus. The value
    # lives in valueQuantity (numeric with a unit) OR carries a free-text finding
    # in valueQuantity.value; we support both.
    label = (resource.get("code", {}) or {}).get("text") or "Observation"
    vq = resource.get("valueQuantity", {}) or {}
    raw_value = vq.get("value", resource.get("valueString"))
    return EvidenceItem(
        resource_type="Observation",
        label=label,
        value=None if raw_value is None else str(raw_value),
        numeric_value=_coerce_number(raw_value),
        unit=vq.get("unit"),
        date=resource.get("effectiveDateTime"),
        status=resource.get("status"),
    )


def _medication(resource: dict) -> EvidenceItem:
    text = (resource.get("medicationCodeableConcept", {}) or {}).get("text") or "Medication"
    return EvidenceItem(
        resource_type="MedicationRequest",
        label=text,
        value=text,
        status=resource.get("status"),
    )


def _encounter(resource: dict) -> EvidenceItem:
    # `class` is a reserved word; the synthetic bundles store it as a plain
    # string (e.g. "in-person"). Real FHIR uses a Coding — a real adapter would
    # normalise that here.
    enc_class = resource.get("class")
    if isinstance(enc_class, dict):
        enc_class = enc_class.get("code") or enc_class.get("display")
    return EvidenceItem(
        resource_type="Encounter",
        label="Encounter",
        value=enc_class,
        date=(resource.get("period", {}) or {}).get("start"),
        status=resource.get("status"),
    )


_DISPATCH = {
    "Condition": _condition,
    "Procedure": _procedure,
    "Observation": _observation,
    "MedicationRequest": _medication,
    "Encounter": _encounter,
}
_BUCKET = {
    "Condition": "conditions",
    "Procedure": "procedures",
    "Observation": "observations",
    "MedicationRequest": "medications",
    "Encounter": "encounters",
}


def extract_evidence(bundle: dict, case_id: str = "") -> FhirEvidence:
    """Turn a FHIR Bundle dict into typed, queryable FhirEvidence. Resource types
    we don't model (e.g. Patient) are ignored. Never raises on missing fields."""
    buckets: dict[str, list[EvidenceItem]] = {v: [] for v in _BUCKET.values()}
    for entry in bundle.get("entry", []) or []:
        resource = entry.get("resource", {}) or {}
        rtype = resource.get("resourceType")
        handler = _DISPATCH.get(rtype)
        if handler is None:
            continue
        buckets[_BUCKET[rtype]].append(handler(resource))
    return FhirEvidence(case_id=case_id, **buckets)


def load_bundle(case_id: str) -> dict:
    """Load a synthetic case bundle by id. Small helper so agents/tests don't
    each re-implement the path logic (mirrors request_from_case in Phase 2)."""
    fhir_dir = Path(settings.fhir_dir)
    cases = json.loads((fhir_dir / "cases_index.json").read_text(encoding="utf-8"))
    case = next(c for c in cases if c["case_id"] == case_id)
    return json.loads((fhir_dir / case["file"]).read_text(encoding="utf-8"))


def evidence_for_case(case_id: str) -> FhirEvidence:
    """Convenience: load + extract a synthetic case in one call."""
    return extract_evidence(load_bundle(case_id), case_id=case_id)
