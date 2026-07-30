"""
generate_fhir.py
----------------
Generates synthetic patient records in (simplified) FHIR R4 format.

WHAT IS FHIR? (for the data-science newcomer)
FHIR (Fast Healthcare Interoperability Resources) is the standard way health
systems represent clinical data as JSON. The unit of data is a "resource"
(Patient, Condition, Procedure, MedicationRequest, Observation, Encounter...).
A real record is a "Bundle": a JSON object whose "entry" array holds many
resources. We follow that structure here but keep only the fields our agents
actually read, so the JSON stays readable.

Each resource has:
  - "resourceType": the kind of resource (e.g. "Condition")
  - a small set of coded fields (system + code + display) describing the data

We intentionally craft three categories of patient so you can demo every path:
  - APPROVE cases: satisfy every coverage criterion
  - DENY cases:    clearly violate at least one required criterion
  - PEND cases:    missing the evidence needed to decide (indeterminate)

These map directly to the dissertation's three-way decision design (sec 2.4).

Output: writes one Bundle JSON per patient into ../data/fhir/
plus a cases_index.json describing each case + its expected outcome (ground
truth you will use later for evaluation: precision / recall / F1).
"""

import json
import os
from datetime import date, timedelta

TODAY = date(2026, 6, 1)


def iso(d):
    return d.isoformat()


def months_ago(n):
    return iso(TODAY - timedelta(days=30 * n))


def patient(pid, name, birth):
    return {"resourceType": "Patient", "id": pid, "name": name, "birthDate": birth}


def condition(code, display, onset):
    return {
        "resourceType": "Condition",
        "code": {"coding": [{"system": "ICD-10", "code": code, "display": display}]},
        "onsetDateTime": onset,
    }


def procedure(code, display, performed):
    return {
        "resourceType": "Procedure",
        "code": {"coding": [{"system": "CPT", "code": code, "display": display}]},
        "performedDateTime": performed,
        "status": "completed",
    }


def medication(name):
    return {
        "resourceType": "MedicationRequest",
        "medicationCodeableConcept": {"text": name},
        "status": "active",
    }


def observation(name, value, unit=None, eff=None):
    obs = {
        "resourceType": "Observation",
        "code": {"text": name},
        "valueQuantity": {"value": value, "unit": unit} if unit else {"value": value},
    }
    if eff:
        obs["effectiveDateTime"] = eff
    return obs


def encounter(kind, when):
    return {
        "resourceType": "Encounter",
        "class": kind,            # e.g. "in-person"
        "period": {"start": when},
        "status": "finished",
    }


def bundle(resources):
    return {
        "resourceType": "Bundle",
        "type": "collection",
        "entry": [{"resource": r} for r in resources],
    }


# ---------------------------------------------------------------------------
# CASE DEFINITIONS
# Each case targets one policy and is engineered for a known expected outcome.
# ---------------------------------------------------------------------------

CASES = []


def add_case(case_id, policy_id, requested_cpt, requested_display,
             expected, rationale, resources):
    CASES.append({
        "case_id": case_id,
        "policy_id": policy_id,
        "requested_service": {"cpt": requested_cpt, "display": requested_display},
        "expected_outcome": expected,
        "rationale": rationale,
        "bundle": bundle(resources),
    })


# ---- Policy 1: Lumbar Spinal Fusion (LCD-PA-001) ----

# APPROVE: meets all four criteria
add_case(
    "CASE-001", "LCD-PA-001", "22612", "Lumbar spinal fusion",
    "APPROVE",
    "Has spondylolisthesis confirmed by recent MRI, 7 months PT, chronic disabling pain, imaging correlates.",
    [
        patient("p001", "John Approve", "1968-03-12"),
        condition("M43.16", "Spondylolisthesis, lumbar region", months_ago(8)),
        procedure("97110", "Physical therapy exercises", months_ago(7)),
        observation("MRI lumbar spine", "spondylolisthesis L4-L5 correlating with symptoms",
                    eff=months_ago(2)),
        observation("Pain duration months", 9, "months"),
        observation("Conservative therapy duration months", 7, "months"),
        observation("Oswestry Disability Index", 58, "percent"),
        medication("Naproxen 500mg"),
    ],
)

# DENY: only 2 months of conservative therapy (Criterion 2 requires >= 6)
add_case(
    "CASE-002", "LCD-PA-001", "22612", "Lumbar spinal fusion",
    "DENY",
    "Diagnosis and pain present, but only 2 months of conservative therapy (criterion requires >= 6 months).",
    [
        patient("p002", "Jane Deny", "1975-07-22"),
        condition("M43.16", "Spondylolisthesis, lumbar region", months_ago(5)),
        procedure("97110", "Physical therapy exercises", months_ago(2)),
        observation("MRI lumbar spine", "spondylolisthesis correlating with symptoms",
                    eff=months_ago(1)),
        observation("Pain duration months", 4, "months"),
        observation("Conservative therapy duration months", 2, "months"),
        observation("Oswestry Disability Index", 50, "percent"),
    ],
)

# PEND: no documented conservative therapy duration at all -> indeterminate
add_case(
    "CASE-003", "LCD-PA-001", "22612", "Lumbar spinal fusion",
    "PEND",
    "Diagnosis and imaging present, but conservative therapy is not documented at all -> cannot determine criterion 2.",
    [
        patient("p003", "Sam Pend", "1970-11-02"),
        condition("M43.16", "Spondylolisthesis, lumbar region", months_ago(6)),
        observation("MRI lumbar spine", "spondylolisthesis L4-L5 correlating with symptoms",
                    eff=months_ago(2)),
        observation("Pain duration months", 5, "months"),
        # NOTE: no conservative-therapy observation, no PT procedure
    ],
)

# ---- Policy 2: Lumbar MRI (LCD-PA-002) ----

# APPROVE: neurological signs present (radiculopathy) -> red-flag path, criteria met
add_case(
    "CASE-004", "LCD-PA-002", "72148", "MRI lumbar spine without contrast",
    "APPROVE",
    "Documented radiculopathy with motor weakness satisfies criterion 1 directly.",
    [
        patient("p004", "Ravi Approve", "1982-01-19"),
        condition("M54.16", "Radiculopathy, lumbar region", months_ago(2)),
        observation("Neurological exam", "left L5 motor weakness 4/5, decreased sensation",
                    eff=months_ago(1)),
        observation("Pain duration weeks", 8, "weeks"),
    ],
)

# DENY: acute uncomplicated low back pain < 4 weeks, no neuro signs (exclusion)
add_case(
    "CASE-005", "LCD-PA-002", "72148", "MRI lumbar spine without contrast",
    "DENY",
    "Acute back pain of 2 weeks, no neurological findings or red flags -> excluded.",
    [
        patient("p005", "Mei Deny", "1990-05-30"),
        condition("M54.5", "Low back pain", months_ago(0)),
        observation("Neurological exam", "no focal deficit", eff=months_ago(0)),
        observation("Pain duration weeks", 2, "weeks"),
    ],
)

# ---- Policy 3: CGM device (NCD-PA-003) ----

# APPROVE: type 1 diabetes, insulin pump, frequent testing, recent visit
add_case(
    "CASE-006", "NCD-PA-003", "95250", "Continuous glucose monitoring setup",
    "APPROVE",
    "Type 1 diabetes on insulin pump, tests 5x/day, in-person visit 2 months ago. All criteria met.",
    [
        patient("p006", "Alex Approve", "1995-09-09"),
        condition("E10.9", "Type 1 diabetes mellitus", months_ago(40)),
        medication("Insulin pump therapy"),
        observation("Insulin injections per day", 4, "count"),
        observation("Fingerstick tests per day", 5, "count"),
        encounter("in-person", months_ago(2)),
    ],
)

# PEND: diabetes + insulin, but testing frequency not documented -> indeterminate
add_case(
    "CASE-007", "NCD-PA-003", "95250", "Continuous glucose monitoring setup",
    "PEND",
    "Type 2 diabetes on insulin, but glucose-testing frequency is undocumented -> criterion 3 indeterminate.",
    [
        patient("p007", "Priya Pend", "1988-12-15"),
        condition("E11.9", "Type 2 diabetes mellitus", months_ago(24)),
        medication("Insulin glargine"),
        observation("Insulin injections per day", 3, "count"),
        encounter("in-person", months_ago(3)),
        # NOTE: no fingerstick-frequency observation, no hypoglycemia history
    ],
)


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data", "fhir")
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    index = []
    for c in CASES:
        fname = f"{c['case_id']}.json"
        with open(os.path.join(out_dir, fname), "w", encoding="utf-8") as f:
            json.dump(c["bundle"], f, indent=2)
        index.append({
            "case_id": c["case_id"],
            "policy_id": c["policy_id"],
            "requested_service": c["requested_service"],
            "expected_outcome": c["expected_outcome"],
            "rationale": c["rationale"],
            "file": fname,
        })
        print(f"  wrote {fname}  (expected: {c['expected_outcome']})")

    with open(os.path.join(out_dir, "cases_index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)

    print(f"\nGenerated {len(CASES)} synthetic FHIR cases in {out_dir}")
    counts = {}
    for c in CASES:
        counts[c["expected_outcome"]] = counts.get(c["expected_outcome"], 0) + 1
    print("Outcome distribution:", counts)


if __name__ == "__main__":
    main()
