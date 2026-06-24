"""
generate_policies.py
---------------------
Generates synthetic CMS-style coverage policies (LCD/NCD-like) as plain-text
documents. These imitate the *structure* of real CMS Local/National Coverage
Determinations described in the dissertation: long, conditional, rule-based
text where coverage depends on a combination of criteria being satisfied.

We deliberately write each policy with an explicit "Coverage Criteria" section
containing numbered, self-contained criteria. This matters because the Policy
Retrieval Agent later relies on *semantic chunking* where each chunk should hold
one coherent criterion (see dissertation sections 2.3.1 and 4.2).

NOTE: This is 100% synthetic. No real CMS text is reproduced. The codes used
(ICD-10 / CPT) are real code *formats* with illustrative descriptions so the
downstream coding agent has something realistic to match against.

Output: writes one .txt file per policy into ../data/policies/
"""

import os
import json

POLICIES = [
    {
        "policy_id": "LCD-PA-001",
        "title": "Lumbar Spinal Fusion Surgery",
        "service": "Lumbar spinal fusion",
        "cpt_codes": ["22612", "22630", "22633"],
        "covered_icd10": ["M48.06", "M43.16", "M51.16"],
        "body": """LOCAL COVERAGE DETERMINATION (SYNTHETIC)
Policy ID: LCD-PA-001
Title: Lumbar Spinal Fusion Surgery
Applicable Procedure Codes (CPT): 22612, 22630, 22633

DESCRIPTION
Lumbar spinal fusion is a surgical procedure in which two or more vertebrae in
the lower spine are permanently joined. Because the procedure carries
significant risk and cost, coverage is limited to cases where conservative
management has failed and specific clinical indications are documented.

INDICATIONS AND LIMITATIONS OF COVERAGE
Lumbar spinal fusion is considered medically necessary only when ALL of the
applicable coverage criteria below are met.

COVERAGE CRITERIA
Criterion 1: The patient must have a documented diagnosis of spondylolisthesis,
spinal stenosis, or degenerative disc disease confirmed by advanced imaging
such as MRI or CT within the preceding 12 months.

Criterion 2: The patient must have completed at least 6 months of conservative
therapy, including physical therapy and pharmacologic management, without
adequate improvement in symptoms. The duration and nature of conservative
therapy must be documented in the medical record.

Criterion 3: The patient must report persistent and disabling back or leg pain
of at least 3 months duration that significantly limits activities of daily
living, as documented by a validated functional assessment.

Criterion 4: Imaging findings must correlate with the patient's reported
symptoms and clinical examination. Fusion is not covered where imaging
abnormalities are incidental and do not correlate with symptoms.

EXCLUSIONS
Coverage is denied when the procedure is requested solely for axial back pain
without radiographic instability, or where active infection or malignancy at
the surgical site is present.

DOCUMENTATION REQUIREMENTS
The submitted record must contain imaging reports, a documented timeline of
conservative therapy, and a functional assessment supporting medical necessity.
"""
    },
    {
        "policy_id": "LCD-PA-002",
        "title": "Magnetic Resonance Imaging (MRI) of the Lumbar Spine",
        "service": "Lumbar spine MRI",
        "cpt_codes": ["72148", "72149", "72158"],
        "covered_icd10": ["M54.16", "M51.16", "G55"],
        "body": """LOCAL COVERAGE DETERMINATION (SYNTHETIC)
Policy ID: LCD-PA-002
Title: Magnetic Resonance Imaging (MRI) of the Lumbar Spine
Applicable Procedure Codes (CPT): 72148, 72149, 72158

DESCRIPTION
MRI of the lumbar spine is a non-invasive imaging study used to evaluate the
soft tissues, nerves, and discs of the lower spine. Prior authorization is
required to ensure imaging is used appropriately rather than as a first-line
test for uncomplicated low back pain.

INDICATIONS AND LIMITATIONS OF COVERAGE
Lumbar spine MRI is considered medically necessary when ALL applicable coverage
criteria below are satisfied.

COVERAGE CRITERIA
Criterion 1: The patient must present with low back pain accompanied by
neurological signs or symptoms, such as radiculopathy, motor weakness, or
sensory deficit, OR exhibit red-flag features such as suspected malignancy,
infection, or cauda equina syndrome.

Criterion 2: For non-red-flag presentations, the patient must have undergone at
least 4 weeks of conservative therapy without improvement before MRI is
authorized.

Criterion 3: The clinical record must document the specific neurological
findings or red-flag indicators that justify advanced imaging.

EXCLUSIONS
MRI is not covered as an initial study for acute, uncomplicated low back pain of
less than 4 weeks duration in the absence of red-flag features.

DOCUMENTATION REQUIREMENTS
The record must document the neurological examination findings and, where
applicable, the duration and outcome of conservative therapy.
"""
    },
    {
        "policy_id": "NCD-PA-003",
        "title": "Continuous Glucose Monitoring (CGM) Device",
        "service": "Continuous glucose monitor",
        "cpt_codes": ["95249", "95250", "95251"],
        "covered_icd10": ["E10.9", "E11.9", "E11.65"],
        "body": """NATIONAL COVERAGE DETERMINATION (SYNTHETIC)
Policy ID: NCD-PA-003
Title: Continuous Glucose Monitoring (CGM) Device
Applicable Procedure Codes (CPT): 95249, 95250, 95251

DESCRIPTION
A continuous glucose monitor (CGM) is a device that tracks glucose levels
throughout the day. Coverage is provided for patients with diabetes who meet
specific management and monitoring criteria.

INDICATIONS AND LIMITATIONS OF COVERAGE
A CGM device is considered medically necessary when ALL applicable coverage
criteria below are satisfied.

COVERAGE CRITERIA
Criterion 1: The patient must have a confirmed diagnosis of type 1 or type 2
diabetes mellitus documented in the medical record.

Criterion 2: The patient must be on an intensive insulin regimen, defined as
three or more insulin injections per day or use of an insulin pump.

Criterion 3: The patient must require frequent blood glucose self-testing,
documented as four or more fingerstick tests per day, OR have a history of
problematic hypoglycemia.

Criterion 4: The patient must have had an in-person evaluation by the treating
practitioner within the 6 months prior to the request.

EXCLUSIONS
Coverage is denied for patients managed by diet and oral agents alone without an
intensive insulin regimen, unless problematic hypoglycemia is documented.

DOCUMENTATION REQUIREMENTS
The record must document the diabetes diagnosis, the insulin regimen, the
frequency of glucose testing, and the date of the most recent in-person
evaluation.
"""
    },
]


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data", "policies")
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    index = []
    for p in POLICIES:
        fname = f"{p['policy_id']}.txt"
        fpath = os.path.join(out_dir, fname)
        with open(fpath, "w", encoding="utf-8") as f:
            f.write(p["body"].strip() + "\n")
        index.append({
            "policy_id": p["policy_id"],
            "title": p["title"],
            "service": p["service"],
            "cpt_codes": p["cpt_codes"],
            "covered_icd10": p["covered_icd10"],
            "file": fname,
        })
        print(f"  wrote {fname}")

    # A small index file so other scripts know what policies exist
    with open(os.path.join(out_dir, "policy_index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)

    print(f"\nGenerated {len(POLICIES)} synthetic policies in {out_dir}")


if __name__ == "__main__":
    main()
