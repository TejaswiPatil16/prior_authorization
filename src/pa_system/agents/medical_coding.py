"""
medical_coding.py  —  Agent 3 of 5: the Medical Coding Agent
------------------------------------------------------------
Validate that the request's ICD-10 / CPT codes are (a) internally consistent
with the clinical picture in the FHIR bundle and (b) consistent with the codes
the governing policy actually covers. Each problem is emitted as a discrete,
typed CodingFlag — never a pass/fail blob.

WHY A SEPARATE AGENT (diss. 1.5, 2.3.3): a coding mismatch can INDEPENDENTLY
cause a denial, regardless of whether the clinical criteria are met (e.g. the
requested procedure code isn't on the policy, or the billed diagnosis isn't in
the record). Isolating it keeps that failure mode visible and citable instead of
buried inside clinical reasoning.

Checks (each -> a typed flag with a severity):
  cpt_not_covered   (error)   requested CPT is not in the policy's covered CPTs.
  icd_not_in_record (warning) a diagnosis code on the REQUEST is not documented
                              as a Condition in the bundle — unverifiable, PEND.
  icd_not_covered   (error)   NO documented diagnosis falls in the policy's
                              covered ICD-10 set — a coverage mismatch.
Severity contract: `error` = a definite mismatch that can independently deny;
`warning` = something unconfirmable that should PEND. The Decision Agent applies
these; this agent only detects and reports.

Deterministic and LLM-free by design: code equality is not a judgement call.
"""

from __future__ import annotations

from pa_system.core.contracts import (
    CodingFlag,
    CodingResult,
    FhirEvidence,
    PARequest,
    RetrievalResult,
)
from pa_system.core.policy_index import codes_for_policies
from pa_system.fhir.extractor import evidence_for_case


class MedicalCodingAgent:
    """Independently constructable and runnable. No LLM, no hidden state."""

    def validate(self, request: PARequest, retrieval: RetrievalResult,
                 evidence: FhirEvidence) -> CodingResult:
        # Assess coverage against EVERY candidate policy, not just the top one.
        # contracts.PolicyCandidate states explicitly that we never assume exactly
        # one policy governs a request, but this agent used to read only
        # `governing_policy_id` — so on a cpt_multi routing decision it silently
        # judged the request against whichever policy sorted first and could flag a
        # code that a different candidate plainly covers. A code covered by ANY
        # candidate is covered; that is both the correct reading of the contract and
        # the conservative direction (it cannot invent a denial).
        #
        # No behaviour change on the current corpus: hybrid routing resolves to
        # cpt_exact with a single candidate, so the union equals that policy's codes.
        candidate_ids = [c.policy_id for c in retrieval.candidate_policies]
        policy_id = retrieval.governing_policy_id
        policy_cpts, covered_icd10, per_policy = codes_for_policies(candidate_ids)
        scope = (f"policy {policy_id}" if len(candidate_ids) <= 1
                 else f"candidate policies {', '.join(candidate_ids)}")
        flags: list[CodingFlag] = []

        # (a) requested CPT must be covered by the policy.
        for cpt in request.cpts:
            if policy_cpts and cpt not in policy_cpts:
                flags.append(CodingFlag(
                    type="cpt_not_covered", severity="error", codes=[cpt], policy_id=policy_id,
                    message=(f"Requested CPT {cpt} is not among the covered procedure "
                             f"codes of {scope} ({', '.join(policy_cpts)}).")))

        # (b) each diagnosis code on the REQUEST must be documented in the record.
        documented = {c.code for c in evidence.conditions if c.code}
        for icd in request.icd10:
            if icd not in documented:
                flags.append(CodingFlag(
                    type="icd_not_in_record", severity="warning", codes=[icd], policy_id=policy_id,
                    message=(f"Request diagnosis {icd} is not documented as a Condition in the "
                             f"bundle — cannot confirm the coded diagnosis.")))

        # (c) at least one DOCUMENTED diagnosis must fall in the policy's covered set.
        #
        # ABSENCE AND MISMATCH ARE DIFFERENT FAILURES and must not collapse into
        # one flag. `not any(...)` over an EMPTY set is trivially True, so an
        # earlier version raised `icd_not_covered` (error -> DENY) for a bundle
        # with no Condition at all. That denied a request for missing paperwork
        # instead of asking for it — the wrong direction clinically, and the
        # opposite of this project's PEND-is-first-class design.
        #
        # Found by the generated evaluation set: all 21 of its disagreements with
        # the independent oracle were this single case (axis dx='absent').
        if covered_icd10:
            documented_list = sorted(documented)
            if not documented:
                flags.append(CodingFlag(
                    type="icd_not_documented", severity="warning",
                    codes=[], policy_id=policy_id,
                    message=(f"No diagnosis is documented as a Condition in the bundle, so "
                             f"coverage against {scope} cannot be confirmed "
                             f"(expected one of {', '.join(covered_icd10)}).")))
            elif not any(code in covered_icd10 for code in documented):
                flags.append(CodingFlag(
                    type="icd_not_covered", severity="error",
                    codes=documented_list, policy_id=policy_id,
                    message=(f"No documented diagnosis ({', '.join(documented_list)}) "
                             f"is in the covered ICD-10 set of {scope} "
                             f"({', '.join(covered_icd10)}).")))

        return CodingResult(
            policy_id=policy_id,
            policy_ids=candidate_ids,
            requested_cpts=list(request.cpts),
            request_icd10=list(request.icd10),
            policy_cpts=policy_cpts,
            policy_covered_icd10=covered_icd10,
            flags=flags,
        )


def code_case(case_id: str, request: PARequest, retrieval: RetrievalResult) -> CodingResult:
    """Convenience for tests / standalone runs on a synthetic case."""
    return MedicalCodingAgent().validate(request, retrieval, evidence_for_case(case_id))


if __name__ == "__main__":  # pragma: no cover - manual smoke run
    from pa_system.agents.policy_retrieval import request_from_case, retrieve

    for case in ("CASE-001", "CASE-005"):
        req = request_from_case(case)
        result = MedicalCodingAgent().validate(req, retrieve(req), evidence_for_case(case))
        print(f"{case} coding consistent={result.consistent} "
              f"(errors={result.has_error}, warnings={result.has_warning})")
        for f in result.flags:
            print(f"    [{f.severity}] {f.type}: {f.message}")
