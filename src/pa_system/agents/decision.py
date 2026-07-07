"""
decision.py  —  Agent 4 of 5: the Decision Agent
-------------------------------------------------
Aggregate the per-criterion validations + coding result into APPROVE / DENY /
PEND, with an explicitly-defined confidence score. The aggregation is RULE-BASED
and AUDITABLE — never a free-form LLM verdict — so we can always name the exact
rule that produced the outcome.

PRECEDENCE LADDER (checked top to bottom; the first match fires and is recorded
in Decision.precedence_rule). DENY > PEND > APPROVE:

  1. Any REQUIRED criterion NOT_MET            -> DENY
     A hard coverage requirement is failed; other unknowns cannot rescue it.
  2. Any coding `error` flag                   -> DENY
     A coding mismatch independently defeats coverage (diss. 1.5, 2.3.3).
  3. Any REQUIRED criterion INDETERMINATE, or
     any coding `warning` flag                 -> PEND
     Genuine missing/unconfirmable evidence. PEND is the CORRECT outcome here —
     forcing it into APPROVE/DENY would be the design failure the project exists
     to avoid.
  4. Otherwise (all required MET, coding clean) -> APPROVE

NOT_APPLICABLE criteria are excluded from the required set (a conditional
criterion that doesn't fire cannot block or drive an outcome).

CONFIDENCE (uncalibrated heuristic — `Decision.calibrated = False`):
    confidence = mean(certainty over REQUIRED criteria)   [x 0.9 if coding warnings]
where each criterion's certainty is 0.0 when INDETERMINATE and 0.75-1.0 when
determined (numeric/coded evidence scores higher than free-text). So a decision
resting on indeterminate criteria scores LOW, and one resting on soft free-text
matches scores below one resting on hard numeric evidence. This is a transparent
proxy for "how much of the decision is grounded in determinate evidence" — NOT a
probability. Calibration against outcomes is a later phase; we do not fake it.

NOTE (out of scope / flagged): policy EXCLUSION provisions retrieved in Phase 2
are NOT yet evaluated as independent DENY triggers here — in the synthetic corpus
each exclusion restates a criterion, so a NOT_MET criterion already covers it. A
general exclusion + nested-conditional engine is a later phase (the retriever
already flags policies with conditional logic).
"""

from __future__ import annotations

from pa_system.core.contracts import (
    CodingResult, CriterionValidation, Decision, Outcome, Verdict,
)


class DecisionAgent:
    """Independently constructable and runnable. Pure function of its inputs;
    no LLM, no hidden state — the decision is fully reproducible."""

    def decide(self, criteria: list[CriterionValidation], coding: CodingResult) -> Decision:
        required = [c for c in criteria if c.required]
        not_met = [c for c in required if c.verdict == Verdict.NOT_MET]
        indeterminate = [c for c in required if c.verdict == Verdict.INDETERMINATE]
        coding_errors = [f for f in coding.flags if f.severity == "error"]
        coding_warnings = [f for f in coding.flags if f.severity == "warning"]

        confidence, basis = self._confidence(required, bool(coding_warnings))

        # --- precedence ladder ---
        if not_met:
            return Decision(
                outcome=Outcome.DENY, confidence=confidence, confidence_basis=basis,
                precedence_rule="required_criterion_not_met",
                driving_criteria=[c.criterion_no for c in not_met if c.criterion_no is not None],
                rationale=self._deny_rationale(not_met, coding_errors))
        if coding_errors:
            return Decision(
                outcome=Outcome.DENY, confidence=confidence, confidence_basis=basis,
                precedence_rule="coding_error",
                driving_criteria=[],
                rationale="Coding mismatch independently defeats coverage: "
                          + "; ".join(f.message for f in coding_errors))
        if indeterminate or coding_warnings:
            drivers = [c.criterion_no for c in indeterminate if c.criterion_no is not None]
            return Decision(
                outcome=Outcome.PEND, confidence=confidence, confidence_basis=basis,
                precedence_rule="indeterminate_evidence",
                driving_criteria=drivers,
                rationale=self._pend_rationale(indeterminate, coding_warnings))
        return Decision(
            outcome=Outcome.APPROVE, confidence=confidence, confidence_basis=basis,
            precedence_rule="all_required_met",
            driving_criteria=[c.criterion_no for c in required if c.criterion_no is not None],
            rationale="All required criteria are MET and coding is consistent with the policy.")

    # -- confidence heuristic (explicit, uncalibrated) --

    @staticmethod
    def _confidence(required: list[CriterionValidation], coding_warnings: bool) -> tuple[float, str]:
        if not required:
            return 0.0, "no required criteria to evaluate"
        mean_certainty = sum(c.certainty for c in required) / len(required)
        penalty = 0.9 if coding_warnings else 1.0
        value = round(mean_certainty * penalty, 2)
        basis = (f"mean per-criterion certainty over {len(required)} required criteria "
                 f"= {mean_certainty:.2f}"
                 + ("; x0.9 for unconfirmed coding" if coding_warnings else "")
                 + " (uncalibrated)")
        return value, basis

    @staticmethod
    def _deny_rationale(not_met, coding_errors) -> str:
        parts = [f"{c.criterion_label} NOT_MET ({c.rationale})" for c in not_met]
        if coding_errors:
            parts.append("coding: " + "; ".join(f.message for f in coding_errors))
        return "Denied because " + "; ".join(parts) + "."

    @staticmethod
    def _pend_rationale(indeterminate, coding_warnings) -> str:
        parts = [f"{c.criterion_label} INDETERMINATE ({c.rationale})" for c in indeterminate]
        parts += [f"coding: {f.message}" for f in coding_warnings]
        return ("Pended because evidence is missing or unconfirmable: "
                + "; ".join(parts)
                + ". PEND is correct here — the evidence does not support APPROVE or DENY.")


if __name__ == "__main__":  # pragma: no cover - manual smoke run
    from pa_system.agents.policy_retrieval import request_from_case, retrieve
    from pa_system.agents.clinical_validation import ClinicalValidationAgent
    from pa_system.agents.medical_coding import MedicalCodingAgent
    from pa_system.core.llm import get_llm_provider
    from pa_system.fhir.extractor import evidence_for_case

    for case in ("CASE-001", "CASE-002", "CASE-003"):
        req = request_from_case(case)
        res = retrieve(req)
        ev = evidence_for_case(case)
        crits = ClinicalValidationAgent(llm=get_llm_provider("none")).validate(res, ev)
        coding = MedicalCodingAgent().validate(req, res, ev)
        d = DecisionAgent().decide(crits, coding)
        print(f"{case}: {d.outcome.value:8} conf={d.confidence:.2f} "
              f"rule={d.precedence_rule} drivers={d.driving_criteria}")
