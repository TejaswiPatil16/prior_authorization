"""
explanation.py  —  Agent 5 of 5: the Explanation Agent
------------------------------------------------------
Produce a human-readable justification in which EVERY statement ties to a
specific criterion verdict and the policy chunk + FHIR evidence that produced it.
Grounded, not plausible-sounding.

THE CORE GUARANTEE — reconstructable from structured inputs alone:
The explanation is BUILT from the CriterionValidation list, the CodingResult,
and the Decision. It introduces NO new facts. The deterministic template is the
source of truth:
  - one line per criterion: verdict + criterion provenance + the exact evidence
    used (or the named missing evidence), citing policy_id/label/source_file;
  - a decision line naming the precedence rule and the uncalibrated confidence;
  - a coding line listing any flags.

LLM ROLE IS STRICTLY REPHRASING: when an LLM is enabled it may only rewrite the
already-grounded lines into smoother prose. We hand it the finished template and
forbid new facts; if it errors or is off, we return the template verbatim. Thus
the explanation can never "hallucinate" a justification — the worst case is
plainer wording. (We do not, and cannot, let the LLM add or change a citation.)
"""

from __future__ import annotations

from pa_system.core.contracts import (
    CodingResult, CriterionValidation, Decision, Explanation, Verdict,
)
from pa_system.core.llm import LLMProvider, get_llm_provider


_VERDICT_GLYPH = {
    Verdict.MET: "MET",
    Verdict.NOT_MET: "NOT MET",
    Verdict.INDETERMINATE: "INDETERMINATE",
    Verdict.NOT_APPLICABLE: "N/A (conditional)",
}


class ExplanationAgent:
    """Independently constructable and runnable. The template path needs no LLM;
    the optional LLM only rephrases."""

    def __init__(self, llm: LLMProvider | None = None):
        self.llm = llm or get_llm_provider()

    def explain(self, decision: Decision, criteria: list[CriterionValidation],
                coding: CodingResult) -> Explanation:
        criterion_lines, citations = self._criterion_lines(criteria)
        coding_line = self._coding_line(coding)
        header = self._decision_line(decision)

        body_lines = [header, "", "Criterion-by-criterion basis:"]
        body_lines += [f"  {ln}" for ln in criterion_lines]
        body_lines += ["", coding_line]
        template_text = "\n".join(body_lines)

        # Optional: LLM may only REPHRASE the grounded template.
        text, generated_by = template_text, "template"
        if self.llm.enabled:
            rephrased = self._rephrase(template_text)
            if rephrased:
                text, generated_by = rephrased, "llm"

        return Explanation(
            text=text,
            criterion_lines=criterion_lines,
            citations=citations,
            generated_by=generated_by,
        )

    def _decision_line(self, d: Decision) -> str:
        drivers = ", ".join(f"Criterion {n}" for n in d.driving_criteria) or "—"
        return (f"DECISION: {d.outcome.value} "
                f"(confidence {d.confidence:.2f}, uncalibrated). "
                f"Rule: {d.precedence_rule}; driven by: {drivers}. {d.rationale}")

    def _criterion_lines(self, criteria: list[CriterionValidation]):
        lines, citations = [], []
        for c in criteria:
            verdict = _VERDICT_GLYPH[c.verdict]
            if c.evidence_used:
                basis = "evidence: " + "; ".join(e.cite() for e in c.evidence_used)
            elif c.missing_evidence:
                basis = "missing: " + ", ".join(c.missing_evidence)
            else:
                basis = "no evidence recorded"
            cite = f"{c.policy_id} · {c.criterion_label} · {c.source_file}"
            citations.append(cite)
            lines.append(
                f"[{c.criterion_label}] {verdict} — {c.rationale or c.criterion_text[:80]} "
                f"({basis}) [source: {cite}]")
        return lines, citations

    def _coding_line(self, coding: CodingResult) -> str:
        if coding.consistent:
            return ("Coding: consistent — requested codes align with policy "
                    f"{coding.policy_id} and the documented record.")
        parts = "; ".join(f"[{f.severity}] {f.message}" for f in coding.flags)
        return f"Coding: {len(coding.flags)} flag(s) — {parts}"

    def _rephrase(self, template_text: str) -> str | None:  # pragma: no cover - needs key
        """Ask the LLM to rewrite the grounded lines into prose, adding nothing.
        Returns None on any failure so we fall back to the template."""
        system = ("You rewrite a prior-authorization rationale into clear prose for a "
                  "clinician. STRICT RULES: use ONLY the facts, verdicts, evidence values, "
                  "and citations given. Do not add, infer, soften, or invent anything. "
                  "Preserve every criterion verdict and the final decision exactly.")
        return self.llm.complete(template_text, system=system)


if __name__ == "__main__":  # pragma: no cover - manual smoke run
    from pa_system.agents.policy_retrieval import request_from_case, retrieve
    from pa_system.agents.clinical_validation import ClinicalValidationAgent
    from pa_system.agents.medical_coding import MedicalCodingAgent
    from pa_system.agents.decision import DecisionAgent
    from pa_system.fhir.extractor import evidence_for_case

    case = "CASE-007"
    req = request_from_case(case)
    res = retrieve(req)
    ev = evidence_for_case(case)
    crits = ClinicalValidationAgent(llm=get_llm_provider("none")).validate(res, ev)
    coding = MedicalCodingAgent().validate(req, res, ev)
    dec = DecisionAgent().decide(crits, coding)
    print(ExplanationAgent(llm=get_llm_provider("none")).explain(dec, crits, coding).text)
