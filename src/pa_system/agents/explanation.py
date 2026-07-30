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
forbid new facts; if it errors or is off, we return the template verbatim.

...AND THAT RESTRICTION IS ENFORCED, NOT REQUESTED. Earlier versions of this file
told the model "do not add, infer, soften, or invent anything" and then returned
whatever came back — meaning the single point where a fabrication could enter the
system's output was protected by a polite instruction. Every rephrase is now
checked by agents/explanation_guard.py and discarded unless it provably adds
nothing (no new numbers, no altered verdict, no dropped criterion, no invented
citation). The worst case is therefore plainer wording, and a rejected rephrase
records WHY in Explanation.guard_violations rather than disappearing quietly.
"""

from __future__ import annotations

import logging

from pa_system.agents import explanation_guard as guard
from pa_system.core.contracts import (
    CodingResult,
    CriterionValidation,
    Decision,
    Explanation,
    Verdict,
)
from pa_system.core.llm import LLMProvider, get_llm_provider

log = logging.getLogger("pa_system.agents.explanation")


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

        # Optional: LLM may only REPHRASE the grounded template — and the result
        # is MECHANICALLY VERIFIED before it is accepted. A rephrase that adds a
        # number, flips a verdict, drops a criterion, or invents a citation is
        # discarded in favour of the template. The instruction in the system
        # prompt is not trusted; it is checked.
        text, generated_by = template_text, "template"
        attempted, violations = False, []
        if self.llm.enabled:
            attempted = True
            rephrased = self._rephrase(template_text)
            if rephrased:
                result = guard.verify(template_text, rephrased, decision.outcome.value)
                if result.ok:
                    text, generated_by = rephrased, "llm"
                else:
                    violations = result.violations
                    log.warning("discarded LLM rephrase (%d violation(s)): %s",
                                len(violations), "; ".join(violations))

        return Explanation(
            text=text,
            criterion_lines=criterion_lines,
            citations=citations,
            generated_by=generated_by,
            rephrase_attempted=attempted,
            guard_violations=violations,
        )

    def _decision_line(self, d: Decision) -> str:
        drivers = ", ".join(f"Criterion {n}" for n in d.driving_criteria) or "—"
        return (f"DECISION: {d.outcome.value} "
                f"(confidence {d.evidence_completeness:.2f}, uncalibrated). "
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

    def _rephrase(self, template_text: str) -> str | None:
        """Ask the LLM to rewrite the grounded lines into prose, adding nothing.
        Returns None on any failure so we fall back to the template.

        (The `pragma: no cover - needs key` that used to sit here is gone: this
        path is exercised by tests/test_explanation_guard.py through a scripted
        fake provider, so excluding it from coverage would now hide tested code —
        and it was precisely the "untestable without a key" framing that let this
        path go unverified for so long.)"""
        system = ("You rewrite a prior-authorization rationale into clear prose for a "
                  "clinician. STRICT RULES: use ONLY the facts, verdicts, evidence values, "
                  "and citations given. Do not add, infer, soften, or invent anything. "
                  "Preserve every criterion verdict and the final decision exactly.")
        return self.llm.complete(template_text, system=system)


if __name__ == "__main__":  # pragma: no cover - manual smoke run
    from pa_system.agents.clinical_validation import ClinicalValidationAgent
    from pa_system.agents.decision import DecisionAgent
    from pa_system.agents.medical_coding import MedicalCodingAgent
    from pa_system.agents.policy_retrieval import request_from_case, retrieve
    from pa_system.fhir.extractor import evidence_for_case

    case = "CASE-007"
    req = request_from_case(case)
    res = retrieve(req)
    ev = evidence_for_case(case)
    crits = ClinicalValidationAgent(llm=get_llm_provider("none")).validate(res, ev)
    coding = MedicalCodingAgent().validate(req, res, ev)
    dec = DecisionAgent().decide(crits, coding)
    print(ExplanationAgent(llm=get_llm_provider("none")).explain(dec, crits, coding).text)
