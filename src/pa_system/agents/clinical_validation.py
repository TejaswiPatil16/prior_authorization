"""
clinical_validation.py  —  Agent 2 of 5: the Clinical Validation Agent
----------------------------------------------------------------------
For EACH criterion surfaced by the Policy Retrieval Agent, extract the relevant
structured FHIR evidence and classify the criterion MET / NOT_MET /
INDETERMINATE (or NOT_APPLICABLE for a conditional criterion that doesn't fire).

This agent is a THIN ORCHESTRATOR, exactly like policy_retrieval.py:
  1. Extract typed evidence from the FHIR bundle (fhir.extractor).
  2. For each retrieved criterion chunk, run its digitized rule
     (agents.criteria_rules) — RULES FIRST, always.
  3. Attach the policy chunk's provenance to produce a CriterionValidation.

THE RULE / LLM BOUNDARY IS EXPLICIT:
  - The deterministic rule ALWAYS runs first and owns numeric/coded criteria.
  - Only when a rule returns `needs_llm=True` (a genuinely free-text judgement,
    e.g. "do these imaging findings correlate with symptoms?") AND an LLM is
    enabled do we ask the LLM to interpret the ALREADY-GROUNDED finding text.
    The LLM chooses among MET / NOT_MET / INDETERMINATE over evidence we hand
    it; it cannot introduce facts and cannot override a numeric rule.
  - LLM off (LLM_PROVIDER=none) -> the criterion stays INDETERMINATE. Never a
    guess. This keeps the whole pipeline deterministic and free for tests.

It makes NO decision — aggregating to APPROVE/DENY/PEND is the Decision Agent's
job. Keeping that boundary clean is what makes each agent independently testable.
"""

from __future__ import annotations

from datetime import date

from pa_system.agents import criteria_rules
from pa_system.core.contracts import (
    CriterionValidation,
    FhirEvidence,
    PolicyChunk,
    RetrievalResult,
    Verdict,
)
from pa_system.core.llm import LLMProvider, get_llm_provider
from pa_system.fhir.extractor import evidence_for_case

# Reference "now" for temporal criteria (recency windows). Pinned to the
# synthetic corpus's present so results are REPRODUCIBLE regardless of when the
# suite runs; a real system would use the actual request date. Callers may
# override via `as_of`.
CORPUS_AS_OF = date(2026, 7, 8)

_LLM_VERDICTS = {"MET": Verdict.MET, "NOT_MET": Verdict.NOT_MET,
                 "INDETERMINATE": Verdict.INDETERMINATE}


class ClinicalValidationAgent:
    """Independently constructable and runnable. Inject an LLMProvider (defaults
    to config); pass `provider='none'`-backed adapter for deterministic runs."""

    def __init__(self, llm: LLMProvider | None = None, as_of: date | None = None):
        self.llm = llm or get_llm_provider()
        self.as_of = as_of or CORPUS_AS_OF

    def validate(self, retrieval: RetrievalResult, evidence: FhirEvidence
                 ) -> list[CriterionValidation]:
        """Judge every retrieved criterion against the FHIR evidence."""
        results: list[CriterionValidation] = []
        # applicable_criteria is the COMPLETENESS set from Phase 2: every
        # criterion of every candidate policy, as discrete chunks.
        for chunk in retrieval.applicable_criteria:
            if chunk.section != "criterion":
                continue
            results.append(self._validate_one(chunk, evidence))
        # Stable order: by policy then criterion number.
        results.sort(key=lambda c: (c.policy_id, c.criterion_no if c.criterion_no is not None else 999))
        return results

    def _validate_one(self, chunk: PolicyChunk, evidence: FhirEvidence) -> CriterionValidation:
        rule = criteria_rules.get_rule(chunk.policy_id, chunk.criterion_no)
        if rule is None:
            outcome = self._llm_or_indeterminate(chunk, evidence)
        else:
            outcome = rule(evidence, self.as_of)
            if outcome.needs_llm:
                # Rule deferred a free-text judgement — try the (optional) LLM.
                outcome = self._resolve_with_llm(chunk, outcome, evidence)
        return CriterionValidation(
            policy_id=chunk.policy_id,
            criterion_no=chunk.criterion_no,
            criterion_label=chunk.label(),
            criterion_text=chunk.text,
            source_file=chunk.source_file,
            verdict=outcome.verdict,
            method=outcome.method,
            certainty=outcome.certainty,
            evidence_used=outcome.evidence_used,
            missing_evidence=outcome.missing_evidence,
            rationale=outcome.rationale,
            required=outcome.verdict != Verdict.NOT_APPLICABLE,
        )

    # -- LLM assist paths (only reached when a rule defers AND llm.enabled) --

    def _resolve_with_llm(self, chunk, outcome, evidence):
        if not self.llm.enabled or not outcome.llm_question:
            return outcome  # stays INDETERMINATE — deterministic fallback
        verdict = self._ask_llm(chunk.text, outcome.llm_question)
        if verdict is None:
            return outcome
        outcome.verdict = verdict
        outcome.method = "llm"
        outcome.certainty = 0.6  # LLM interpretation: lowest certainty band, uncalibrated
        outcome.rationale = f"LLM interpretation of free-text finding: {outcome.llm_question}"
        outcome.needs_llm = False
        return outcome

    def _llm_or_indeterminate(self, chunk, evidence):
        """No digitized rule for this criterion. Try the LLM over grounded
        evidence; if off, return INDETERMINATE with a clear note (never guess)."""
        from pa_system.agents.criteria_rules import RuleOutcome
        note = "no digitized rule for this criterion"
        if not self.llm.enabled:
            return RuleOutcome(
                verdict=Verdict.INDETERMINATE, method="none", certainty=0.0,
                missing_evidence=["digitized rule or LLM interpretation"],
                rationale=f"{note}; LLM disabled — left indeterminate")
        question = ("Given ONLY the evidence below, is this criterion MET, NOT_MET, or "
                    "INDETERMINATE? Do not assume unstated facts.")
        verdict = self._ask_llm(chunk.text, question, evidence=evidence)
        if verdict is None:
            return RuleOutcome(
                verdict=Verdict.INDETERMINATE, method="none", certainty=0.0,
                missing_evidence=["digitized rule or LLM interpretation"],
                rationale=f"{note}; LLM unavailable")
        return RuleOutcome(verdict=verdict, method="llm", certainty=0.6,
                           rationale=f"{note}; resolved by LLM over grounded evidence")

    def _ask_llm(self, criterion_text: str, question: str,
                 evidence: FhirEvidence | None = None) -> Verdict | None:
        """Ask the LLM for a single grounded label. Returns None on any failure
        or unparseable answer, so the caller degrades to INDETERMINATE."""
        ev_block = ""
        if evidence is not None:
            items = (evidence.conditions + evidence.observations +
                     evidence.medications + evidence.procedures + evidence.encounters)
            ev_block = "\n".join(f"- {i.cite()}" for i in items)
        system = ("You are a clinical coverage-criteria checker. Decide ONLY from the "
                  "evidence given. If the evidence does not establish the criterion, "
                  "answer INDETERMINATE. Reply with a single word: MET, NOT_MET, or "
                  "INDETERMINATE.")
        prompt = f"Criterion:\n{criterion_text}\n\nEvidence:\n{ev_block or '(none provided)'}\n\n{question}"
        raw = self.llm.complete(prompt, system=system)
        if not raw:
            return None
        token = raw.strip().upper().split()[0].strip(".:,")
        return _LLM_VERDICTS.get(token)


def validate_case(case_id: str, retrieval: RetrievalResult,
                  llm: LLMProvider | None = None, as_of: date | None = None
                  ) -> list[CriterionValidation]:
    """Convenience for tests / standalone runs: extract evidence for a synthetic
    case and validate its retrieved criteria."""
    evidence = evidence_for_case(case_id)
    return ClinicalValidationAgent(llm=llm, as_of=as_of).validate(retrieval, evidence)


if __name__ == "__main__":  # pragma: no cover - manual smoke run
    # Independently runnable: retrieve for one case, then validate. Rules-only.
    from pa_system.agents.policy_retrieval import request_from_case, retrieve
    from pa_system.core.llm import get_llm_provider

    case = "CASE-003"
    res = retrieve(request_from_case(case))
    agent = ClinicalValidationAgent(llm=get_llm_provider("none"))
    for cv in agent.validate(res, evidence_for_case(case)):
        ev = "; ".join(e.cite() for e in cv.evidence_used) or "(none)"
        print(f"{case} {cv.criterion_label}: {cv.verdict.value:14} [{cv.method}] {cv.rationale}")
        print(f"        evidence: {ev}")
        if cv.missing_evidence:
            print(f"        missing:  {', '.join(cv.missing_evidence)}")
