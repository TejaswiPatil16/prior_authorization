"""
decision.py  —  Agent 4 of 5: the Decision Agent
-------------------------------------------------
Aggregate the per-criterion validations + coding result into APPROVE / DENY /
PEND, with an explicitly-defined confidence score. The aggregation is RULE-BASED
and AUDITABLE — never a free-form LLM verdict — so we can always name the exact
rule that produced the outcome.

TWO STAGES, deliberately separated:

  STAGE 1 — COVERAGE STRUCTURE (core/criteria_logic.py)
    Combine the per-criterion verdicts using the policy's declared criterion tree
    (all_of / any_of, possibly nested) under Kleene three-valued logic, yielding
    ONE verdict for the policy. A conjunctive policy — every policy in the
    synthetic corpus — declares nothing and falls back to `all_of` over all its
    criteria, which reproduces the original flat behaviour exactly.

    This stage exists because authentic CMS policies are often DISJUNCTIVE. Real
    LCD L37848 requires "at least one of" four indications; evaluating that
    conjunctively DENIES patients the policy actually covers. See the extended
    note in core/criteria_logic.py.

  STAGE 2 — PRECEDENCE LADDER (below)
    Turn that policy verdict, plus the coding flags, into the three-way outcome.

PRECEDENCE LADDER (first match fires and is recorded in `precedence_rule`).
DENY > PEND > APPROVE:

  1. Policy structure verdict NOT_MET           -> DENY
     Coverage requirements are definitively unsatisfied.
  2. Any coding `error` flag                    -> DENY
     A coding mismatch independently defeats coverage (diss. 1.5, 2.3.3).
  3. Structure verdict INDETERMINATE, or
     any coding `warning` flag                  -> PEND
     Genuine missing/unconfirmable evidence. PEND is the CORRECT outcome here —
     forcing it into APPROVE/DENY would be the design failure the project exists
     to avoid.
  4. Otherwise (structure MET, coding clean)    -> APPROVE

NOT_APPLICABLE criteria are dropped inside their group (a conditional criterion
that doesn't fire cannot block or drive an outcome).

MULTI-POLICY: the retriever may return several candidate policies and we do not
assume exactly one governs (contracts.PolicyCandidate). Each policy's tree is
evaluated independently and the results are combined with all_of — i.e. the
service must be covered under every candidate policy. That is the CONSERVATIVE
reading and it preserves the previous behaviour (which pooled all criteria
flatly). Whether a real payer would instead pick a single governing policy is a
live question flagged for a later phase, not silently decided here.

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
general exclusion engine is a later phase.
"""

from __future__ import annotations

from collections import defaultdict

from pa_system.agents.policy_logic import is_declared, logic_for
from pa_system.core.contracts import (
    CodingResult,
    CriterionValidation,
    Decision,
    Outcome,
    Verdict,
)
from pa_system.core.criteria_logic import LogicEvaluation, evaluate


class DecisionAgent:
    """Independently constructable and runnable. Pure function of its inputs;
    no LLM, no hidden state — the decision is fully reproducible."""

    def decide(self, criteria: list[CriterionValidation], coding: CodingResult) -> Decision:
        required = [c for c in criteria if c.required]
        coding_errors = [f for f in coding.flags if f.severity == "error"]
        coding_warnings = [f for f in coding.flags if f.severity == "warning"]

        completeness, basis = self._completeness(required, bool(coding_warnings))

        # --- Stage 1: coverage structure, per policy then combined -----------
        per_policy = self._evaluate_structure(criteria)
        verdict, driving, unresolved, outline, rule, declared = self._combine(per_policy)

        # SAFETY: nothing to evaluate is NOT an approval. Previously an empty
        # criteria list fell through the ladder to APPROVE — a retrieval failure
        # could therefore authorise a service with no criteria checked at all.
        # An unevaluable request PENDs for human review.
        if verdict == Verdict.NOT_APPLICABLE or not per_policy:
            return Decision(
                outcome=Outcome.PEND, evidence_completeness=0.0,
                completeness_basis="no evaluable criteria — nothing to ground a decision on",
                precedence_rule="no_criteria_evaluated",
                rationale=("Pended because no applicable coverage criteria were evaluated. "
                           "This indicates a retrieval or policy-structure gap, not a "
                           "clinical finding — it must not be read as an approval."),
                structure_rule=rule, structure_declared=declared, logic_outline=outline)

        # --- Stage 2: precedence ladder --------------------------------------
        if verdict == Verdict.NOT_MET:
            not_met = [c for c in required if c.verdict == Verdict.NOT_MET]
            return Decision(
                outcome=Outcome.DENY, evidence_completeness=completeness, completeness_basis=basis,
                precedence_rule="required_criterion_not_met",
                driving_criteria=driving,
                rationale=self._deny_rationale(not_met, coding_errors, driving, declared),
                structure_rule=rule, structure_declared=declared, logic_outline=outline)

        if coding_errors:
            return Decision(
                outcome=Outcome.DENY, evidence_completeness=completeness, completeness_basis=basis,
                precedence_rule="coding_error",
                driving_criteria=[],
                rationale="Coding mismatch independently defeats coverage: "
                          + "; ".join(f.message for f in coding_errors),
                structure_rule=rule, structure_declared=declared, logic_outline=outline)

        if verdict == Verdict.INDETERMINATE or coding_warnings:
            indeterminate = [c for c in required if c.verdict == Verdict.INDETERMINATE
                             and c.criterion_no in set(unresolved)]
            return Decision(
                outcome=Outcome.PEND, evidence_completeness=completeness, completeness_basis=basis,
                precedence_rule="indeterminate_evidence",
                driving_criteria=unresolved,
                rationale=self._pend_rationale(indeterminate, coding_warnings),
                structure_rule=rule, structure_declared=declared, logic_outline=outline)

        return Decision(
            outcome=Outcome.APPROVE, evidence_completeness=completeness, completeness_basis=basis,
            precedence_rule="all_required_met",
            driving_criteria=driving,
            rationale=self._approve_rationale(driving, declared),
            structure_rule=rule, structure_declared=declared, logic_outline=outline)

    # -- Stage 1 helpers ---------------------------------------------------

    @staticmethod
    def _evaluate_structure(criteria: list[CriterionValidation]
                            ) -> dict[str, LogicEvaluation]:
        """Evaluate each candidate policy's criterion tree independently."""
        by_policy: dict[str, list[CriterionValidation]] = defaultdict(list)
        for c in criteria:
            by_policy[c.policy_id].append(c)

        out: dict[str, LogicEvaluation] = {}
        for pid, crits in by_policy.items():
            numbers = [c.criterion_no for c in crits if c.criterion_no is not None]
            out[pid] = evaluate(logic_for(pid, numbers), crits)
        return out

    @staticmethod
    def _combine(per_policy: dict[str, LogicEvaluation]):
        """Combine per-policy verdicts with all_of (conservative: covered under
        every candidate policy). Returns the combined verdict plus the audit
        trail — driving/unresolved criteria, the outline, and whether ANY policy
        contributed an explicitly declared (non-default) structure."""
        outline: list[str] = []
        declared = False
        for pid, ev in sorted(per_policy.items()):
            declared = declared or is_declared(pid)
            outline.append(f"{pid}: {ev.rule}")
            outline.extend(f"  {ln}" for ln in ev.outline)

        live = [ev for ev in per_policy.values() if ev.verdict != Verdict.NOT_APPLICABLE]
        if not live:
            return Verdict.NOT_APPLICABLE, [], [], outline, "none:not_applicable", declared

        failed = [ev for ev in live if ev.verdict == Verdict.NOT_MET]
        unknown = [ev for ev in live if ev.verdict == Verdict.INDETERMINATE]

        # Same strong-AND short-circuit as a group: definite failure beats unknown.
        if failed:
            verdict, chosen = Verdict.NOT_MET, failed
        elif unknown:
            verdict, chosen = Verdict.INDETERMINATE, unknown
        else:
            verdict, chosen = Verdict.MET, live

        driving = sorted({n for ev in chosen for n in ev.driving_criteria})
        unresolved = sorted({n for ev in unknown for n in ev.unresolved_criteria})
        rules = sorted({ev.rule for ev in chosen})
        return verdict, driving, unresolved, outline, ";".join(rules), declared

    # -- evidence-completeness heuristic (explicit, uncalibrated) --

    @staticmethod
    def _completeness(required: list[CriterionValidation], coding_warnings: bool) -> tuple[float, str]:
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

    # -- rationales --------------------------------------------------------

    @staticmethod
    def _structure_note(declared: bool) -> str:
        return ("policy coverage structure was transcribed from the policy text"
                if declared else
                "policy structure not declared; evaluated conjunctively (all criteria required)")

    @staticmethod
    def _deny_rationale(not_met, coding_errors, driving, declared) -> str:
        # Only the criteria the STRUCTURE says carried the failure are cited. On a
        # disjunctive policy other criteria may also be NOT_MET without mattering.
        drivers = set(driving)
        cited = [c for c in not_met if c.criterion_no in drivers] or not_met
        parts = [f"{c.criterion_label} NOT_MET ({c.rationale})" for c in cited]
        if coding_errors:
            parts.append("coding: " + "; ".join(f.message for f in coding_errors))
        return ("Denied because " + "; ".join(parts) + ". "
                + DecisionAgent._structure_note(declared) + ".")

    @staticmethod
    def _pend_rationale(indeterminate, coding_warnings) -> str:
        parts = [f"{c.criterion_label} INDETERMINATE ({c.rationale})" for c in indeterminate]
        parts += [f"coding: {f.message}" for f in coding_warnings]
        return ("Pended because evidence is missing or unconfirmable: "
                + "; ".join(parts)
                + ". PEND is correct here — the evidence does not support APPROVE or DENY.")

    @staticmethod
    def _approve_rationale(driving, declared) -> str:
        cited = ", ".join(f"Criterion {n}" for n in driving) or "the policy's criteria"
        return (f"Coverage established by {cited}, with coding consistent with the policy. "
                + DecisionAgent._structure_note(declared) + ".")


if __name__ == "__main__":  # pragma: no cover - manual smoke run
    from pa_system.agents.clinical_validation import ClinicalValidationAgent
    from pa_system.agents.medical_coding import MedicalCodingAgent
    from pa_system.agents.policy_retrieval import request_from_case, retrieve
    from pa_system.core.llm import get_llm_provider
    from pa_system.fhir.extractor import evidence_for_case

    for case in ("CASE-001", "CASE-002", "CASE-003"):
        req = request_from_case(case)
        res = retrieve(req)
        ev = evidence_for_case(case)
        crits = ClinicalValidationAgent(llm=get_llm_provider("none")).validate(res, ev)
        coding = MedicalCodingAgent().validate(req, res, ev)
        d = DecisionAgent().decide(crits, coding)
        print(f"{case}: {d.outcome.value:8} completeness={d.evidence_completeness:.2f} "
              f"rule={d.precedence_rule} structure={d.structure_rule} "
              f"drivers={d.driving_criteria}")
