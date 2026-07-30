"""
Explanation Agent tests — pure, no index. The guarantee under test: the
explanation is reconstructable from the structured inputs and introduces NO new
facts. Every criterion appears with its verdict, evidence, and a citation; the
decision and (uncalibrated) confidence are stated; nothing else is invented.
"""

from pa_system.agents.explanation import ExplanationAgent
from pa_system.core.contracts import (
    CodingResult,
    CriterionValidation,
    Decision,
    EvidenceItem,
    Explanation,
    Outcome,
    Verdict,
)
from pa_system.core.llm import get_llm_provider


def _sample():
    crits = [
        CriterionValidation(
            policy_id="LCD-PA-001", criterion_no=2, criterion_label="Criterion 2",
            criterion_text="at least 6 months of conservative therapy", source_file="LCD-PA-001.txt",
            verdict=Verdict.INDETERMINATE, method="numeric", certainty=0.0,
            missing_evidence=["conservative therapy duration (months)"],
            rationale="conservative therapy duration not documented"),
        CriterionValidation(
            policy_id="LCD-PA-001", criterion_no=1, criterion_label="Criterion 1",
            criterion_text="diagnosis confirmed by imaging", source_file="LCD-PA-001.txt",
            verdict=Verdict.MET, method="coded", certainty=1.0,
            evidence_used=[EvidenceItem(resource_type="Condition", label="Spondylolisthesis",
                                        code="M43.16", value="Spondylolisthesis")],
            rationale="qualifying diagnosis confirmed by imaging within 12 months"),
    ]
    decision = Decision(
        outcome=Outcome.PEND, evidence_completeness=0.44, completeness_basis="mean certainty (uncalibrated)",
        precedence_rule="indeterminate_evidence", driving_criteria=[2],
        rationale="Pended because evidence is missing.")
    coding = CodingResult(policy_id="LCD-PA-001")
    return decision, crits, coding


def test_explanation_is_grounded_and_cites_every_criterion():
    decision, crits, coding = _sample()
    exp = ExplanationAgent(llm=get_llm_provider("none")).explain(decision, crits, coding)
    assert isinstance(exp, Explanation)
    assert exp.generated_by == "template"          # LLM off -> deterministic template
    assert "PEND" in exp.text
    assert "0.44" in exp.text and "uncalibrated" in exp.text
    # every criterion is represented with a citation
    assert len(exp.criterion_lines) == 2
    assert any("M43.16" in ln for ln in exp.criterion_lines)                 # evidence surfaced
    assert any("conservative therapy duration" in ln for ln in exp.criterion_lines)  # missing named
    assert all("LCD-PA-001.txt" in c for c in exp.citations)                 # provenance


def test_explanation_introduces_no_outcome_not_present():
    """A PEND explanation must not assert APPROVE/DENY anywhere."""
    decision, crits, coding = _sample()
    text = ExplanationAgent(llm=get_llm_provider("none")).explain(decision, crits, coding).text
    assert "DECISION: PEND" in text
    assert "DECISION: APPROVE" not in text and "DECISION: DENY" not in text


def test_missing_evidence_shown_not_hidden():
    decision, crits, coding = _sample()
    exp = ExplanationAgent(llm=get_llm_provider("none")).explain(decision, crits, coding)
    line = next(ln for ln in exp.criterion_lines if "Criterion 2" in ln)
    assert "missing:" in line and "INDETERMINATE" in line
