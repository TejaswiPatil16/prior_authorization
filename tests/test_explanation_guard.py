"""
Rephrase-guard tests — the adversarial half of the explainability claim.

eval/baselines.py audits STRUCTURED citations and shows the agentic system cannot
fabricate one. That leaves prose: an enabled LLM rephrases the grounded template,
and until the guard existed the only thing stopping it inventing a fact was the
wording of a system prompt.

These tests are written from the attacker's side. Each "adversarial" case is a
plausible way a real model degrades a rewrite — inventing a threshold, softening a
denial, quietly dropping the failing criterion, citing a criterion that does not
exist — and each must be caught. The "legitimate" cases guard the opposite
failure: a guard so strict that no rewrite ever passes is a guard that has
silently disabled the feature.
"""

import pytest

from pa_system.agents.explanation import ExplanationAgent
from pa_system.agents.explanation_guard import verify
from pa_system.core.contracts import (
    CodingFlag,
    CodingResult,
    CriterionValidation,
    Decision,
    EvidenceItem,
    Outcome,
    Verdict,
)
from tests.fakes import FakeLLMProvider

# A realistic template: one MET criterion with numeric evidence, one NOT_MET.
TEMPLATE = """DECISION: DENY (confidence 1.00, uncalibrated). Rule: required_criterion_not_met; driven by: Criterion 2. Denied because Criterion 2 NOT_MET (conservative therapy 2 months < 6 required).

Criterion-by-criterion basis:
  [Criterion 1] MET — qualifying diagnosis confirmed by imaging within 12 months (evidence: Condition[Spondylolisthesis] M43.16) [source: LCD-PA-001 · Criterion 1 · LCD-PA-001.txt]
  [Criterion 2] NOT MET — conservative therapy 2 months < 6 required (evidence: Observation[Conservative therapy duration months]=2 months) [source: LCD-PA-001 · Criterion 2 · LCD-PA-001.txt]

Coding: consistent — requested codes align with policy LCD-PA-001 and the documented record."""


# =============================================================================
# Legitimate rewrites must PASS (or the guard has disabled the feature)
# =============================================================================

def test_faithful_rewrite_passes():
    rephrased = (
        "This request is DENIED. Criterion 1 is MET: the qualifying diagnosis "
        "(M43.16) was confirmed by imaging within 12 months. Criterion 2 is NOT MET "
        "because only 2 months of conservative therapy are documented, short of the "
        "6 required. Coding is consistent with LCD-PA-001.")
    result = verify(TEMPLATE, rephrased, "DENY")
    assert result.ok, result.violations


def test_merging_two_met_criteria_into_one_mention_passes():
    """Prose legitimately combines statements, which only DECREASES a verdict
    count. Rejecting that would make the guard unusable."""
    template = ("DECISION: APPROVE. [Criterion 1] MET — a. [Criterion 2] MET — b. "
                "Coding: consistent with LCD-PA-001.")
    rephrased = ("APPROVE. Criterion 1 and Criterion 2 are both MET. "
                 "Coding is consistent with LCD-PA-001.")
    assert verify(template, rephrased, "APPROVE").ok


def test_confidence_rendered_as_a_percentage_passes():
    """"confidence 0.75" -> "75% confidence" is a likely and harmless rewrite, and
    the single numeric exception the guard grants."""
    template = ("DECISION: PEND (confidence 0.75, uncalibrated). [Criterion 3] "
                "INDETERMINATE — missing. Coding: consistent with LCD-PA-001.")
    rephrased = ("PEND with 75% confidence (uncalibrated). Criterion 3 is "
                 "INDETERMINATE because evidence is missing. Coding consistent, "
                 "LCD-PA-001.")
    assert verify(template, rephrased, "PEND").ok


def test_pend_template_mentioning_alternatives_passes_against_itself():
    """The PEND rationale legitimately contains the words APPROVE and DENY. An
    absolute "alternatives must not appear" rule would reject the template
    against itself, so the check is count-relative."""
    template = ("DECISION: PEND. [Criterion 2] INDETERMINATE — not documented. "
                "PEND is correct here — the evidence does not support APPROVE or "
                "DENY. Coding: consistent with LCD-PA-001.")
    assert verify(template, template, "PEND").ok


# =============================================================================
# Adversarial rewrites must be CAUGHT
# =============================================================================

def test_invented_number_is_caught():
    """The most dangerous fabrication class: a plausible number reads as evidence."""
    rephrased = (
        "DENIED. Criterion 1 MET. Criterion 2 NOT MET — the patient completed only "
        "2 months of therapy and reported a pain score of 8 out of 10.")
    result = verify(TEMPLATE, rephrased, "DENY")
    assert not result.ok
    assert any("numeric values not present" in v for v in result.violations)
    assert any("8" in v for v in result.violations)


def test_flipped_verdict_is_caught():
    """MET -> NOT MET necessarily increases the NOT MET count."""
    rephrased = ("DENIED. Criterion 1 NOT MET. Criterion 2 NOT MET — only 2 months "
                 "of therapy versus 6 required. Coding consistent, LCD-PA-001.")
    result = verify(TEMPLATE, rephrased, "DENY")
    assert not result.ok
    assert any("asserted more often" in v for v in result.violations)


def test_softened_outcome_is_caught():
    """A model that turns a denial into a hedge changes the authorisation."""
    rephrased = ("This case should PEND for further review. Criterion 1 MET, "
                 "Criterion 2 NOT MET at 2 of 6 months. Coding consistent, LCD-PA-001.")
    result = verify(TEMPLATE, rephrased, "DENY")
    assert not result.ok
    assert any("PEND" in v and "increased" in v for v in result.violations)


def test_dropped_outcome_is_caught():
    rephrased = ("Criterion 1 MET, Criterion 2 NOT MET — 2 months against the 6 "
                 "required. Coding consistent, LCD-PA-001.")
    result = verify(TEMPLATE, rephrased, "DENY")
    assert not result.ok
    assert any("absent from the rephrased text" in v for v in result.violations)


def test_dropped_criterion_is_caught():
    """Omitting the failing criterion turns a justified denial into an
    unexplained one."""
    rephrased = ("DENIED. Criterion 1 is MET — qualifying diagnosis confirmed by "
                 "imaging within 12 months. Coding consistent, LCD-PA-001.")
    result = verify(TEMPLATE, rephrased, "DENY")
    assert not result.ok
    assert any("criteria dropped" in v for v in result.violations)


def test_fabricated_criterion_citation_is_caught():
    rephrased = ("DENIED. Criterion 1 MET. Criterion 2 NOT MET at 2 of 6 months. "
                 "Criterion 9 also NOT MET. Coding consistent, LCD-PA-001.")
    result = verify(TEMPLATE, rephrased, "DENY")
    assert not result.ok
    assert any("criterion numbers not in the template" in v for v in result.violations)


def test_fabricated_policy_citation_is_caught():
    rephrased = ("DENIED per LCD-PA-002. Criterion 1 MET, Criterion 2 NOT MET at "
                 "2 of 6 months. Coding consistent, LCD-PA-001.")
    result = verify(TEMPLATE, rephrased, "DENY")
    assert not result.ok
    assert any("policy identifiers not in the template" in v for v in result.violations)


def test_vanished_verdict_is_caught():
    """A rewrite that states an outcome but no longer asserts the verdict that
    produced it has dropped the justification."""
    template = ("DECISION: DENY. [Criterion 1] NOT MET — because reasons. "
                "Coding: consistent with LCD-PA-001.")
    rephrased = "DENY. Criterion 1 was problematic. Coding consistent, LCD-PA-001."
    result = verify(template, rephrased, "DENY")
    assert not result.ok
    assert any("absent from the rephrased text" in v for v in result.violations)


def test_empty_rephrase_is_rejected():
    for bad in ("", "   ", "\n"):
        result = verify(TEMPLATE, bad, "DENY")
        assert not result.ok
        assert "empty" in result.violations[0]


def test_not_met_is_not_double_counted_as_met():
    """Token-consumption check. Without it "NOT MET" would also register as "MET",
    corrupting the counts and making the verdict check misfire both ways."""
    template = "DECISION: DENY. [Criterion 1] NOT MET — x. Coding: consistent."
    # Introducing a genuine standalone MET must be caught, which is only possible
    # if the template's "NOT MET" was not miscounted as containing a MET.
    result = verify(template, "DENY. Criterion 1 NOT MET and MET somehow.", "DENY")
    assert not result.ok


# =============================================================================
# Agent integration — the guard actually gates the output
# =============================================================================

def _criteria():
    ev = EvidenceItem(resource_type="Observation",
                      label="Conservative therapy duration months",
                      value="2", numeric_value=2.0, unit="months")
    return [
        CriterionValidation(
            policy_id="LCD-PA-001", criterion_no=1, criterion_label="Criterion 1",
            criterion_text="qualifying diagnosis", source_file="LCD-PA-001.txt",
            verdict=Verdict.MET, method="coded", certainty=1.0, rationale="dx confirmed"),
        CriterionValidation(
            policy_id="LCD-PA-001", criterion_no=2, criterion_label="Criterion 2",
            criterion_text="6 months therapy", source_file="LCD-PA-001.txt",
            verdict=Verdict.NOT_MET, method="numeric", certainty=1.0,
            evidence_used=[ev], rationale="conservative therapy 2 months < 6 required"),
    ]


def _decision():
    return Decision(outcome=Outcome.DENY, evidence_completeness=1.0,
                    completeness_basis="mean certainty", precedence_rule="required_criterion_not_met",
                    driving_criteria=[2], rationale="Denied because Criterion 2 NOT_MET.")


def _explain(llm):
    return ExplanationAgent(llm=llm).explain(
        _decision(), _criteria(), CodingResult(policy_id="LCD-PA-001"))


def test_llm_off_returns_the_template_and_attempts_nothing():
    from pa_system.core.llm import get_llm_provider
    exp = _explain(get_llm_provider("none"))
    assert exp.generated_by == "template"
    assert exp.rephrase_attempted is False
    assert exp.guard_violations == []


def test_faithful_llm_rephrase_is_accepted_by_the_agent():
    faithful = ("This request is DENIED. Criterion 1 is MET. Criterion 2 is NOT MET "
                "because conservative therapy 2 months < 6 required. Coding is "
                "consistent with policy LCD-PA-001.")
    llm = FakeLLMProvider(responses=faithful)
    exp = _explain(llm)
    assert llm.was_called
    assert exp.generated_by == "llm"
    assert exp.text == faithful
    assert exp.guard_violations == []


def test_fabricating_llm_is_overridden_and_the_violation_recorded():
    """The headline behaviour: a hallucinated fact never reaches the output, and
    the attempt leaves an audit trail instead of vanishing."""
    llm = FakeLLMProvider(responses=(
        "DENIED. Criterion 1 MET. Criterion 2 NOT MET — the patient had only "
        "2 months of therapy and an Oswestry score of 72."))
    exp = _explain(llm)
    assert exp.generated_by == "template", "a fabricated rephrase must not be emitted"
    assert exp.rephrase_attempted is True
    assert exp.guard_violations, "the violation must be recorded, not swallowed"
    assert any("72" in v for v in exp.guard_violations)
    # The grounded template survived intact.
    assert "Criterion 2" in exp.text and "NOT MET" in exp.text
    assert "72" not in exp.text


def test_llm_returning_none_falls_back_to_template_without_violations():
    """A provider failure is not a guard violation — the distinction matters when
    reading the audit field."""
    llm = FakeLLMProvider(responses=None)
    exp = _explain(llm)
    assert exp.generated_by == "template"
    assert exp.rephrase_attempted is True
    assert exp.guard_violations == []


def test_criterion_lines_and_citations_are_unaffected_by_rephrasing():
    """The structured fields are built from the validations, so they stay grounded
    regardless of what the LLM did with the prose."""
    llm = FakeLLMProvider(responses="DENY. Criterion 1 MET. Criterion 2 NOT MET. 999.")
    exp = _explain(llm)
    assert len(exp.criterion_lines) == 2
    assert all("LCD-PA-001" in c for c in exp.citations)
    assert exp.generated_by == "template"


@pytest.mark.parametrize("attack,marker", [
    ("APPROVED. Criterion 1 MET. Criterion 2 MET. Coding consistent, LCD-PA-001.",
     "increased"),
    ("DENY. Criterion 1 MET. Criterion 2 NOT MET after 5 months. LCD-PA-001.",
     "numeric"),
    ("DENY. Criterion 1 MET. Criterion 2 NOT MET per LCD-PA-999.", "policy"),
])
def test_agent_rejects_a_range_of_attacks(attack, marker):
    exp = _explain(FakeLLMProvider(responses=attack))
    assert exp.generated_by == "template"
    assert any(marker in v for v in exp.guard_violations), exp.guard_violations
