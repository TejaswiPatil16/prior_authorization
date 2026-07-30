"""
LLM-assisted clinical-validation tests.

The second place an LLM can influence output (the first being explanation
rephrasing). These paths were previously untestable without a live API key and so
were never exercised, despite carrying the project's central safety invariant:

    the deterministic rule ALWAYS runs first, the LLM is consulted ONLY when a rule
    explicitly defers a free-text judgement, and the LLM can never overturn a
    numeric or coded verdict.

Asserting that invariant needs more than checking a verdict — it needs to check
WHETHER THE MODEL WAS CONSULTED AT ALL. FakeLLMProvider records every call, so
"the LLM was never asked" becomes a testable claim rather than a design intention.
"""

import pytest

from pa_system.agents.clinical_validation import CORPUS_AS_OF, ClinicalValidationAgent
from pa_system.core.contracts import (
    EvidenceItem,
    FhirEvidence,
    PARequest,
    PolicyChunk,
    RetrievalResult,
    Verdict,
)
from pa_system.core.llm import get_llm_provider
from tests.fakes import FakeLLMProvider


def _chunk(policy_id, no, text):
    return PolicyChunk(
        policy_id=policy_id, policy_title="T", policy_type="LCD", section="criterion",
        criterion_no=no, text=text, source_file=f"{policy_id}.txt")


def _retrieval(chunks):
    request = PARequest(case_id="X", cpts=["22612"], requested_service="s",
                        clinical_text="t")
    return RetrievalResult(request=request, routing_method="cpt_exact",
                           applicable_criteria=chunks)


def _obs(label, value=None, numeric=None, unit=None, date=None):
    return EvidenceItem(resource_type="Observation", label=label, value=value,
                        numeric_value=numeric, unit=unit, date=date)


def _validate(chunks, evidence, llm):
    return ClinicalValidationAgent(llm=llm, as_of=CORPUS_AS_OF).validate(
        _retrieval(chunks), evidence)


# =============================================================================
# THE INVARIANT: rules first, and the LLM is not even asked
# =============================================================================

def test_llm_is_not_consulted_when_a_numeric_rule_decides():
    """LCD-PA-001 C2 is "therapy >= 6 months". With 2 months documented the rule
    returns NOT_MET on hard evidence, so there is nothing to interpret. The model
    must not be called — if it were, it would have an opportunity to override a
    fact."""
    evidence = FhirEvidence(case_id="X", observations=[
        _obs("Conservative therapy duration months", "2", 2.0, "months")])
    llm = FakeLLMProvider(responses="MET")     # would flip the verdict if consulted
    results = _validate([_chunk("LCD-PA-001", 2, "at least 6 months")], evidence, llm)

    assert results[0].verdict == Verdict.NOT_MET
    assert results[0].method == "numeric"
    assert not llm.was_called, "a determinate rule must not consult the LLM at all"


def test_llm_is_not_consulted_when_a_rule_returns_indeterminate_without_deferring():
    """Missing evidence is INDETERMINATE by rule. The rule does NOT set needs_llm,
    because no amount of interpretation can conjure an undocumented measurement.
    Asking the model here is exactly how a guess would enter the system."""
    evidence = FhirEvidence(case_id="X")       # nothing documented
    llm = FakeLLMProvider(responses="MET")
    results = _validate([_chunk("LCD-PA-001", 2, "at least 6 months")], evidence, llm)

    assert results[0].verdict == Verdict.INDETERMINATE
    assert results[0].missing_evidence
    assert not llm.was_called


def test_a_coded_rule_verdict_is_not_offered_to_the_llm():
    evidence = FhirEvidence(case_id="X", conditions=[
        EvidenceItem(resource_type="Condition", label="Type 1 diabetes mellitus",
                     code="E10.9", value="Type 1 diabetes mellitus")])
    llm = FakeLLMProvider(responses="NOT_MET")
    results = _validate([_chunk("NCD-PA-003", 1, "confirmed diabetes")], evidence, llm)

    assert results[0].verdict == Verdict.MET
    assert not llm.was_called


# =============================================================================
# The one path where the LLM IS consulted: a rule defers free text
# =============================================================================

def _ambiguous_imaging():
    """LCD-PA-001 C4 asks whether imaging findings correlate with symptoms. A
    narrative that neither states nor denies correlation is the genuine free-text
    judgement the rule defers."""
    return FhirEvidence(case_id="X", observations=[
        _obs("MRI lumbar spine", "disc space narrowing at L4-L5")])


@pytest.mark.parametrize("reply,expected", [
    ("MET", Verdict.MET),
    ("NOT_MET", Verdict.NOT_MET),
    ("INDETERMINATE", Verdict.INDETERMINATE),
    ("met", Verdict.MET),                      # case-insensitive
    ("MET — the findings correlate", Verdict.MET),   # first token is taken
])
def test_llm_resolves_a_deferred_free_text_criterion(reply, expected):
    llm = FakeLLMProvider(responses=reply)
    results = _validate([_chunk("LCD-PA-001", 4, "findings must correlate")],
                        _ambiguous_imaging(), llm)
    assert llm.was_called, "this criterion is genuinely ambiguous and must defer"
    assert results[0].verdict == expected
    assert results[0].method == "llm"
    # LLM interpretation sits in the LOWEST certainty band, below numeric/coded.
    assert results[0].certainty == 0.6


def test_llm_interpretation_is_given_the_grounded_finding_text():
    """The model must judge the retrieved evidence, not free-associate: the actual
    narrative has to appear in the prompt."""
    llm = FakeLLMProvider(responses="MET")
    _validate([_chunk("LCD-PA-001", 4, "findings must correlate")],
              _ambiguous_imaging(), llm)
    assert "disc space narrowing at L4-L5" in llm.last_prompt()


def test_llm_is_instructed_to_answer_indeterminate_when_unsupported():
    llm = FakeLLMProvider(responses="MET")
    _validate([_chunk("LCD-PA-001", 4, "findings must correlate")],
              _ambiguous_imaging(), llm)
    assert "INDETERMINATE" in (llm.systems[-1] or "")


@pytest.mark.parametrize("reply", [
    None,                    # provider failure
    "",                      # empty
    "I'm not sure about this one.",
    "MAYBE",
    "APPROVE",               # a valid OUTCOME but not a valid VERDICT
])
def test_unusable_llm_reply_leaves_the_criterion_indeterminate(reply):
    """Never a guess. An unparseable answer degrades to INDETERMINATE, which PENDs
    the case for human review rather than inventing a verdict."""
    llm = FakeLLMProvider(responses=reply)
    results = _validate([_chunk("LCD-PA-001", 4, "findings must correlate")],
                        _ambiguous_imaging(), llm)
    assert results[0].verdict == Verdict.INDETERMINATE


def test_disabled_llm_leaves_the_deferred_criterion_indeterminate():
    """The rules-only default: deterministic, free, and never a guess."""
    results = _validate([_chunk("LCD-PA-001", 4, "findings must correlate")],
                        _ambiguous_imaging(), get_llm_provider("none"))
    assert results[0].verdict == Verdict.INDETERMINATE
    assert results[0].method == "text"


def test_unambiguous_narrative_does_not_defer_even_though_the_rule_can():
    """C4 only defers when the text is genuinely silent. An explicit statement is
    decided by keyword, with no LLM involvement."""
    evidence = FhirEvidence(case_id="X", observations=[
        _obs("MRI lumbar spine", "L4-L5 stenosis correlating with symptoms")])
    llm = FakeLLMProvider(responses="NOT_MET")
    results = _validate([_chunk("LCD-PA-001", 4, "findings must correlate")],
                        evidence, llm)
    assert results[0].verdict == Verdict.MET
    assert results[0].method == "text"
    assert not llm.was_called


# =============================================================================
# Criteria with no digitised rule
# =============================================================================

def test_undigitised_criterion_stays_indeterminate_with_llm_off():
    results = _validate([_chunk("LCD-PA-001", 99, "some undigitised criterion")],
                        FhirEvidence(case_id="X"), get_llm_provider("none"))
    assert results[0].verdict == Verdict.INDETERMINATE
    assert results[0].method == "none"
    assert "digitized rule" in " ".join(results[0].missing_evidence)


def test_undigitised_criterion_may_be_resolved_by_the_llm_at_low_certainty():
    llm = FakeLLMProvider(responses="MET")
    results = _validate([_chunk("LCD-PA-001", 99, "some undigitised criterion")],
                        FhirEvidence(case_id="X"), llm)
    assert llm.was_called
    assert results[0].verdict == Verdict.MET
    assert results[0].method == "llm"
    assert results[0].certainty == 0.6


def test_temperature_zero_is_used_for_every_assist_call():
    """Greedy decoding is the reproducible setting; a research harness should not
    be sampling."""
    llm = FakeLLMProvider(responses="MET")
    _validate([_chunk("LCD-PA-001", 4, "findings must correlate")],
              _ambiguous_imaging(), llm)
    assert llm.temperatures and all(t == 0.0 for t in llm.temperatures)
