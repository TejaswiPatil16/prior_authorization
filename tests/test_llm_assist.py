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

import random as _random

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
from pa_system.core.llm import (
    MAX_HINTED_SLEEP_SECONDS,
    _retry_after_seconds,
    _sleep_for_attempt,
    get_llm_provider,
)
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


# =============================================================================
# Rate-limit backoff — honouring the provider's own retry hint
# =============================================================================
#
# These matter because they decide whether a bulk evaluation run produces DATA or
# produces holes. A token-per-minute limit blocks for up to a minute; the plain
# 2/4/8s ladder spends every attempt inside that same blocked window and gives up,
# so the case is scored as "no valid prediction" even though the model was
# perfectly capable of answering. That is a measurement artefact contaminating the
# baseline table, which is exactly what must not happen.

class _RateLimit(Exception):
    """Stands in for the vendor's rate-limit exception; only the message matters."""


@pytest.mark.parametrize("message,expected", [
    ("Rate limit reached. Please try again in 55.522s", 55.522),
    ("Please try again in 7m10.272s", 430.272),
    ("please TRY AGAIN IN 2s", 2.0),
    ("Rate limit reached for model `x` ... try again in 1m0s", 60.0),
])
def test_retry_hint_is_parsed_from_the_error_body(message, expected):
    assert _retry_after_seconds(_RateLimit(message)) == pytest.approx(expected)


def test_no_hint_present_returns_none():
    assert _retry_after_seconds(_RateLimit("Service unavailable")) is None


def test_hinted_wait_is_used_instead_of_exponential_backoff():
    """The whole point: a 55s window must produce a ~55s wait, not 2s."""
    wait = _sleep_for_attempt(0, _RateLimit("try again in 55.522s"))
    assert wait == pytest.approx(56.522)


def test_hinted_wait_pads_past_the_window_edge():
    """Waking exactly on the boundary races the provider's own clock."""
    assert _sleep_for_attempt(0, _RateLimit("try again in 10s")) > 10.0


def test_an_implausibly_long_hint_is_not_honoured():
    """A multi-minute 'per-minute' wait is really a daily limit in disguise. Fail
    fast and let the caller resume later rather than sleep through the run."""
    exc = _RateLimit("try again in 7m10.272s")
    assert _retry_after_seconds(exc) > MAX_HINTED_SLEEP_SECONDS
    assert _sleep_for_attempt(0, exc) < MAX_HINTED_SLEEP_SECONDS


def test_backoff_without_a_hint_still_grows_and_is_jittered():
    rng = _random.Random(0)
    waits = [_sleep_for_attempt(a, None, rng) for a in range(3)]
    assert waits[0] < waits[2]
    assert all(w > 0 for w in waits)


def test_missing_exception_falls_back_to_exponential():
    """Callers that pass no exception must keep the old behaviour."""
    assert 0 < _sleep_for_attempt(0) <= 2.0
