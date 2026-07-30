"""
Baseline-harness tests. All offline — a fake provider stands in for the API, so
none of this consumes quota and CI can run it.

The behaviours pinned here are the ones that would quietly corrupt the comparison
if they broke:
  * an unparseable reply must NOT become PEND (that would gift the baseline the
    agentic system's safety behaviour for what is really a formatting failure),
  * a fabricated citation must be detected rather than counted as justification,
  * the cache must not fake determinism,
  * a per-day quota rejection must not be retried as if transient.
"""

import json

import pytest

from pa_system.core.llm import (
    _is_daily_quota,
    _is_transient,
    _sleep_for_attempt,
)
from pa_system.eval.baselines import (
    BaselineResult,
    CitationAudit,
    audit_citations,
    measure_determinism,
    parse_response,
)
from pa_system.eval.llm_cache import CachingProvider

# Shared test double — same fake used by the explanation-guard and LLM-assist
# suites, so all three exercise the provider contract identically.
from tests.fakes import FakeLLMProvider as FakeProvider


def _reply(outcome, cited=(), reason="r"):
    return json.dumps({
        "outcome": outcome,
        "cited_criteria": [{"policy_id": p, "criterion_no": n} for p, n in cited],
        "reason": reason,
    })


# =============================================================================
# Response parsing
# =============================================================================

def test_parses_clean_json():
    r = parse_response("C1", _reply("APPROVE", [("LCD-PA-001", 2)]))
    assert r.outcome == "APPROVE"
    assert r.cited == [("LCD-PA-001", 2)]


def test_parses_json_inside_a_markdown_fence():
    raw = "```json\n" + _reply("DENY") + "\n```"
    assert parse_response("C1", raw).outcome == "DENY"


def test_parses_json_embedded_in_prose():
    raw = "Sure! Here is my determination:\n" + _reply("PEND") + "\nHope that helps."
    assert parse_response("C1", raw).outcome == "PEND"


@pytest.mark.parametrize("raw", [
    "APPROVE",                                  # bare label, not JSON
    "I cannot determine this case.",
    "{}",                                       # JSON but no outcome
    _reply("MAYBE"),                            # outcome outside the label set
    _reply("approve, unless the imaging is stale"),
])
def test_unparseable_is_never_coerced_to_pend(raw):
    """Mapping a formatting failure to PEND would credit the baseline with this
    project's own PEND-is-first-class behaviour and hide a reliability problem."""
    result = parse_response("C1", raw)
    assert result.outcome == "UNPARSEABLE"
    assert result.parse_error


def test_lowercase_and_padded_outcomes_are_accepted():
    """Leniency about presentation, strictness about the label — a valid answer in
    the wrong case is a model quirk, not a failure to decide."""
    assert parse_response("C1", _reply("approve")).outcome == "APPROVE"
    assert parse_response("C1", '{"outcome": "  deny  "}').outcome == "DENY"


def test_none_response_is_error_not_unparseable():
    """A provider failure and a badly-formatted answer are different findings."""
    r = parse_response("C1", None)
    assert r.outcome == "ERROR"
    assert "None" in r.parse_error


def test_malformed_citation_entries_are_skipped_not_fatal():
    raw = json.dumps({"outcome": "APPROVE", "cited_criteria": [
        {"policy_id": "P", "criterion_no": 1},
        {"policy_id": "P", "criterion_no": "two"},   # unparseable number
        {"criterion_no": 3},                          # no policy id
        "not-a-dict",
    ]})
    assert parse_response("C1", raw).cited == [("P", 1)]


# =============================================================================
# Citation validity
# =============================================================================

INDEX = {"LCD-PA-001": {1, 2, 3, 4}, "NCD-PA-003": {1, 2, 3, 4}}


def test_valid_citations_score_clean():
    results = [BaselineResult("C1", "APPROVE", cited=[("LCD-PA-001", 2)])]
    audit = audit_citations(results, INDEX)
    assert audit.valid == 1 and audit.invalid == 0
    assert audit.citation_precision == 1.0
    assert audit.fabrication_rate == 0.0


def test_citation_to_a_nonexistent_criterion_is_flagged():
    """The core hallucination check: a confident verdict citing Criterion 7 of a
    four-criterion policy has fabricated its justification."""
    results = [BaselineResult("C1", "DENY", cited=[("LCD-PA-001", 7)])]
    audit = audit_citations(results, INDEX)
    assert audit.nonexistent_criterion == 1
    assert audit.citation_precision == 0.0
    assert audit.fabrication_rate == 1.0
    assert "no Criterion 7" in audit.examples[0]


def test_citation_to_an_unknown_policy_is_flagged():
    results = [BaselineResult("C1", "DENY", cited=[("LCD-PA-999", 1)])]
    audit = audit_citations(results, INDEX)
    assert audit.unknown_policy == 1
    assert audit.fabrication_rate == 1.0


def test_undecided_results_are_excluded_from_the_citation_audit():
    """Nothing was decided, so there is nothing to have justified."""
    results = [BaselineResult("C1", "UNPARSEABLE"), BaselineResult("C2", "ERROR")]
    audit = audit_citations(results, INDEX)
    assert audit.scored_results == 0
    assert audit.fabrication_rate == 0.0


def test_decisions_with_no_citation_are_counted_separately_from_bad_ones():
    """An uncited decision is unexplained, not fabricated — different failures."""
    results = [BaselineResult("C1", "DENY", cited=[]),
               BaselineResult("C2", "DENY", cited=[("LCD-PA-001", 9)])]
    audit = audit_citations(results, INDEX)
    assert audit.results_with_no_citation == 1
    assert audit.results_with_any_bad_citation == 1
    assert audit.scored_results == 2


def test_one_bad_citation_taints_the_decision_but_valid_ones_still_count():
    results = [BaselineResult("C1", "APPROVE",
                              cited=[("LCD-PA-001", 1), ("LCD-PA-001", 8)])]
    audit = audit_citations(results, INDEX)
    assert audit.valid == 1 and audit.nonexistent_criterion == 1
    assert audit.total_citations == 2
    assert audit.citation_precision == 0.5
    assert audit.results_with_any_bad_citation == 1


def test_empty_audit_reports_zero_not_nan():
    audit = CitationAudit()
    assert audit.citation_precision == 0.0 and audit.fabrication_rate == 0.0


# =============================================================================
# Caching — must not fake determinism
# =============================================================================

def test_cache_serves_a_repeat_call_from_disk(tmp_path):
    inner = FakeProvider(responses=["first", "second"])
    cached = CachingProvider(inner, cache_dir=tmp_path)
    assert cached.complete("p", system="s") == "first"
    assert cached.complete("p", system="s") == "first"   # served from disk
    assert inner.call_count == 1
    assert cached.stats()["hits"] == 1


def test_distinct_variants_are_distinct_cache_entries(tmp_path):
    """This is what keeps the determinism experiment honest.

    `variant` is a CACHE-KEY concern only and is deliberately NOT forwarded to the
    inner provider — a real provider's `complete()` has no such parameter. What
    matters is that two different variants miss the cache independently and each
    issues a genuine call, so a nondeterministic model's differing answers are
    actually observed instead of being masked by a cache hit. Simulated here by an
    inner provider that returns a different value per call, like a real LLM.
    """
    inner = FakeProvider(responses=["A", "B"])
    cached = CachingProvider(inner, cache_dir=tmp_path)
    assert cached.complete("p", variant="rep0") == "A"
    assert cached.complete("p", variant="rep1") == "B"
    assert inner.call_count == 2, "each variant must reach the provider"
    # ...and each variant is independently replayable afterwards.
    assert cached.complete("p", variant="rep0") == "A"
    assert cached.complete("p", variant="rep1") == "B"
    assert inner.call_count == 2, "replays must come from disk, not the provider"


def test_failures_are_not_cached(tmp_path):
    """Caching a None would freeze a transient rate-limit failure into the dataset
    permanently."""
    inner = FakeProvider(responses=[None, "recovered"])
    cached = CachingProvider(inner, cache_dir=tmp_path)
    assert cached.complete("p") is None
    assert cached.complete("p") == "recovered"


def test_corrupt_cache_entry_is_discarded_rather_than_crashing(tmp_path):
    inner = FakeProvider(responses=["fresh"])
    cached = CachingProvider(inner, cache_dir=tmp_path)
    cached.complete("p")
    # Simulate an interrupted write.
    entry = next(tmp_path.glob("*.json"))
    entry.write_text("{not valid json", encoding="utf-8")
    inner.responses = ["refetched"]
    assert cached.complete("p") == "refetched"


def test_cache_miss_is_skipped_once_the_daily_quota_is_gone(tmp_path):
    """Cached entries still serve, so a run resumed on a later day makes progress
    instead of re-failing everything."""
    inner = FakeProvider(responses=["hello"])
    cached = CachingProvider(inner, cache_dir=tmp_path)
    cached.complete("cached-prompt")
    inner.quota_exhausted = True
    assert cached.complete("new-prompt") is None
    assert cached.complete("cached-prompt") == "hello"


# =============================================================================
# Determinism measurement
# =============================================================================

class _StubSystem:
    def __init__(self, name, by_variant):
        self.name = name
        self.by_variant = by_variant

    def run(self, case_id, variant=""):
        return BaselineResult(case_id, self.by_variant[variant])


def test_determinism_detects_disagreement_across_repeats():
    system = _StubSystem("flaky", {"rep0": "APPROVE", "rep1": "PEND", "rep2": "APPROVE"})
    report = measure_determinism(system, ["C1", "C2"], repeats=3)
    assert report.unstable_cases == 2
    assert report.instability_rate == 1.0


def test_determinism_reports_zero_for_a_stable_system():
    system = _StubSystem("stable", {f"rep{i}": "DENY" for i in range(3)})
    report = measure_determinism(system, ["C1", "C2", "C3"], repeats=3)
    assert report.unstable_cases == 0 and report.instability_rate == 0.0


# =============================================================================
# Quota / retry classification
# =============================================================================

class _Exhausted(Exception):
    pass


ResourceExhausted = type("ResourceExhausted", (Exception,), {})


def test_per_day_quota_is_not_treated_as_transient():
    """Retrying a daily quota rejection wastes attempts and turns a fast, clear
    failure into a slow, confusing one."""
    exc = ResourceExhausted(
        "429 Quota exceeded for metric: generate_content_free_tier_requests, "
        "quota_id: GenerateRequestsPerDayPerProjectPerModel-FreeTier, limit: 20")
    assert _is_daily_quota(exc) is True
    assert _is_transient(exc) is False


def test_per_minute_rate_limit_is_transient():
    exc = ResourceExhausted("429 Too many requests, please retry shortly")
    assert _is_daily_quota(exc) is False
    assert _is_transient(exc) is True


def test_non_transient_error_types_are_not_retried():
    assert _is_transient(ValueError("bad model")) is False


def test_backoff_grows_and_is_jittered():
    import random
    rng = random.Random(0)
    delays = [_sleep_for_attempt(i, rng) for i in range(3)]
    assert delays[0] < delays[1] < delays[2]
    assert all(d > 0 for d in delays)


def test_none_provider_reports_disabled_without_a_key():
    from pa_system.core.llm import NoneProvider
    p = NoneProvider()
    assert p.enabled is False
    assert p.complete("anything") is None
    assert p.quota_exhausted is False
