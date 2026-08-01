"""
Regression tests for the defects found in code review.

Each test names the defect it prevents returning. Several were latent rather than
visible — nothing failed because of them — which is exactly why they need tests
rather than just fixes.
"""

import subprocess
import sys
from datetime import date

from pa_system.agents.criteria_rules import _within_months
from pa_system.core.contracts import PolicyChunk
from pa_system.core.policy_index import (
    codes_for_policies,
    load_policy_index,
    policy_codes,
)

AS_OF = date(2026, 7, 8)


def _chunk(text="criterion text", policy_id="LCD-PA-001", no=1):
    return PolicyChunk(
        policy_id=policy_id, policy_title="T", policy_type="LCD",
        section="criterion", criterion_no=no, text=text,
        source_file=f"{policy_id}.txt")


# =============================================================================
# 1. chunk_id must be stable ACROSS PROCESSES
# =============================================================================

def test_chunk_id_is_deterministic_within_a_process():
    assert _chunk().chunk_id() == _chunk().chunk_id()


def test_chunk_id_is_stable_across_separate_interpreters():
    """The real defect. `hash()` on a str is salted per process (PEP 456), so the
    previous implementation returned a different id for the same chunk on every
    run — which would make an incremental re-index insert duplicates and make a
    quoted chunk id unresolvable later. A same-process check cannot catch this;
    it needs two interpreters.
    """
    code = (
        "import sys; sys.path.insert(0, 'src');"
        "from pa_system.core.contracts import PolicyChunk;"
        "print(PolicyChunk(policy_id='LCD-PA-001', policy_title='T',"
        " policy_type='LCD', section='criterion', criterion_no=1,"
        " text='criterion text', source_file='f.txt').chunk_id())"
    )
    runs = set()
    for _ in range(3):
        proc = subprocess.run([sys.executable, "-c", code],
                              capture_output=True, text=True, check=True)
        runs.add(proc.stdout.strip())
    assert len(runs) == 1, f"chunk_id differs across processes: {runs}"


def test_chunk_id_distinguishes_different_text_but_not_identical_text():
    assert _chunk("a").chunk_id() != _chunk("b").chunk_id()
    assert _chunk("a").chunk_id() == _chunk("a").chunk_id()


def test_chunk_id_stays_human_readable():
    """Provenance is the point of the id, so the policy and criterion must remain
    legible without a lookup."""
    cid = _chunk(policy_id="NCD-PA-003", no=4).chunk_id()
    assert cid.startswith("NCD-PA-003::crit4::")


# =============================================================================
# 2. Future-dated evidence must not satisfy a recency window
# =============================================================================

def test_recent_date_is_within_window():
    assert _within_months(date(2026, 5, 1), 12, AS_OF) is True


def test_old_date_is_outside_window():
    assert _within_months(date(2024, 5, 1), 12, AS_OF) is False


def test_missing_date_is_undecidable():
    assert _within_months(None, 12, AS_OF) is None


def test_future_date_is_undecidable_rather_than_recent():
    """Previously returned True ("still counts as recent"). An event dated after the
    request is a data-quality defect, and accepting it means an impossible date can
    satisfy a recency requirement. Refusing to judge sends the case to PEND."""
    assert _within_months(date(2027, 1, 1), 12, AS_OF) is None
    assert _within_months(date(2026, 7, 9), 12, AS_OF) is None


def test_boundary_dates_are_inclusive():
    assert _within_months(date(2025, 7, 1), 12, AS_OF) is True    # exactly 12 months
    assert _within_months(date(2025, 6, 1), 12, AS_OF) is False   # 13 months


# =============================================================================
# 3. The policy catalogue is a public, shared module
# =============================================================================

def test_policy_index_loads_the_synthetic_catalogue():
    index = load_policy_index()
    assert {r["policy_id"] for r in index} == {"LCD-PA-001", "LCD-PA-002", "NCD-PA-003"}


def test_policy_codes_returns_both_code_sets():
    cpts, icds = policy_codes("LCD-PA-001")
    assert "22612" in cpts and "M43.16" in icds


def test_policy_codes_is_empty_for_an_unknown_policy():
    assert policy_codes("LCD-PA-999") == ([], [])
    assert policy_codes(None) == ([], [])


def test_routing_and_coding_share_one_catalogue_function():
    """They must agree on what a policy covers, or the system could route a request
    to a policy and then flag its own routing as a coding error.

    Asserted against the real names in both modules. This previously compared
    `routing._policy_index`, a backwards-compatible alias that no production code
    used — so the test passed by checking that a deprecated name still pointed
    somewhere, which is not the invariant anyone cares about. The alias is gone;
    what matters is that the routing agent and the coding agent read the SAME
    catalogue, and that is what is checked here.
    """
    from pa_system.agents import medical_coding
    from pa_system.core import policy_index
    from pa_system.rag import routing

    assert routing.load_policy_index is load_policy_index
    assert medical_coding.codes_for_policies is policy_index.codes_for_policies


def test_missing_catalogue_degrades_to_empty_rather_than_raising(tmp_path):
    assert load_policy_index(tmp_path) == []


# =============================================================================
# 4. Coverage is assessed against ALL candidate policies
# =============================================================================

def test_codes_for_policies_unions_across_candidates():
    """contracts.PolicyCandidate promises we never assume exactly one governing
    policy; the coding agent used to read only the top one."""
    cpts, icds, breakdown = codes_for_policies(["LCD-PA-001", "LCD-PA-002"])
    assert "22612" in cpts and "72148" in cpts        # from both policies
    assert "M43.16" in icds and "M54.16" in icds
    assert set(breakdown) == {"LCD-PA-001", "LCD-PA-002"}


def test_codes_for_policies_deduplicates_shared_codes():
    """M51.16 is covered by both LCD-PA-001 and LCD-PA-002."""
    _, icds, _ = codes_for_policies(["LCD-PA-001", "LCD-PA-002"])
    assert icds.count("M51.16") == 1


def test_codes_for_policies_handles_an_empty_candidate_list():
    assert codes_for_policies([]) == ([], [], {})


def test_coding_result_records_every_candidate_considered():
    from pa_system.agents.medical_coding import MedicalCodingAgent
    from pa_system.core.contracts import (
        FhirEvidence,
        PARequest,
        PolicyCandidate,
        RetrievalResult,
    )
    request = PARequest(case_id="X", cpts=["22612"], requested_service="s",
                        icd10=[], clinical_text="t")
    retrieval = RetrievalResult(
        request=request, routing_method="cpt_multi",
        candidate_policies=[
            PolicyCandidate(policy_id="LCD-PA-001", score=1.0, tier="cpt_multi"),
            PolicyCandidate(policy_id="LCD-PA-002", score=1.0, tier="cpt_multi"),
        ])
    result = MedicalCodingAgent().validate(request, retrieval, FhirEvidence(case_id="X"))
    assert result.policy_ids == ["LCD-PA-001", "LCD-PA-002"]
    assert result.policy_id == "LCD-PA-001"          # top candidate, for display
    # CPT 22612 belongs to LCD-PA-001, so the union must NOT flag it even though
    # LCD-PA-002 does not cover it.
    assert not any(f.type == "cpt_not_covered" for f in result.flags)


# =============================================================================
# 5. The firing routing tier is recorded on each candidate
# =============================================================================

def test_semantic_fallback_tier_is_recorded_on_candidates(built_index):
    """route() reported "semantic_fallback" while stamping every candidate
    "semantic", so the per-candidate audit trail lost the distinction between the
    configured strategy and a fallback after CPT routing found nothing."""
    from pa_system.core.contracts import PARequest
    from pa_system.rag.embedder import embed_query
    from pa_system.rag.routing import route

    request = PARequest(case_id="X", cpts=["00000"],   # unmapped CPT -> fallback
                        requested_service="lumbar fusion",
                        clinical_text="Lumbar spinal fusion. Diagnoses: spondylolisthesis.")
    candidates, method = route(request, built_index, embed_query(request.clinical_text))
    assert method == "semantic_fallback"
    assert candidates, "fallback must still produce candidates"
    assert all(c.tier == "semantic_fallback" for c in candidates)


def test_pure_semantic_mode_records_the_semantic_tier(built_index):
    from pa_system.core.contracts import PARequest
    from pa_system.rag.embedder import embed_query
    from pa_system.rag.routing import route

    request = PARequest(case_id="X", cpts=["22612"], requested_service="lumbar fusion",
                        clinical_text="Lumbar spinal fusion. Diagnoses: spondylolisthesis.")
    candidates, method = route(request, built_index,
                               embed_query(request.clinical_text), mode="semantic")
    assert method == "semantic"
    assert all(c.tier == "semantic" for c in candidates)


def test_cpt_exact_tier_is_recorded(built_index):
    from pa_system.core.contracts import PARequest
    from pa_system.rag.embedder import embed_query
    from pa_system.rag.routing import route

    request = PARequest(case_id="X", cpts=["22612"], requested_service="lumbar fusion",
                        clinical_text="Lumbar spinal fusion.")
    candidates, method = route(request, built_index, embed_query(request.clinical_text))
    assert method == "cpt_exact"
    assert candidates[0].tier == "cpt_exact"


# =============================================================================
# 6. `as_of` in graph state is live, not dead
# =============================================================================

def test_graph_reads_as_of_from_state(built_index, none_llm):
    """The field existed but nothing read it — the closure always won, so a caller's
    per-request reference date was silently ignored. A real deployment evaluates
    recency against the request date.

    CASE-001's confirming imaging is ~2 months before CORPUS_AS_OF. Seeding a much
    later `as_of` pushes it outside the 12-month window, which must change the
    outcome. If `as_of` were still dead, the outcome would not move."""
    from pa_system.agents.policy_retrieval import request_from_case
    from pa_system.fhir.extractor import evidence_for_case
    from pa_system.graph.workflow import build_graph, run_request_graph

    request = request_from_case("CASE-001")
    evidence = evidence_for_case("CASE-001")
    graph = build_graph(llm=none_llm)

    baseline = run_request_graph(request, evidence, llm=none_llm, graph=graph)
    assert baseline.decision.outcome.value == "APPROVE"

    much_later = run_request_graph(request, evidence, llm=none_llm, graph=graph,
                                   as_of=date(2030, 1, 1))
    assert much_later.decision.outcome.value != "APPROVE", (
        "seeding a later as_of must age the imaging out of its recency window")
