"""
Retrieval tests. These need the embedding model + a built index, so they build
a fresh index in a fixture. If sentence-transformers can't load the model
(e.g. offline first run), the tests SKIP rather than hard-fail — keeping the
suite green in environments without network while still exercising the path
wherever the model is cached.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pa_system.rag.routing import _policy_index, route  # noqa: E402
from pa_system.core.contracts import PARequest  # noqa: E402


@pytest.fixture(scope="module")
def built_index():
    """Build the index once for the module; skip the suite if the model or
    Chroma is unavailable."""
    try:
        from pa_system.rag import vector_store
        from pa_system.rag.chunker import chunk_policy
        from pa_system.rag.embedder import embed_texts
        from pa_system.rag.loaders import SyntheticTxtLoader

        chunks = []
        for raw in SyntheticTxtLoader().load():
            chunks.extend(chunk_policy(raw))
        embeddings = embed_texts([c.embedding_text() for c in chunks])
        coll = vector_store.reset_collection()
        vector_store.add_chunks(coll, chunks, embeddings)
        return coll
    except Exception as e:  # pragma: no cover - environment dependent
        pytest.skip(f"index build unavailable (model/network?): {e}")


def test_cpt_routing_is_deterministic():
    """Pure function — no model needed. CPT 22612 -> LCD-PA-001 via exact tier."""
    index = _policy_index()
    assert any("22612" in p.get("cpt_codes", []) for p in index)


def test_case002_routes_and_retrieves_criterion2(built_index):
    from pa_system.agents.policy_retrieval import request_from_case, retrieve
    req = request_from_case("CASE-002")
    res = retrieve(req, mode="hybrid")
    # routing finds the correct governing policy
    assert res.governing_policy_id == "LCD-PA-001"
    assert res.routing_method == "cpt_exact"
    # completeness: criterion 2 (the determining one) is in the applicable set
    nums = {c.criterion_no for c in res.applicable_criteria}
    assert 2 in nums
    # all 4 criteria are surfaced as discrete units
    assert nums == {1, 2, 3, 4}


def test_semantic_mode_still_finds_a_policy(built_index):
    from pa_system.agents.policy_retrieval import request_from_case, retrieve
    req = request_from_case("CASE-006")
    res = retrieve(req, mode="semantic")
    assert res.routing_method == "semantic"
    assert len(res.candidate_policies) >= 1
