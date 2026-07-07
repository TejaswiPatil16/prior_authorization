"""
Shared test fixtures.

Two tiers of tests, deliberately:
  - RULE / UNIT tests build FhirEvidence straight from the case JSON (no vector
    index, no embedding model) and exercise the digitized criteria, coding,
    decision, and explanation logic directly. Fast, always deterministic.
  - PIPELINE tests need real retrieval, so they depend on `built_index`, which
    builds the Chroma index once per session and SKIPs (not fails) if the
    embedding model/Chroma is unavailable — same policy as the Phase-2 suite.

Everything runs with the LLM forced OFF (rules-only) so results are deterministic
and free regardless of the developer's .env.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# NOTE: the pinned reference "now" for temporal criteria lives in the agent as
# CORPUS_AS_OF (date 2026-07-08). Tests import it from there so there is a single
# source of truth and recency checks never drift with the wall clock.


@pytest.fixture(scope="session")
def none_llm():
    """An LLM provider forced to 'none' — rules-only, deterministic."""
    from pa_system.core.llm import get_llm_provider
    return get_llm_provider("none")


@pytest.fixture(scope="session")
def built_index():
    """Build the vector index once for the session; skip dependent tests if the
    model or Chroma isn't available (offline first run)."""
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
