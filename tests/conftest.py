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

import pytest

# NOTE: src/ is put on the path by pyproject.toml's `[tool.pytest.ini_options]
# pythonpath = ["src"]`, not by a sys.path hack here. pytest applies that before
# collection, so `import pa_system` works in every test module whether or not the
# package has been pip-installed.

# NOTE: the pinned reference "now" for temporal criteria lives in the agent as
# CORPUS_AS_OF (date 2026-07-08). Tests import it from there so there is a single
# source of truth and recency checks never drift with the wall clock.


@pytest.fixture(scope="session")
def none_llm():
    """An LLM provider forced to 'none' — rules-only, deterministic."""
    from pa_system.core.llm import get_llm_provider
    return get_llm_provider("none")


@pytest.fixture(scope="session")
def _index_built():
    """Build the vector index ONCE per session (the expensive part: embedding 17
    chunks with a model that must first be downloaded). Skips dependent tests if
    the model or Chroma is unavailable, rather than failing them."""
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
        return True
    except Exception as e:  # pragma: no cover - environment dependent
        pytest.skip(f"index build unavailable (model/network?): {e}")


@pytest.fixture
def built_index(_index_built):
    """A LIVE Chroma collection handle, fetched fresh for each test.

    Deliberately function-scoped even though the build behind it is session-scoped.
    The fixture used to be session-scoped and hand out the same Collection OBJECT to
    every test — but `reset_collection()` (called by conftest itself and by
    tests/test_retrieval.py) drops and recreates the collection, which invalidates
    every previously-issued handle. Tests that went through `retrieve()` never
    noticed, because that fetches its own handle; the first test to use the
    fixture's object directly failed with "Collection <uuid> does not exist", and
    only when the suite ran in full order.

    Returning a fresh handle per test removes the ordering dependency entirely
    while keeping the one-build-per-session cost.
    """
    from pa_system.rag import vector_store
    return vector_store.get_collection()
