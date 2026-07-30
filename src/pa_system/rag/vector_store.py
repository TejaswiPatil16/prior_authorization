"""
vector_store.py
---------------
Thin wrapper over ChromaDB (local, free, in-process, persisted to disk). One job:
store chunk embeddings + metadata, and answer "which chunks are nearest to this
query vector". We set the collection to COSINE space (Chroma defaults to L2),
which is the correct metric for normalized sentence embeddings.

Metadata stored per chunk is what enables hybrid routing (filter by policy_id /
section BEFORE semantic ranking) and full provenance for citations.
"""

import logging

import chromadb

from pa_system.core.config import settings
from pa_system.core.contracts import PolicyChunk, RetrievedChunk

# ChromaDB 0.5.x logs "Failed to send telemetry event ..." on every call due to
# a posthog version mismatch. It's harmless but floods the console (ugly in a
# live demo). Silence the telemetry logger at import time.
logging.getLogger("chromadb.telemetry").setLevel(logging.CRITICAL)


def _client():
    # anonymized_telemetry=False silences ChromaDB's telemetry, which otherwise
    # spams "Failed to send telemetry event" lines (a known posthog version
    # mismatch in chromadb 0.5.x). Harmless, but noisy in a live demo.
    return chromadb.PersistentClient(
        path=settings.chroma_dir,
        settings=chromadb.Settings(anonymized_telemetry=False),
    )


def get_collection():
    return _client().get_or_create_collection(
        name=settings.collection_name, metadata={"hnsw:space": "cosine"})


def reset_collection():
    """Drop and recreate the collection so a rebuild never accumulates stale or
    duplicate chunks (idempotent build)."""
    client = _client()
    try:
        client.delete_collection(settings.collection_name)
    except Exception:
        pass
    return client.get_or_create_collection(
        name=settings.collection_name, metadata={"hnsw:space": "cosine"})


def _to_meta(c: PolicyChunk) -> dict:
    # Chroma metadata values must be scalars; store code lists comma-joined and
    # use -1 as the "no criterion number" sentinel (None is not allowed).
    return {
        "policy_id": c.policy_id, "policy_title": c.policy_title, "policy_type": c.policy_type,
        "section": c.section, "criterion_no": c.criterion_no if c.criterion_no is not None else -1,
        "cpt_codes": ",".join(c.cpt_codes), "covered_icd10": ",".join(c.covered_icd10),
        "source_file": c.source_file, "chunk_strategy": c.chunk_strategy,
        "marker_style": c.marker_style or "", "has_conditional_logic": c.has_conditional_logic,
    }


def _from_meta(meta: dict, document: str) -> PolicyChunk:
    cno = meta.get("criterion_no", -1)
    return PolicyChunk(
        policy_id=meta["policy_id"], policy_title=meta["policy_title"], policy_type=meta["policy_type"],
        section=meta["section"], criterion_no=None if cno in (-1, None) else int(cno),
        text=document, source_file=meta["source_file"],
        cpt_codes=meta["cpt_codes"].split(",") if meta.get("cpt_codes") else [],
        covered_icd10=meta["covered_icd10"].split(",") if meta.get("covered_icd10") else [],
        chunk_strategy=meta.get("chunk_strategy", "marker"),
        marker_style=meta.get("marker_style") or None,
        has_conditional_logic=bool(meta.get("has_conditional_logic", False)),
    )


def add_chunks(collection, chunks: list[PolicyChunk], embeddings: list[list[float]]):
    collection.add(
        ids=[c.chunk_id() for c in chunks],
        embeddings=embeddings,
        documents=[c.text for c in chunks],
        metadatas=[_to_meta(c) for c in chunks],
    )


def query(collection, query_vec: list[float], top_k: int, where: dict | None = None) -> list[RetrievedChunk]:
    res = collection.query(query_embeddings=[query_vec], n_results=top_k, where=where)
    out = []
    for meta, doc, dist in zip(res["metadatas"][0], res["documents"][0], res["distances"][0], strict=False):
        # Chroma cosine "distance" = 1 - cosine_similarity → recover similarity.
        out.append(RetrievedChunk(chunk=_from_meta(meta, doc), score=1.0 - dist))
    return out


def get_chunks(collection, policy_id: str, sections: list[str] | None = None) -> list[PolicyChunk]:
    """Fetch stored chunks for a policy (no vector search) — used for the
    deterministic completeness set. Optionally filter to certain sections."""
    where = {"policy_id": policy_id}
    if sections:
        where = {"$and": [{"policy_id": policy_id}, {"section": {"$in": sections}}]}
    res = collection.get(where=where)
    chunks = [_from_meta(m, d) for m, d in zip(res["metadatas"], res["documents"], strict=False)]
    # Stable order: criteria by number first, then other sections.
    chunks.sort(key=lambda c: (c.criterion_no if c.criterion_no is not None else 999, c.section))
    return chunks


def policy_ids(collection) -> list[str]:
    res = collection.get()
    return sorted({m["policy_id"] for m in res["metadatas"]})
