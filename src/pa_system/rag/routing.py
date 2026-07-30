"""
routing.py
----------
Decide WHICH policy(ies) govern a request. This is a TIERED strategy, not a
hand-maintained CPT lookup, because real requests have multiple codes, unmapped
codes, or codes shared across policies.

Tiers (the firing tier is recorded for audit/metrics):
  cpt_exact       - exactly one policy matches a requested CPT
  cpt_multi       - several policies match -> return ALL candidates
  semantic        - no CPT match (or pure-semantic mode) -> rank ALL policies by
                    cosine similarity of the query to their chunks

We never assume exactly one governing policy: callers get a scored list.
"""

from pa_system.core.config import settings
from pa_system.core.contracts import PARequest, PolicyCandidate
from pa_system.core.policy_index import load_policy_index
from pa_system.rag import vector_store

# Backwards-compatible alias. The catalogue lookup now lives in
# core/policy_index.py so agents no longer import a private helper out of a
# retrieval module — see that file for why. Kept as a name here because routing is
# where the concept was first introduced.
_policy_index = load_policy_index


def _semantic_candidates(collection, query_vec, limit: int = 3,
                         tier: str = "semantic") -> list[PolicyCandidate]:
    """Rank policies by the best-scoring chunk each contributes to the top hits.

    `tier` is passed in rather than hardcoded so each candidate records the tier
    that ACTUALLY produced it. Previously every candidate was stamped "semantic"
    even when `route()` reported "semantic_fallback", so the per-candidate audit
    trail silently lost the distinction between "semantic search was the configured
    strategy" and "CPT routing found nothing and we fell back" — which are very
    different things when analysing a retrieval failure.
    """
    hits = vector_store.query(collection, query_vec, top_k=max(limit * 3, settings.top_k))
    best: dict[str, float] = {}
    titles: dict[str, str] = {}
    for h in hits:
        pid = h.chunk.policy_id
        titles[pid] = h.chunk.policy_title
        if h.score > best.get(pid, -2.0):
            best[pid] = h.score
    ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:limit]
    return [PolicyCandidate(policy_id=p, title=titles.get(p), score=s, tier=tier)
            for p, s in ranked]


def route(request: PARequest, collection, query_vec, mode: str | None = None
          ) -> tuple[list[PolicyCandidate], str]:
    mode = (mode or settings.retrieval_mode).lower()

    # Pure-semantic mode (ablation): skip CPT routing entirely.
    if mode == "semantic":
        return _semantic_candidates(collection, query_vec, tier="semantic"), "semantic"

    # Hybrid mode: try deterministic CPT routing first.
    index = load_policy_index()
    matches = [p for p in index if any(c in p.get("cpt_codes", []) for c in request.cpts)]

    if len(matches) == 1:
        p = matches[0]
        return [PolicyCandidate(policy_id=p["policy_id"], title=p.get("title"),
                                score=1.0, tier="cpt_exact")], "cpt_exact"
    if len(matches) > 1:
        cands = [PolicyCandidate(policy_id=p["policy_id"], title=p.get("title"),
                                 score=1.0, tier="cpt_multi") for p in matches]
        return cands, "cpt_multi"

    # No CPT match: fall back to semantic search across all policies.
    return (_semantic_candidates(collection, query_vec, tier="semantic_fallback"),
            "semantic_fallback")
