"""
policy_index.py  —  the policy catalogue (CPT / ICD-10 coverage per policy)
--------------------------------------------------------------------------
Single source of truth for "which codes does policy X cover", read from
`<policies_dir>/policy_index.json`.

WHY IT WAS EXTRACTED: this lookup lived as a private helper inside
`rag/routing.py`, and `agents/medical_coding.py` reached across layer boundaries to
import `routing._policy_index`. Two problems with that:

  * an agent depended on a RETRIEVAL module's private function, so the leading
    underscore was documenting a boundary that was already being crossed;
  * routing and coding must agree on what a policy covers — if they ever diverged,
    the system could route a request to a policy and then flag its own routing
    decision as a coding error. Sharing one public function makes that
    impossible by construction rather than by convention.

Switching corpora (synthetic -> real CMS) needs no change here: the path comes from
`settings.policies_dir`, so pointing that at `data/policies_real/` is enough.
"""

from __future__ import annotations

import json
from pathlib import Path

from pa_system.core.config import settings


def load_policy_index(policies_dir: str | Path | None = None) -> list[dict]:
    """Every policy record, or [] when the catalogue is absent.

    Returning [] rather than raising is deliberate: a missing catalogue degrades
    routing to pure semantic search and leaves coding unable to assert coverage,
    both of which are recoverable. Raising here would take down the whole pipeline
    for a data-layer problem.
    """
    path = Path(policies_dir or settings.policies_dir) / "policy_index.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def policy_record(policy_id: str, policies_dir: str | Path | None = None) -> dict | None:
    for record in load_policy_index(policies_dir):
        if record.get("policy_id") == policy_id:
            return record
    return None


def policy_codes(policy_id: str | None,
                 policies_dir: str | Path | None = None) -> tuple[list[str], list[str]]:
    """(covered_cpts, covered_icd10) for one policy; ([], []) if unknown."""
    if not policy_id:
        return [], []
    record = policy_record(policy_id, policies_dir)
    if record is None:
        return [], []
    return record.get("cpt_codes", []), record.get("covered_icd10", [])


def codes_for_policies(policy_ids: list[str], policies_dir: str | Path | None = None
                       ) -> tuple[list[str], list[str], dict[str, tuple[list[str], list[str]]]]:
    """Union of covered CPT and ICD-10 codes across SEVERAL candidate policies,
    plus the per-policy breakdown.

    The union exists because the retriever may legitimately return more than one
    candidate policy (contracts.PolicyCandidate is explicit that we never assume
    exactly one governs). Coverage should then be assessed against the candidate
    SET — a code covered by any candidate is covered — rather than against whichever
    policy happened to sort first. The per-policy breakdown is returned so a flag
    can still name which policies were considered.
    """
    cpts: list[str] = []
    icds: list[str] = []
    breakdown: dict[str, tuple[list[str], list[str]]] = {}
    for pid in policy_ids:
        policy_cpts, policy_icds = policy_codes(pid, policies_dir)
        breakdown[pid] = (policy_cpts, policy_icds)
        for code in policy_cpts:
            if code not in cpts:
                cpts.append(code)
        for code in policy_icds:
            if code not in icds:
                icds.append(code)
    return cpts, icds, breakdown
