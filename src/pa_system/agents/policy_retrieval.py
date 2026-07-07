"""
policy_retrieval.py  —  Agent 1 of 5: the Policy Retrieval Agent (RAG)
---------------------------------------------------------------------
Given a PA request, return the relevant policy criteria WITH provenance so
downstream agents reason over grounded, citable text instead of guessing.

This agent is a THIN ORCHESTRATOR over the rag/ building blocks:
  route()  -> tiered policy routing (rag.routing)
  Stage B  -> semantic top-k for GROUNDING (which provisions relate to the facts)
  Stage A  -> all provisions of candidate policies for COMPLETENESS

It performs NO LLM calls and makes NO decision — deciding APPROVE/DENY/PEND is
the Decision Agent's job (a later phase). Keeping that boundary clean is what
makes each agent independently testable.

INPUT ASSUMPTION: PARequest.clinical_text is already clean text. In Phase 2 it
is built deterministically from the FHIR bundle (request_from_case); a richer
LLM-written summary can replace it later via the same field.
"""

import json
from pathlib import Path

from pa_system.core.config import settings
from pa_system.core.contracts import PARequest, RetrievalResult
from pa_system.rag import routing, vector_store
from pa_system.rag.embedder import embed_query


def request_from_case(case_id: str) -> PARequest:
    """Build a PARequest from a synthetic FHIR case. Deterministic, no LLM:
    the query text = requested service + the bundle's documented diagnoses."""
    fhir_dir = Path(settings.fhir_dir)
    cases = json.loads((fhir_dir / "cases_index.json").read_text(encoding="utf-8"))
    case = next(c for c in cases if c["case_id"] == case_id)
    bundle = json.loads((fhir_dir / case["file"]).read_text(encoding="utf-8"))

    diagnoses, icd10 = [], []
    for entry in bundle.get("entry", []):
        r = entry.get("resource", {})
        if r.get("resourceType") == "Condition":
            coding = r.get("code", {}).get("coding", [{}])[0]
            if coding.get("display"):
                diagnoses.append(coding["display"])
            if coding.get("code"):
                icd10.append(coding["code"])

    service = case["requested_service"]["display"]
    dx = "; ".join(diagnoses) if diagnoses else "none documented"
    return PARequest(
        case_id=case_id,
        cpts=[case["requested_service"]["cpt"]],
        requested_service=service,
        icd10=icd10,
        clinical_text=f"{service}. Diagnoses: {dx}.",
    )


def _scan_bundle(bundle: dict) -> tuple[list[str], list[str], list[str], str | None]:
    """Pull (diagnoses, icd10, order_cpts, order_display) out of a bundle in one
    pass. Conditions give the diagnoses; ServiceRequest/DeviceRequest give the
    requested procedure code(s)."""
    diagnoses, icd10, order_cpts = [], [], []
    order_display: str | None = None
    for entry in bundle.get("entry", []):
        r = entry.get("resource", {})
        coding = r.get("code", {}).get("coding", [{}])[0]
        rtype = r.get("resourceType")
        if rtype == "Condition":
            if coding.get("display"):
                diagnoses.append(coding["display"])
            if coding.get("code"):
                icd10.append(coding["code"])
        elif rtype in ("ServiceRequest", "DeviceRequest"):
            if coding.get("code"):
                order_cpts.append(coding["code"])
            order_display = order_display or coding.get("display")
    return diagnoses, icd10, order_cpts, order_display


def request_from_bundle(bundle: dict, case_id: str = "submitted",
                        requested_service: str | None = None,
                        cpts: list[str] | None = None) -> PARequest:
    """Build a PARequest from an in-memory FHIR bundle (the API's raw-bundle path).
    Same deterministic construction as request_from_case, but the requested
    procedure is NOT in a synthetic index, so it comes from one of:
      1. explicit `requested_service`/`cpts` passed by the caller, or
      2. a ServiceRequest / DeviceRequest resource in the bundle carrying a CPT.
    If neither yields a procedure code we raise ValueError — the API turns that
    into a 422 rather than guessing a service. (Real FHIR always carries the
    requested item as a ServiceRequest/DeviceRequest; the synthetic bundles keep
    it in cases_index.json, hence the explicit-override path for demos.)"""
    diagnoses, icd10, order_cpts, order_display = _scan_bundle(bundle)
    cpts = cpts or order_cpts
    service = requested_service or order_display
    if not cpts:
        raise ValueError(
            "Cannot determine the requested procedure: supply `cpts` (and "
            "`requested_service`) or include a ServiceRequest/DeviceRequest with a "
            "CPT code in the bundle.")
    service = service or f"Requested procedure {cpts[0]}"
    dx = "; ".join(diagnoses) if diagnoses else "none documented"
    return PARequest(
        case_id=case_id,
        cpts=cpts,
        requested_service=service,
        icd10=icd10,
        clinical_text=f"{service}. Diagnoses: {dx}.",
    )


def retrieve(request: PARequest, mode: str | None = None, top_k: int | None = None) -> RetrievalResult:
    mode = mode or settings.retrieval_mode
    top_k = top_k or settings.top_k
    collection = vector_store.get_collection()

    # Embed the query ONCE; routing and grounding both use it.
    query_vec = embed_query(request.clinical_text)

    # --- Routing (tiered) ---
    candidates, method = routing.route(request, collection, query_vec, mode=mode)
    candidate_ids = [c.policy_id for c in candidates]

    # --- Stage B: semantic top-k for grounding (scoped to candidates if known) ---
    where = {"policy_id": {"$in": candidate_ids}} if candidate_ids else None
    if where and len(candidate_ids) == 1:
        where = {"policy_id": candidate_ids[0]}  # single-key form (no $in needed)
    top_matches = vector_store.query(collection, query_vec, top_k, where=where)

    # --- Stage A: completeness — ALL provisions of each candidate policy ---
    applicable_criteria, applicable_provisions, oversize, notes = [], [], [], []
    for pid in candidate_ids:
        criteria = vector_store.get_chunks(collection, pid, sections=["criterion"])
        provisions = vector_store.get_chunks(
            collection, pid, sections=["criterion", "exclusion", "documentation"])
        applicable_criteria.extend(criteria)
        applicable_provisions.extend(provisions)

        # Scale guard: a real policy with dozens of criteria shouldn't be dumped
        # downstream as one blob — flag it for hierarchical / human-in-the-loop.
        if len(criteria) > settings.max_criteria_inline:
            oversize.append(pid)
            notes.append(
                f"{pid}: {len(criteria)} criteria exceed inline limit "
                f"({settings.max_criteria_inline}) — needs hierarchical/HITL handling.")
        # TODO Phase 3: nested conditional logic ("if A then B unless C") is only
        # FLAGGED here, not resolved. Flat criteria handling is insufficient when
        # this fires; the Decision Agent must interpret the conditional structure.
        if any(c.has_conditional_logic for c in provisions):
            notes.append(
                f"{pid}: conditional logic detected (if/unless/and-or) — "
                f"flat criteria evaluation may be insufficient.")

    return RetrievalResult(
        request=request,
        candidate_policies=candidates,
        routing_method=method,
        applicable_criteria=applicable_criteria,
        applicable_provisions=applicable_provisions,
        top_matches=top_matches,
        oversize_policies=oversize,
        notes=notes,
    )
