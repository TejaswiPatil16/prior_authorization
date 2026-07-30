"""
main.py  —  the FastAPI application
-----------------------------------
A thin HTTP layer over the compiled LangGraph. Responsibilities, in order:
  1. validate input at the boundary (case_id known? bundle usable?),
  2. run the pipeline graph,
  3. return the existing typed AuthorizationResult (or a safe error).

DESIGN CHOICES
- Response model is contracts.AuthorizationResult DIRECTLY, so OpenAPI/Swagger is
  generated from the same shapes the agents produce — no drift, no hand-written
  DTOs.
- The compiled graph is built ONCE at startup and reused (app.state.graph);
  requests only seed state and invoke it.
- Handlers are plain `def` (not `async def`): the pipeline is CPU-bound (embedding
  lookup + rule evaluation), and FastAPI runs sync handlers in a threadpool, so
  one slow request never blocks the event loop. This is the "async where it
  matters" trade-off — offload the blocking work rather than fake-async it.
- Errors are explicit: unknown case_id -> 404; unusable bundle -> 422; a captured
  node failure -> 500 with the structured node diagnostic and NO traceback.

OUT OF SCOPE (flagged, per dissertation 4.8): no auth, rate limiting, request
size limits, CORS policy, TLS, or PHI handling — this serves synthetic data only.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException

from pa_system.agents.policy_retrieval import request_from_bundle
from pa_system.api.schemas import (
    AuthorizeRequest,
    CaseSummary,
    ErrorResponse,
    HealthResponse,
)
from pa_system.core.config import settings
from pa_system.core.contracts import AuthorizationResult
from pa_system.core.llm import get_llm_provider
from pa_system.fhir.extractor import extract_evidence
from pa_system.graph.workflow import (
    PipelineFailure,
    build_graph,
    run_case_graph,
    run_request_graph,
)

log = logging.getLogger("pa_system.api")


def _load_cases() -> list[dict]:
    path = Path(settings.fhir_dir) / "cases_index.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def _case_ids() -> set[str]:
    return {c["case_id"] for c in _load_cases()}


def create_app(llm=None) -> FastAPI:
    """Application factory. `llm` overrides the configured provider (tests pass a
    'none' provider for deterministic, free serving)."""
    provider = llm or get_llm_provider()
    app = FastAPI(
        title="Prior Authorization Automation API",
        version="0.4.0",
        description=("Submit a case (synthetic id or FHIR bundle) and receive a "
                     "structured authorization packet: decision + confidence + "
                     "grounded explanation + per-criterion detail with citations. "
                     "Research MVP on synthetic data (dissertation §4.8)."),
    )
    # Compile the graph once; reuse across requests.
    app.state.llm = provider
    app.state.graph = build_graph(llm=provider)

    # ---- liveness -------------------------------------------------------
    @app.get("/health", tags=["meta"])
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            llm_provider=provider.name,
            llm_enabled=provider.enabled,
            cases_available=len(_load_cases()),
        )

    # ---- demo catalogue -------------------------------------------------
    @app.get("/cases", tags=["cases"])
    def list_cases() -> list[CaseSummary]:
        return [
            CaseSummary(
                case_id=c["case_id"],
                requested_service=c["requested_service"]["display"],
                cpt=c["requested_service"]["cpt"],
                expected_outcome=c["expected_outcome"],
            )
            for c in _load_cases()
        ]

    # ---- run one synthetic case ----------------------------------------
    @app.get("/cases/{case_id}", tags=["cases"],
             responses={404: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
    def run_case(case_id: str) -> AuthorizationResult:
        if case_id not in _case_ids():
            raise HTTPException(status_code=404, detail=f"Unknown case_id '{case_id}'.")
        return _guard(lambda: run_case_graph(case_id, llm=provider, graph=app.state.graph))

    # ---- authorize (case_id OR bundle) ---------------------------------
    @app.post("/authorize", tags=["authorize"],
              responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse},
                         500: {"model": ErrorResponse}})
    def authorize(req: AuthorizeRequest) -> AuthorizationResult:
        # Exactly one of case_id / bundle must be supplied.
        if bool(req.case_id) == bool(req.bundle):
            raise HTTPException(status_code=422,
                                detail="Provide exactly one of `case_id` or `bundle`.")
        if req.case_id:
            if req.case_id not in _case_ids():
                raise HTTPException(status_code=404, detail=f"Unknown case_id '{req.case_id}'.")
            return _guard(lambda: run_case_graph(req.case_id, llm=provider, graph=app.state.graph))

        # raw-bundle path
        try:
            request = request_from_bundle(
                req.bundle, requested_service=req.requested_service, cpts=req.cpts)
            evidence = extract_evidence(req.bundle, case_id=request.case_id)
        except (ValueError, KeyError, TypeError) as exc:
            # `from exc` keeps the parse failure as the __cause__ so the server log
            # shows WHERE the bundle was malformed. The 422 body still carries only
            # the message — no traceback reaches the client.
            raise HTTPException(
                status_code=422, detail=f"Invalid FHIR bundle: {exc}") from exc
        return _guard(lambda: run_request_graph(request, evidence, llm=provider, graph=app.state.graph))

    return app


def _guard(run):
    """Execute a graph run, converting a captured PipelineFailure into a safe 500
    (structured node diagnostic, no traceback)."""
    try:
        return run()
    except PipelineFailure as fail:
        log.error("pipeline failure: %s", fail.error.model_dump())
        raise HTTPException(
            status_code=500,
            detail={"error": "pipeline_failed", "node": fail.error.node,
                    "error_type": fail.error.error_type, "message": fail.error.message},
        ) from fail


# Module-level app for uvicorn: `uvicorn pa_system.api.main:app`
app = create_app()
