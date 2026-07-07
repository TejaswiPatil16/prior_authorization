"""
schemas.py  —  request/response models unique to the HTTP layer
---------------------------------------------------------------
The MAIN response model is the existing contracts.AuthorizationResult — reused
directly so the API schema and the internal contracts can never drift. The models
here only describe things that exist at the HTTP boundary: the /authorize request
envelope, the /cases listing rows, and the health payload.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class AuthorizeRequest(BaseModel):
    """Body for POST /authorize. Provide EITHER `case_id` (run a synthetic case)
    OR `bundle` (an arbitrary FHIR bundle). For a raw bundle without a
    ServiceRequest/DeviceRequest, also pass `cpts` (+ optional `requested_service`)
    so the requested procedure is known — otherwise the request is rejected 422."""

    case_id: Optional[str] = Field(default=None, description="Run a bundled synthetic case by id.")
    bundle: Optional[dict] = Field(default=None, description="A FHIR Bundle (collection) to authorize.")
    requested_service: Optional[str] = Field(default=None, description="Display name of the requested service.")
    cpts: Optional[list[str]] = Field(default=None, description="Requested CPT code(s) if not in the bundle.")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"case_id": "CASE-001"},
                {"bundle": {"resourceType": "Bundle", "type": "collection", "entry": []},
                 "requested_service": "Lumbar spinal fusion", "cpts": ["22612"]},
            ]
        }
    }


class CaseSummary(BaseModel):
    """One row of GET /cases — the demo catalogue of synthetic cases."""

    case_id: str
    requested_service: str
    cpt: str
    expected_outcome: str


class HealthResponse(BaseModel):
    status: str
    llm_provider: str
    llm_enabled: bool
    cases_available: int


class ErrorResponse(BaseModel):
    """Uniform error body (FastAPI wraps it under `detail`)."""

    error: str
    node: Optional[str] = None          # populated for captured pipeline failures
    error_type: Optional[str] = None
