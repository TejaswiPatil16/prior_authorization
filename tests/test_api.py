"""
API tests via FastAPI's TestClient. The app is created with the LLM forced OFF
so responses are deterministic and free. These assert the happy paths return
well-formed authorization packets and that the error paths (404/422) behave.

Depends on `built_index` for the endpoints that actually run retrieval.
"""

import json
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from pa_system.api.main import create_app

ROOT = Path(__file__).resolve().parents[1]


def _cases():
    return json.loads((ROOT / "data" / "fhir" / "cases_index.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def client(none_llm):
    return TestClient(create_app(llm=none_llm))


# ---- meta / catalogue (no retrieval needed) -------------------------------

def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["llm_provider"] == "none" and body["llm_enabled"] is False
    assert body["cases_available"] == 7


def test_list_cases(client):
    r = client.get("/cases")
    assert r.status_code == 200
    rows = r.json()
    assert len(rows) == 7
    assert {row["case_id"] for row in rows} == {c["case_id"] for c in _cases()}
    assert all({"requested_service", "cpt", "expected_outcome"} <= row.keys() for row in rows)


def test_openapi_and_swagger_render(client):
    assert client.get("/openapi.json").status_code == 200
    assert client.get("/docs").status_code == 200            # Swagger UI HTML


# ---- error paths ----------------------------------------------------------

def test_unknown_case_returns_404(client):
    r = client.get("/cases/CASE-999")
    assert r.status_code == 404
    assert "Unknown case_id" in r.json()["detail"]


def test_authorize_requires_exactly_one_input(client):
    assert client.post("/authorize", json={}).status_code == 422                       # neither
    both = client.post("/authorize", json={"case_id": "CASE-001",
                                           "bundle": {"resourceType": "Bundle", "entry": [{}]}})
    assert both.status_code == 422                                                      # both

def test_authorize_unusable_bundle_returns_422(client):
    """A bundle with no ServiceRequest and no explicit CPT can't be authorized."""
    r = client.post("/authorize", json={"bundle": {"resourceType": "Bundle",
                                                   "type": "collection", "entry": []}})
    assert r.status_code == 422
    assert "requested procedure" in r.json()["detail"].lower()


def test_authorize_unknown_case_id_returns_404(client):
    assert client.post("/authorize", json={"case_id": "CASE-999"}).status_code == 404


# ---- happy paths (need the vector index) ----------------------------------

@pytest.mark.parametrize("case", _cases(), ids=lambda c: c["case_id"])
def test_run_case_endpoint_matches_expected(case, client, built_index):
    r = client.get(f"/cases/{case['case_id']}")
    assert r.status_code == 200
    body = r.json()
    assert body["decision"]["outcome"] == case["expected_outcome"]
    # well-formed packet: decision + confidence + grounded explanation + criteria
    assert 0.0 <= body["decision"]["evidence_completeness"] <= 1.0
    assert body["explanation"]["text"]
    assert body["explanation"]["citations"]
    assert body["criteria"]
    assert body["trace"][0] == "retrieve" and body["trace"][-1] == "explain"


def test_authorize_by_case_id(client, built_index):
    r = client.post("/authorize", json={"case_id": "CASE-002"})
    assert r.status_code == 200
    assert r.json()["decision"]["outcome"] == "DENY"


def test_authorize_pend_packet_includes_information_request(client, built_index):
    r = client.post("/authorize", json={"case_id": "CASE-007"})
    assert r.status_code == 200
    body = r.json()
    assert body["decision"]["outcome"] == "PEND"
    assert body["information_request"] is not None
    assert body["information_request"]["missing_items"]


def test_authorize_raw_bundle_with_explicit_service(client, built_index):
    """Raw-bundle path: supply the CGM bundle + explicit CPT, expect a real packet."""
    bundle = json.loads((ROOT / "data" / "fhir" / "CASE-006.json").read_text(encoding="utf-8"))
    r = client.post("/authorize", json={"bundle": bundle,
                                        "requested_service": "Continuous glucose monitoring setup",
                                        "cpts": ["95250"]})
    assert r.status_code == 200
    assert r.json()["decision"]["outcome"] == "APPROVE"
