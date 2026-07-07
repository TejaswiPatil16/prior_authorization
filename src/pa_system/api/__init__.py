"""FastAPI service exposing the Prior Authorization pipeline (Phase 4, Part B).

The app is a THIN layer over the compiled LangGraph: it validates input, runs the
graph, and returns the existing pydantic contracts directly (so the OpenAPI schema
and the internal contracts never drift). Import `app` for uvicorn:

    uvicorn pa_system.api.main:app --reload
"""

from pa_system.api.main import app, create_app

__all__ = ["app", "create_app"]
