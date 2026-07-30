"""LangGraph orchestration for the Prior Authorization pipeline (Phase 4).

The five existing agents are wired into a stateful graph; nothing in here
duplicates agent logic — each node is a thin adapter. Public surface:

    build_graph(llm, as_of)   -> compiled StateGraph
    run_case_graph(case_id)   -> AuthorizationResult (synthetic case, incl. retrieval)
    run_request_graph(...)    -> AuthorizationResult (arbitrary request + bundle)
    export_mermaid()          -> str (graph diagram for the dissertation)
"""

from pa_system.graph.workflow import (
    build_graph,
    export_mermaid,
    run_case_graph,
    run_request_graph,
)

__all__ = ["build_graph", "export_mermaid", "run_case_graph", "run_request_graph"]
