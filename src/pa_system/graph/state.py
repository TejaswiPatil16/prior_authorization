"""
state.py  —  the single typed state that flows through the graph
----------------------------------------------------------------
One GraphState accumulates each agent's structured output as the run proceeds,
so provenance is preserved end-to-end (the Retrieval Agent's PolicyChunks are
still attached when the Explanation Agent cites them). It is a TypedDict rather
than a pydantic model because LangGraph 0.2.x merges node return-dicts into the
state directly, and TypedDict is the friction-free, well-documented path there;
every VALUE is still a strongly-typed Phase-2/3 contract.

Only `trace` uses a reducer (operator.add) so each node can APPEND its name and
we get an ordered execution path for free — which is exactly what makes the
conditional PEND edge testable ("did pend_review run?"). Every other field is
last-write-wins, which is correct because each node writes a distinct field.
"""

from __future__ import annotations

import operator
from datetime import date
from typing import Annotated, Optional, TypedDict

from pa_system.core.contracts import (
    CodingResult,
    CriterionValidation,
    Decision,
    Explanation,
    FhirEvidence,
    InformationRequest,
    PARequest,
    PipelineError,
    RetrievalResult,
)


class GraphState(TypedDict, total=False):
    """Accumulating pipeline state. `total=False`: fields appear as nodes fill
    them in. Inputs (`request`, `evidence`, `as_of`) are seeded by the runner;
    the rest are produced by nodes."""

    # -- inputs (seeded before the graph runs) --
    request: PARequest
    evidence: FhirEvidence
    as_of: date

    # -- per-agent outputs (one node each) --
    retrieval: RetrievalResult
    criteria: list[CriterionValidation]
    coding: CodingResult
    decision: Decision
    explanation: Explanation

    # -- PEND pathway artifact (only the conditional branch sets this) --
    information_request: Optional[InformationRequest]

    # -- graph-level bookkeeping --
    error: Optional[PipelineError]          # set iff a node raised; halts the run cleanly
    trace: Annotated[list[str], operator.add]  # ordered node path (append reducer)
