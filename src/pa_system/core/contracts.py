"""
contracts.py
------------
Typed data contracts (pydantic models) passed between RAG components and, later,
between agents. These are the *interfaces* in your software-engineering sense:
each component declares exactly what it consumes and produces, so the next one
can be built and tested against a stable shape rather than a loose dict.

WHY THIS MATTERS FOR THE DISSERTATION
- "Explainability is structural": every PolicyChunk carries provenance
  (policy_id, section, source_file) so the Explanation Agent can cite WHICH
  criterion and WHICH policy a decision rests on — never an opaque verdict.
- Pydantic validates types at the boundary, so a malformed result fails loudly
  here instead of silently corrupting a downstream agent.
"""

from typing import Optional
from pydantic import BaseModel, Field


class RawPolicy(BaseModel):
    """A policy as it comes out of a loader, BEFORE chunking. This is the seam
    where real CMS HTML/PDF will plug in: a future loader must produce exactly
    this shape (clean UTF-8 `text`) and nothing downstream changes."""

    policy_id: str
    title: str
    policy_type: str                    # "LCD" | "NCD" | "UNKNOWN"
    source_file: str
    text: str                           # clean, plain-text policy body
    cpt_codes: list[str] = Field(default_factory=list)
    covered_icd10: list[str] = Field(default_factory=list)


class PolicyChunk(BaseModel):
    """One self-contained, retrievable unit of policy text (ideally one coverage
    criterion) plus the metadata that lets us route, cite, and audit it."""

    policy_id: str
    policy_title: str
    policy_type: str                    # "LCD" | "NCD"
    section: str                        # "criterion" | "exclusion" | "documentation" | "other"
    criterion_no: Optional[int] = None  # 1,2,3... for numbered criteria; None otherwise
    text: str
    source_file: str                    # provenance
    cpt_codes: list[str] = Field(default_factory=list)
    covered_icd10: list[str] = Field(default_factory=list)

    # --- Auditability: how this chunk was produced (matters once real CMS docs
    #     flow through and we need to know which strategy handled them) ---
    chunk_strategy: str = "marker"      # "marker" | "recursive"
    marker_style: Optional[str] = None  # "criterion"|"numbered"|"lettered"|"bullet"|"prose"|"recursive"
    has_conditional_logic: bool = False # heuristic: contains if/unless/except/and-or

    def chunk_id(self) -> str:
        """Stable, unique primary key in the vector store."""
        suffix = f"crit{self.criterion_no}" if self.criterion_no is not None else self.section
        return f"{self.policy_id}::{suffix}::{abs(hash(self.text)) % 100000}"

    def label(self) -> str:
        """Human label for citations/printing, e.g. 'Criterion 2'."""
        if self.section == "criterion" and self.criterion_no is not None:
            return f"Criterion {self.criterion_no}"
        return self.section.capitalize()

    def embedding_text(self) -> str:
        """Text we actually embed. We PREPEND policy context so a chunk retrieved
        in isolation still encodes which policy it belongs to — this measurably
        improves retrieval and makes citations self-describing."""
        return f"[{self.policy_id} · {self.policy_title} · {self.label()}] {self.text}"


class RetrievedChunk(BaseModel):
    """A PolicyChunk returned by a search, with its similarity score."""

    chunk: PolicyChunk
    score: float                        # cosine similarity in [-1, 1]; higher = closer


class PolicyCandidate(BaseModel):
    """A policy the router thinks might govern a request, with a score and the
    tier that produced it. We return a LIST of these — never assume exactly one
    governing policy, because real requests can map to several (or none)."""

    policy_id: str
    title: Optional[str] = None
    score: float                        # 1.0 for exact CPT match; cosine for semantic
    tier: str                           # "cpt_exact" | "cpt_multi" | "semantic"


class PARequest(BaseModel):
    """Input to the Policy Retrieval Agent. `cpts` is a LIST to handle real
    requests that carry multiple procedure codes. `clinical_text` is built
    deterministically from the FHIR bundle in Phase 2 (no LLM); a richer
    LLM-written summary can replace it later via this same field."""

    case_id: str
    cpts: list[str] = Field(default_factory=list)
    requested_service: str
    icd10: list[str] = Field(default_factory=list)
    clinical_text: str                  # the query string we embed


class RetrievalResult(BaseModel):
    """Output of the Policy Retrieval Agent. Carries BOTH:
    - applicable_criteria / applicable_provisions: discrete, citable units of the
      candidate policies (COMPLETENESS — the Decision Agent must check every one).
    - top_matches: the semantic top-k with scores (GROUNDING — which provisions
      the patient's facts most relate to)."""

    request: PARequest
    candidate_policies: list[PolicyCandidate] = Field(default_factory=list)
    routing_method: str                 # which tier fired
    applicable_criteria: list[PolicyChunk] = Field(default_factory=list)
    applicable_provisions: list[PolicyChunk] = Field(default_factory=list)  # criteria + exclusion + documentation
    top_matches: list[RetrievedChunk] = Field(default_factory=list)
    oversize_policies: list[str] = Field(default_factory=list)  # exceeded max_criteria_inline
    notes: list[str] = Field(default_factory=list)              # human-readable audit notes

    @property
    def governing_policy_id(self) -> Optional[str]:
        """Convenience: the top candidate, or None. Kept as a property so callers
        that legitimately need ONE policy can ask, without the model pretending
        there is always exactly one."""
        return self.candidate_policies[0].policy_id if self.candidate_policies else None
