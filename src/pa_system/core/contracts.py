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

import hashlib
from enum import Enum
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
    criterion_no: Optional[int] = None  # the POLICY'S OWN number, for citation
    # Position of this criterion within the policy, assigned by the chunker.
    # UNIQUE where criterion_no is NOT: real LCDs cover several device or service
    # categories and restart numbering for each, so L33822 yields criteria numbered
    # 1,2,1,2,3,4,5 and NCD 220.2 yields 1,2,3,1,2. Keying anything by criterion_no
    # alone silently DISCARDS the earlier duplicate (see core/criteria_logic.py).
    # criterion_no is kept for citations — "Criterion 1" must match what the
    # document says — while criterion_seq provides identity.
    criterion_seq: Optional[int] = None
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
        """Stable, unique primary key in the vector store.

        Uses SHA-1 of the chunk text, NOT Python's builtin `hash()`. `hash()` on a
        str is salted per interpreter process (PEP 456), so the previous
        implementation produced a DIFFERENT id for the same chunk on every run —
        directly contradicting the word "stable" above it. Consequences that were
        latent rather than theoretical:

          * an incremental re-index would insert duplicates instead of upserting,
            because the same chunk arrived under a new key;
          * a chunk id quoted in the dissertation (or in an audit trail) could not
            be resolved again afterwards;
          * two processes sharing one Chroma collection would disagree about
            identity.

        SHA-1 is used as a content fingerprint only — no security property is
        claimed or needed. 8 hex chars gives ~4 billion values, ample for a policy
        corpus, and the policy_id + section prefix keeps ids human-readable.
        """
        suffix = f"crit{self.criterion_no}" if self.criterion_no is not None else self.section
        digest = hashlib.sha1(self.text.encode("utf-8")).hexdigest()[:8]
        return f"{self.policy_id}::{suffix}::{digest}"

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


# =============================================================================
# PHASE 3 CONTRACTS — the four downstream agents
# -----------------------------------------------------------------------------
# Everything below is the typed interface between Clinical Validation, Medical
# Coding, Decision, and Explanation. The two design invariants from Phase 2 hold:
#   1. EXPLAINABILITY IS STRUCTURAL: every verdict carries the exact evidence and
#      the policy provenance that produced it — never an opaque boolean.
#   2. GROUNDING / NO GUESSING: missing or ambiguous evidence is represented
#      explicitly (INDETERMINATE), never coerced into MET/NOT_MET.
# These are the shapes a LangGraph graph will chain in Phase 4 with no glue code.
# =============================================================================


class Verdict(str, Enum):
    """Per-criterion outcome. INDETERMINATE is a first-class citizen: it is what
    the system MUST return when the evidence needed to judge a criterion is
    absent or unreadable. NOT_APPLICABLE marks a criterion whose own text makes
    it conditional and whose condition is not triggered (e.g. a "for non-red-flag
    presentations..." precondition when red-flag/neurological findings ARE
    present) — it is excluded from the required set rather than faked as MET."""

    MET = "MET"
    NOT_MET = "NOT_MET"
    INDETERMINATE = "INDETERMINATE"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class Outcome(str, Enum):
    """The three-way authorization outcome. PEND is a genuine outcome, not a
    fallback: forcing uncertainty into APPROVE/DENY is a design failure."""

    APPROVE = "APPROVE"
    DENY = "DENY"
    PEND = "PEND"


class EvidenceItem(BaseModel):
    """One discrete, citable piece of structured evidence pulled from the FHIR
    bundle. This is the FHIR-side counterpart to PolicyChunk's provenance: a
    conclusion cites BOTH a PolicyChunk (the rule) and EvidenceItem(s) (the
    facts). Values are stored as strings for uniform display; `numeric_value`
    holds the parsed number when the value is quantitative, so rules can compare
    against a threshold without re-parsing."""

    resource_type: str                  # "Condition" | "Procedure" | "Observation" | "MedicationRequest" | "Encounter"
    label: str                          # human concept, e.g. "Conservative therapy duration"
    code: Optional[str] = None          # ICD-10 / CPT when present
    code_system: Optional[str] = None   # "ICD-10" | "CPT"
    value: Optional[str] = None         # stringified value or free-text finding
    numeric_value: Optional[float] = None
    unit: Optional[str] = None
    date: Optional[str] = None          # ISO date (onset/performed/effective/encounter start)
    status: Optional[str] = None

    def cite(self) -> str:
        """Compact human citation for the explanation, e.g.
        'Observation[Conservative therapy duration]=7 months'."""
        head = f"{self.resource_type}[{self.label}]"
        if self.code:
            head += f" {self.code}"
        if self.value is not None:
            head += f"={self.value}" + (f" {self.unit}" if self.unit else "")
        if self.date:
            head += f" ({self.date})"
        return head


class FhirEvidence(BaseModel):
    """The FHIR bundle after deterministic extraction into typed, queryable
    collections. Built ONCE by the extractor; every criterion rule reads from it.
    Query helpers live here (not scattered in agents) so extraction and lookup
    are testable in isolation and every agent asks the same question the same
    way."""

    case_id: str
    conditions: list[EvidenceItem] = Field(default_factory=list)
    procedures: list[EvidenceItem] = Field(default_factory=list)
    observations: list[EvidenceItem] = Field(default_factory=list)
    medications: list[EvidenceItem] = Field(default_factory=list)
    encounters: list[EvidenceItem] = Field(default_factory=list)

    # -- query helpers (pure, deterministic) --
    def conditions_matching(self, code_prefixes: list[str] | None = None,
                            keywords: list[str] | None = None) -> list[EvidenceItem]:
        """Conditions whose ICD-10 code starts with any prefix OR whose display
        contains any keyword (case-insensitive)."""
        out = []
        for c in self.conditions:
            code = (c.code or "")
            disp = (c.value or c.label or "").lower()
            by_code = bool(code_prefixes) and any(code.startswith(p) for p in code_prefixes)
            by_kw = bool(keywords) and any(k.lower() in disp for k in keywords)
            if by_code or by_kw:
                out.append(c)
        return out

    def find_observation(self, *label_keywords: str) -> Optional[EvidenceItem]:
        """First observation whose label contains ALL given keywords
        (case-insensitive). Returns None if absent — the caller turns that into
        INDETERMINATE, never a false negative."""
        for o in self.observations:
            lab = o.label.lower()
            if all(k.lower() in lab for k in label_keywords):
                return o
        return None

    def medications_matching(self, keywords: list[str]) -> list[EvidenceItem]:
        return [m for m in self.medications
                if any(k.lower() in (m.value or m.label or "").lower() for k in keywords)]

    def encounters_matching(self, class_contains: str | None = None) -> list[EvidenceItem]:
        if class_contains is None:
            return list(self.encounters)
        return [e for e in self.encounters
                if class_contains.lower() in (e.value or "").lower()]


class CriterionValidation(BaseModel):
    """Result of judging ONE policy criterion against the FHIR evidence. This is
    the citable unit the Explanation Agent reconstructs from: it names the
    criterion (with provenance), the verdict, HOW the verdict was reached
    (`method`), the exact evidence used, and — when INDETERMINATE — what was
    missing. No opaque verdicts."""

    policy_id: str
    criterion_no: Optional[int] = None
    criterion_label: str                # e.g. "Criterion 2"
    criterion_text: str                 # the retrieved chunk text (grounding)
    source_file: str                    # provenance
    verdict: Verdict
    method: str                         # "numeric" | "coded" | "text" | "conditional" | "llm" | "none"
    certainty: float                    # per-criterion certainty in [0,1] (uncalibrated)
    evidence_used: list[EvidenceItem] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    rationale: str = ""
    required: bool = True               # False once verdict == NOT_APPLICABLE

    @property
    def is_blocking_deny(self) -> bool:
        return self.required and self.verdict == Verdict.NOT_MET

    @property
    def is_blocking_pend(self) -> bool:
        return self.required and self.verdict == Verdict.INDETERMINATE


class CodingFlag(BaseModel):
    """One discrete coding issue. Severity separates 'this definitely breaks
    coverage' (error → can independently DENY) from 'this can't be confirmed'
    (warning → PEND). Carries the codes and provenance so the flag is citable."""

    type: str                           # "cpt_not_covered" | "icd_not_in_record" | "icd_not_covered" | ...
    severity: str                       # "error" | "warning"
    message: str
    codes: list[str] = Field(default_factory=list)
    policy_id: Optional[str] = None


class CodingResult(BaseModel):
    """Output of the Medical Coding Agent. Isolated from clinical validation
    because a coding mismatch can independently cause denial (diss. 1.5, 2.3.3).
    A typed list of flags, not a pass/fail blob."""

    policy_id: Optional[str] = None      # top candidate, for display/back-compat
    # Every candidate policy coverage was assessed against. `policy_cpts` and
    # `policy_covered_icd10` are the UNION across these, because the retriever does
    # not promise exactly one governing policy (see PolicyCandidate) and judging a
    # code against whichever policy sorted first could flag something a sibling
    # candidate plainly covers.
    policy_ids: list[str] = Field(default_factory=list)
    requested_cpts: list[str] = Field(default_factory=list)
    request_icd10: list[str] = Field(default_factory=list)
    policy_cpts: list[str] = Field(default_factory=list)
    policy_covered_icd10: list[str] = Field(default_factory=list)
    flags: list[CodingFlag] = Field(default_factory=list)

    @property
    def has_error(self) -> bool:
        return any(f.severity == "error" for f in self.flags)

    @property
    def has_warning(self) -> bool:
        return any(f.severity == "warning" for f in self.flags)

    @property
    def consistent(self) -> bool:
        return not self.flags


class Decision(BaseModel):
    """Rule-assisted aggregation to APPROVE / DENY / PEND. The `precedence_rule`
    records WHICH deterministic rule fired, so the decision is auditable rather
    than a free-form LLM verdict. `confidence` is an explicitly-defined,
    UNCALIBRATED heuristic (see decision.py) — calibration is a later phase."""

    outcome: Outcome

    # NOT "confidence". This was renamed on the strength of a measurement, not
    # taste: the calibration study (eval/calibration.py, scripts/run_calibration.py)
    # found AUROC = 0.472 against decision correctness — i.e. CHANCE. The score does
    # not predict whether the decision is right, and isotonic recalibration cannot
    # make it do so; it can only collapse the score to the base rate.
    #
    # The reason is structural. The value is the mean per-criterion certainty over
    # the criteria that were RETRIEVED, so it measures how much of the decision
    # rests on determinate evidence — and it is blind to whether the correct
    # criteria were retrieved at all. In the retrieval ablation, where mis-routing
    # is the dominant error mode, a wrong policy still yields criteria that evaluate
    # determinately and the score stays high while the answer is wrong.
    #
    # Calling that "confidence" invites a reader (or a clinician) to treat it as
    # P(correct). It is an evidence-completeness measure and is named as one.
    # `calibrated` is retained and stays False: nothing here is a probability.
    evidence_completeness: float        # [0,1], uncalibrated; NOT P(correct)
    completeness_basis: str             # one line stating exactly how it was computed
    precedence_rule: str                # which rule in the precedence ladder fired
    driving_criteria: list[int] = Field(default_factory=list)   # criterion_no(s) that determined it
    rationale: str = ""
    calibrated: bool = False            # explicit: this is NOT a calibrated probability

    # --- Coverage STRUCTURE (criterion groups; see core/criteria_logic.py) ---
    # Criteria are combined by a per-policy all_of/any_of tree, not a flat "every
    # criterion must pass". These three fields record how that came out, because
    # on a disjunctive policy the structure — not any single criterion — is what
    # carries the decision, and an auditor has to be able to see which.
    #
    # NOTE: typed as plain str/list rather than importing LogicEvaluation, which
    # would make contracts <-> criteria_logic a circular import. criteria_logic
    # depends on the contracts, never the reverse.
    structure_rule: str = ""            # e.g. "any_of:satisfied" | "all_of:failed"
    structure_declared: bool = False    # True = transcribed from the policy text;
                                        # False = conjunctive all_of default
    logic_outline: list[str] = Field(default_factory=list)  # indented tree trace


class Explanation(BaseModel):
    """Human-readable justification. MUST be reconstructable from the structured
    inputs alone — every line ties to a criterion verdict + its policy chunk and
    FHIR evidence. `generated_by` records whether the LLM rephrased it; even when
    it did, it may only rephrase these grounded lines, never add facts."""

    text: str
    criterion_lines: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    generated_by: str = "template"      # "template" | "llm"

    # --- Rephrase audit (see agents/explanation_guard.py) ---
    # A rephrase is only accepted if it provably adds nothing. When the guard
    # rejects one, `generated_by` stays "template" and the proven violations are
    # recorded here — so a suppressed hallucination leaves evidence rather than
    # vanishing silently. Non-empty `guard_violations` with generated_by ==
    # "template" is the signature of a caught fabrication attempt.
    rephrase_attempted: bool = False
    guard_violations: list[str] = Field(default_factory=list)


class InformationRequest(BaseModel):
    """Produced ONLY on the PEND pathway (the conditional edge in Phase-4's graph,
    matching dissertation Figure 2). A PEND is not a dead end: it says exactly
    which evidence is missing so the case can be resolved. This is the citable
    artifact of that branch — every item traces back to an INDETERMINATE
    criterion or an unconfirmed coding flag, never a vague 'needs more info'."""

    reason: str                         # why the case pended
    missing_items: list[str] = Field(default_factory=list)       # concrete evidence gaps
    unresolved_criteria: list[int] = Field(default_factory=list)  # criterion_no(s) still INDETERMINATE
    coding_warnings: list[str] = Field(default_factory=list)     # unconfirmable coding issues


class PipelineError(BaseModel):
    """Captured when a graph node raises. The run ends cleanly carrying THIS
    instead of a half-finished result, so the API can return a safe 500
    diagnostic (which node failed and why) with no stack trace leaking."""

    node: str                           # which graph node failed
    error_type: str                     # exception class name
    message: str                        # str(exception) — safe, no traceback


class AuthorizationResult(BaseModel):
    """Top-level object tying the whole pipeline together for one request:
    retrieval → validation → coding → decision → explanation. This is the shape
    the Phase-4 LangGraph produces (and, equivalently, the Phase-3 manual chain
    in pipeline.py). `information_request` is populated only on PEND."""

    case_id: str
    request: PARequest
    retrieval: RetrievalResult
    criteria: list[CriterionValidation] = Field(default_factory=list)
    coding: CodingResult
    decision: Decision
    explanation: Explanation
    information_request: Optional[InformationRequest] = None
    trace: list[str] = Field(default_factory=list)   # ordered node path (auditability)
