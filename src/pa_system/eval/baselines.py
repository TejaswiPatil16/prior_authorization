"""
baselines.py  —  the systems being compared
-------------------------------------------
The project's implicit claim is that agentic decomposition with rules-first
grounding beats handing the problem to an LLM. Nothing in the repository tested
that. This module builds the comparators so the claim becomes measurable.

    B1  llm_only        every policy document + the whole FHIR bundle -> ONE call
    B2  rag_single      retrieved top-k chunks + the bundle          -> ONE call
    B3  agentic         the 5-agent pipeline, rules-first (LLM off)

B1 gets NO retrieval: all three policy documents are pasted into the prompt
(4.9 KB total, comfortably in context) and the model must work out for itself
which one governs. That is the honest "just use an LLM" baseline.

B2 gets retrieval but no decomposition, no digitised rules, no precedence ladder —
isolating what the AGENT ARCHITECTURE contributes over and above RAG. Comparing
only B1 against B3 would confound retrieval with decomposition and let us claim
credit for the wrong component.

-----------------------------------------------------------------------------
FAIRNESS TO THE BASELINES (the first thing an examiner will probe)

A comparison against a deliberately weakened baseline proves nothing, so B1 and B2
are given every advantage that does not amount to handing them the answer:

  * The SAME three-way framing, including the instruction that PEND is a correct
    answer when evidence is missing. Without that they would be forced into a
    binary and would lose on a technicality of prompt design rather than on
    capability.
  * An explicit output schema (JSON) plus a worked description of each label, so
    parse failures reflect model behaviour rather than an underspecified request.
  * temperature=0.0 — the greedy, most-reproducible setting.
  * The same evidence B3 sees. B2 receives the retriever's own top-k, so its
    grounding is identical to the agentic system's.
  * Requests for citations in the same structured form the agentic system emits,
    so citation validity is measured on equal terms.

If B1/B2 still lose, it is not because they were set up to.

-----------------------------------------------------------------------------
WHAT IS MEASURED BEYOND ACCURACY

  citation validity  Every cited (policy_id, criterion_no) is checked against the
                     criteria that actually exist. A confident verdict citing
                     "Criterion 7" of a four-criterion policy is a fabricated
                     justification, and it is invisible to an accuracy score. This
                     is the metric that speaks directly to the project's
                     explainability claim: B3 CANNOT fail it (its citations are
                     constructed from retrieved chunks), so any non-zero rate for
                     B1/B2 is a structural difference, not a tuning gap.

  determinism        The same case is re-run N times under distinct cache variants
                     (genuine separate API calls). Any disagreement across repeats
                     at temperature 0 is reported. B3 is deterministic by
                     construction; showing that an LLM baseline is not is a
                     substantive argument for the architecture in a setting where
                     the same request must yield the same authorisation twice.

  unparseable        Responses that yield no usable label are counted, never
                     silently coerced to PEND. Coercing them would flatter the
                     baseline on the PEND class while hiding a reliability failure.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from pa_system.agents.policy_retrieval import request_from_case, retrieve
from pa_system.core.config import settings
from pa_system.core.llm import LLMProvider
from pa_system.fhir.extractor import evidence_for_case
from pa_system.graph import build_graph, run_case_graph

VALID_OUTCOMES = {"APPROVE", "DENY", "PEND"}

# =============================================================================
# Shared prompt scaffolding
# =============================================================================

SYSTEM_PROMPT = """You are a Medicare prior-authorization reviewer. You decide whether a \
requested service is authorized, using ONLY the coverage policy text and the patient \
record provided. You never assume facts that are not documented.

Return exactly one of three outcomes:
  APPROVE - every coverage criterion that applies is satisfied by documented evidence.
  DENY    - a required criterion is clearly and definitively NOT satisfied, or the
            coded diagnosis/procedure is outside what the policy covers.
  PEND    - the evidence needed to judge a required criterion is MISSING, undated, or
            ambiguous. PEND is a correct and expected answer, not a fallback. Choose it
            whenever you would otherwise have to guess. Do not force a decision.

Reply with ONLY a JSON object, no prose and no markdown fence:
{"outcome": "APPROVE|DENY|PEND",
 "cited_criteria": [{"policy_id": "<id>", "criterion_no": <int>}],
 "reason": "<one sentence>"}

`cited_criteria` must list the criteria your decision actually rests on. Cite only
criteria that appear verbatim in the policy text given to you."""


def _bundle_block(case_id: str) -> str:
    """Render the record as the same typed evidence citations the agents use, so no
    system is advantaged or disadvantaged by JSON formatting noise."""
    ev = evidence_for_case(case_id)
    items = (ev.conditions + ev.observations + ev.medications
             + ev.procedures + ev.encounters)
    if not items:
        return "(no clinical resources documented in the record)"
    return "\n".join(f"- {i.cite()}" for i in items)


def _request_block(case_id: str) -> str:
    req = request_from_case(case_id)
    return (f"Requested service: {req.requested_service}\n"
            f"Requested CPT code(s): {', '.join(req.cpts) or 'none'}\n"
            f"Diagnosis codes on the request: {', '.join(req.icd10) or 'none'}")


def all_policy_text() -> str:
    """Every policy document, concatenated. B1's whole context."""
    parts = []
    for path in sorted(Path(settings.policies_dir).glob("*.txt")):
        parts.append(f"--- {path.stem} ---\n{path.read_text(encoding='utf-8').strip()}")
    return "\n\n".join(parts)


# =============================================================================
# Response parsing
# =============================================================================

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.MULTILINE)


@dataclass
class BaselineResult:
    case_id: str
    outcome: str                       # a VALID_OUTCOME, or "UNPARSEABLE"/"ERROR"
    cited: list[tuple[str, int]] = field(default_factory=list)
    reason: str = ""
    raw: str = ""
    latency_s: float = 0.0
    parse_error: str | None = None


def parse_response(case_id: str, raw: str | None, latency: float = 0.0) -> BaselineResult:
    """Parse a model reply into a BaselineResult.

    Lenient about presentation (markdown fences, surrounding prose) but STRICT
    about the label: an unrecognised outcome becomes "UNPARSEABLE" rather than
    being mapped to PEND. Mapping it to PEND would credit the baseline with the
    project's own safety behaviour for what is really a formatting failure.
    """
    if raw is None:
        return BaselineResult(case_id, "ERROR", latency_s=latency,
                              parse_error="no response (provider returned None)")

    text = _FENCE.sub("", raw).strip()
    payload = None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        # Fall back to the first {...} block if the model wrapped it in prose.
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                payload = json.loads(match.group(0))
            except json.JSONDecodeError:
                payload = None

    if not isinstance(payload, dict):
        return BaselineResult(case_id, "UNPARSEABLE", raw=raw, latency_s=latency,
                              parse_error="response was not a JSON object")

    outcome = str(payload.get("outcome", "")).strip().upper()
    if outcome not in VALID_OUTCOMES:
        return BaselineResult(case_id, "UNPARSEABLE", raw=raw, latency_s=latency,
                              parse_error=f"outcome {outcome!r} not in {sorted(VALID_OUTCOMES)}")

    cited: list[tuple[str, int]] = []
    for entry in payload.get("cited_criteria") or []:
        if not isinstance(entry, dict):
            continue
        pid = str(entry.get("policy_id", "")).strip()
        try:
            no = int(entry.get("criterion_no"))
        except (TypeError, ValueError):
            continue
        if pid:
            cited.append((pid, no))

    return BaselineResult(case_id, outcome, cited=cited,
                          reason=str(payload.get("reason", ""))[:400],
                          raw=raw, latency_s=latency)


# =============================================================================
# B1 — LLM only
# =============================================================================


class LLMOnlyBaseline:
    name = "B1_llm_only"
    description = "All policy documents + full record in one prompt. No retrieval."

    def __init__(self, llm: LLMProvider):
        self.llm = llm
        self._policies = None

    def prompt_for(self, case_id: str) -> str:
        if self._policies is None:
            self._policies = all_policy_text()
        return (f"COVERAGE POLICIES (all policies in the corpus; determine yourself "
                f"which applies):\n{self._policies}\n\n"
                f"AUTHORIZATION REQUEST:\n{_request_block(case_id)}\n\n"
                f"PATIENT RECORD:\n{_bundle_block(case_id)}\n\n"
                f"Decide the outcome.")

    def run(self, case_id: str, variant: str = "") -> BaselineResult:
        prompt = self.prompt_for(case_id)
        start = time.perf_counter()
        raw = _call(self.llm, prompt, variant)
        return parse_response(case_id, raw, time.perf_counter() - start)


# =============================================================================
# B2 — RAG + a single LLM call
# =============================================================================


class RagSingleCallBaseline:
    name = "B2_rag_single"
    description = "Retriever's top-k chunks + full record in one prompt. No agents."

    def __init__(self, llm: LLMProvider, top_k: int | None = None):
        self.llm = llm
        self.top_k = top_k

    def prompt_for(self, case_id: str) -> str:
        # Uses the project's OWN retriever, so B2's grounding is identical to what
        # the agentic pipeline receives. The difference under test is purely the
        # reasoning architecture on top.
        result = retrieve(request_from_case(case_id), top_k=self.top_k)
        chunks = result.applicable_provisions or [rc.chunk for rc in result.top_matches]
        rendered = "\n\n".join(
            f"[{c.policy_id} · {c.label()}] {c.text}" for c in chunks)
        candidates = ", ".join(c.policy_id for c in result.candidate_policies) or "none"
        return (f"RETRIEVED COVERAGE PROVISIONS (candidate policies: {candidates}; "
                f"routing: {result.routing_method}):\n{rendered or '(nothing retrieved)'}\n\n"
                f"AUTHORIZATION REQUEST:\n{_request_block(case_id)}\n\n"
                f"PATIENT RECORD:\n{_bundle_block(case_id)}\n\n"
                f"Decide the outcome.")

    def run(self, case_id: str, variant: str = "") -> BaselineResult:
        prompt = self.prompt_for(case_id)
        start = time.perf_counter()
        raw = _call(self.llm, prompt, variant)
        return parse_response(case_id, raw, time.perf_counter() - start)


# =============================================================================
# B3 — the agentic pipeline
# =============================================================================


class AgenticPipeline:
    name = "B3_agentic"
    description = "5-agent rules-first pipeline through the compiled LangGraph."

    def __init__(self, llm: LLMProvider, graph=None):
        self.llm = llm
        self.graph = graph or build_graph(llm=llm)

    def run(self, case_id: str, variant: str = "") -> BaselineResult:
        start = time.perf_counter()
        try:
            result = run_case_graph(case_id, llm=self.llm, graph=self.graph)
        except Exception as exc:  # noqa: BLE001 - recorded, never counted as a wrong label
            return BaselineResult(case_id, "ERROR", latency_s=time.perf_counter() - start,
                                  parse_error=f"{type(exc).__name__}: {exc}")
        # Citations are RECONSTRUCTED from the structured result, not parsed from
        # prose — which is precisely why this system cannot fabricate one.
        cited = [(c.policy_id, c.criterion_no)
                 for c in result.criteria
                 if c.criterion_no is not None
                 and c.criterion_no in set(result.decision.driving_criteria)]
        return BaselineResult(
            case_id, result.decision.outcome.value, cited=cited,
            reason=result.decision.rationale[:400],
            latency_s=time.perf_counter() - start)


def _call(llm: LLMProvider, prompt: str, variant: str) -> str | None:
    """Call a provider, passing `variant` only to a cache-aware provider."""
    try:
        return llm.complete(prompt, system=SYSTEM_PROMPT, temperature=0.0,
                            variant=variant)  # type: ignore[call-arg]
    except TypeError:
        return llm.complete(prompt, system=SYSTEM_PROMPT, temperature=0.0)


# =============================================================================
# Citation validity
# =============================================================================


def valid_criteria_index() -> dict[str, set[int]]:
    """{policy_id: {criterion numbers that actually exist}} from the indexed chunks.

    Built from the same chunker the pipeline uses, so "does this criterion exist"
    is answered against the real corpus rather than a hand-kept list.
    """
    from pa_system.rag.chunker import chunk_policy
    from pa_system.rag.loaders import SyntheticTxtLoader

    index: dict[str, set[int]] = {}
    for raw in SyntheticTxtLoader().load():
        for chunk in chunk_policy(raw):
            if chunk.section == "criterion" and chunk.criterion_no is not None:
                index.setdefault(chunk.policy_id, set()).add(chunk.criterion_no)
    return index


@dataclass
class CitationAudit:
    total_citations: int = 0
    valid: int = 0
    unknown_policy: int = 0
    nonexistent_criterion: int = 0
    results_with_any_bad_citation: int = 0
    results_with_no_citation: int = 0
    scored_results: int = 0
    examples: list[str] = field(default_factory=list)

    @property
    def invalid(self) -> int:
        return self.unknown_policy + self.nonexistent_criterion

    @property
    def citation_precision(self) -> float:
        return self.valid / self.total_citations if self.total_citations else 0.0

    @property
    def fabrication_rate(self) -> float:
        """Share of decided results carrying at least one fabricated citation —
        the per-decision view, which is what a reviewer would actually encounter."""
        return (self.results_with_any_bad_citation / self.scored_results
                if self.scored_results else 0.0)


def audit_citations(results: list[BaselineResult],
                    index: dict[str, set[int]] | None = None) -> CitationAudit:
    idx = index if index is not None else valid_criteria_index()
    audit = CitationAudit()
    for r in results:
        if r.outcome not in VALID_OUTCOMES:
            continue          # no decision -> nothing to justify
        audit.scored_results += 1
        if not r.cited:
            audit.results_with_no_citation += 1
            continue
        bad = False
        for pid, no in r.cited:
            audit.total_citations += 1
            if pid not in idx:
                audit.unknown_policy += 1
                bad = True
                if len(audit.examples) < 10:
                    audit.examples.append(f"{r.case_id}: unknown policy {pid!r}")
            elif no not in idx[pid]:
                audit.nonexistent_criterion += 1
                bad = True
                if len(audit.examples) < 10:
                    audit.examples.append(
                        f"{r.case_id}: {pid} has no Criterion {no} "
                        f"(valid: {sorted(idx[pid])})")
            else:
                audit.valid += 1
        if bad:
            audit.results_with_any_bad_citation += 1
    return audit


# =============================================================================
# Determinism
# =============================================================================


@dataclass
class DeterminismReport:
    system: str
    cases: int
    repeats: int
    unstable_cases: int = 0
    examples: list[str] = field(default_factory=list)

    @property
    def instability_rate(self) -> float:
        return self.unstable_cases / self.cases if self.cases else 0.0


def measure_determinism(system, case_ids: list[str], repeats: int = 3) -> DeterminismReport:
    """Re-run each case `repeats` times under DISTINCT cache variants.

    Distinct variants are essential: reusing one would serve the same cached
    response every time and report perfect determinism for any system at all.
    """
    report = DeterminismReport(system=system.name, cases=len(case_ids), repeats=repeats)
    for case_id in case_ids:
        seen = []
        for i in range(repeats):
            seen.append(system.run(case_id, variant=f"rep{i}").outcome)
        if len(set(seen)) > 1:
            report.unstable_cases += 1
            if len(report.examples) < 10:
                report.examples.append(f"{case_id}: {seen}")
    return report
