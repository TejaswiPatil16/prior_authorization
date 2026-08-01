"""
ui/app.py  —  the demo / viva interface
---------------------------------------
    pip install -e ".[ui]"
    streamlit run ui/app.py

A pure RENDERING LAYER over `contracts.AuthorizationResult`. It contains no
clinical logic, no thresholds, and no decision-making: everything it shows is a
field the pipeline already produced. That is the point — if this app had to compute
anything to be presentable, the structured result would not be as complete as the
project claims.

WHY IT EXISTS: "explainability is structural" is hard to convey by reading JSON.
The claim is that a decision decomposes into criterion verdicts, each tied to a
policy provision and the specific FHIR evidence that settled it, with genuine
uncertainty surfaced instead of hidden. This shows exactly that, per case, in one
screen — and lets an examiner pick any of the 262 available cases and compare the
system's answer to the independently-derived expected one.

HONESTY IN THE UI. Two labels here are deliberately unflattering:
  * `evidence_completeness` is presented as an evidence measure, NOT a confidence
    or a probability, because the calibration study measured AUROC = 0.472 against
    correctness (chance). A demo that showed "94% confident" would misrepresent the
    system to the one audience most likely to believe it.
  * Rejected LLM rephrases are shown, not hidden. A suppressed hallucination is
    evidence the guard works.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

# Path shim: after `pip install -e .` this is a no-op. Kept so the app also runs
# from a bare clone — same rationale as scripts/_bootstrap.py, inlined because
# Streamlit executes this file directly rather than importing it as part of a
# package.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    try:
        import pa_system  # noqa: F401
    except ImportError:
        sys.path.insert(0, str(_ROOT / "src"))

from pa_system.core.config import settings  # noqa: E402
from pa_system.core.contracts import Outcome, Verdict  # noqa: E402
from pa_system.core.llm import get_llm_provider  # noqa: E402
from pa_system.eval import dataset  # noqa: E402
from pa_system.graph import build_graph, run_case_graph  # noqa: E402
from pa_system.graph.workflow import PipelineFailure  # noqa: E402

st.set_page_config(page_title="Prior Authorization — decision explorer",
                   page_icon="🩺", layout="wide")

DEMO_DIR = str(Path(settings.project_root) / "data" / "fhir")
EVAL_DIR = str(dataset.DEFAULT_DIR)

OUTCOME_COLOR = {
    Outcome.APPROVE: "#1a7f37",
    Outcome.DENY: "#b42318",
    Outcome.PEND: "#b54708",
}
VERDICT_BADGE = {
    Verdict.MET: ("MET", "#1a7f37"),
    Verdict.NOT_MET: ("NOT MET", "#b42318"),
    Verdict.INDETERMINATE: ("INDETERMINATE", "#b54708"),
    Verdict.NOT_APPLICABLE: ("N/A — conditional", "#6b7280"),
}


# =============================================================================
# Cached resources
# =============================================================================

@st.cache_resource(show_spinner="Compiling the pipeline graph…")
def _graph(llm_name: str, model: str = ""):
    """One compiled graph per (provider, model) pair.

    `cache_resource` matters: Streamlit re-executes this whole script on every
    interaction, and rebuilding the LangGraph (plus reloading the embedding model)
    per click would make the demo unusable.

    `model` is part of the cache key, not decoration: two runs of the same
    provider on different models are different experiments, and returning the
    first one's compiled graph for the second would silently answer with the
    wrong model.
    """
    provider = get_llm_provider(llm_name, model=model or None)
    return provider, build_graph(llm=provider)


@st.cache_data(show_spinner=False)
def _index(data_dir: str) -> list[dict]:
    path = Path(data_dir) / "cases_index.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _policy_text(source_file: str) -> str:
    path = Path(settings.policies_dir) / source_file
    return path.read_text(encoding="utf-8") if path.exists() else ""


# =============================================================================
# Small render helpers
# =============================================================================

def _badge(text: str, color: str, small: bool = False) -> str:
    size = "0.72rem" if small else "0.8rem"
    return (f"<span style='background:{color};color:#fff;padding:2px 8px;"
            f"border-radius:10px;font-size:{size};font-weight:600;"
            f"white-space:nowrap'>{text}</span>")


def _outcome_header(result, expected: str | None):
    d = result.decision
    color = OUTCOME_COLOR[d.outcome]
    match = ""
    if expected:
        ok = expected == d.outcome.value
        match = _badge("matches expected" if ok else f"EXPECTED {expected}",
                       "#1a7f37" if ok else "#b42318", small=True)
    st.markdown(
        f"<div style='border-left:6px solid {color};padding:12px 18px;"
        f"background:rgba(127,127,127,0.08);border-radius:6px'>"
        f"<div style='font-size:1.9rem;font-weight:700;color:{color}'>"
        f"{d.outcome.value}</div>"
        f"<div style='opacity:0.85;margin-top:4px'>Rule fired: "
        f"<code>{d.precedence_rule}</code> &nbsp; {match}</div></div>",
        unsafe_allow_html=True)


def _completeness_metric(d):
    col1, col2 = st.columns([1, 3])
    with col1:
        st.metric("Evidence completeness", f"{d.evidence_completeness:.2f}")
    with col2:
        # This caption is the honest framing, and it is not optional. See the
        # module docstring: the score does not predict correctness.
        st.caption(
            f"**Not a confidence score and not a probability.** "
            f"{d.completeness_basis}. Measured AUROC against decision correctness "
            f"is 0.472 — i.e. chance — so this indicates how much of the decision "
            f"rests on determinate evidence, nothing more. "
            f"`calibrated={d.calibrated}`.")


def _criterion_table(criteria):
    if not criteria:
        st.info("No criteria were evaluated for this request.")
        return
    for c in criteria:
        label, color = VERDICT_BADGE[c.verdict]
        head = (f"{c.criterion_label} — {c.policy_id}"
                f"{'' if c.required else '  (not required)'}")
        with st.expander(head, expanded=c.verdict in
                         (Verdict.NOT_MET, Verdict.INDETERMINATE)):
            st.markdown(f"{_badge(label, color)} &nbsp; "
                        f"<code>method={c.method}</code> &nbsp; "
                        f"<code>certainty={c.certainty:.2f}</code>",
                        unsafe_allow_html=True)
            st.markdown(f"**Rationale.** {c.rationale or '—'}")

            st.markdown("**Policy provision (the rule):**")
            st.code(c.criterion_text.strip(), language=None)

            if c.evidence_used:
                st.markdown("**FHIR evidence used (the facts):**")
                for item in c.evidence_used:
                    st.markdown(f"- `{item.cite()}`")
            if c.missing_evidence:
                st.markdown("**Missing evidence — why this could not be decided:**")
                for miss in c.missing_evidence:
                    st.markdown(f"- {miss}")
            st.caption(f"Source: {c.policy_id} · {c.criterion_label} · {c.source_file}")


def _structure_panel(d):
    """The criterion-group tree. Only interesting once a policy declares an
    any_of, but showing the conjunctive default too makes the distinction visible
    rather than implicit."""
    declared = ("transcribed from the policy text" if d.structure_declared
                else "not declared — evaluated conjunctively (all criteria required)")
    st.markdown(f"**Coverage structure:** `{d.structure_rule}` — {declared}")
    if d.logic_outline:
        st.code("\n".join(d.logic_outline), language=None)
    st.caption(
        "Criteria are combined by an all_of / any_of tree under three-valued logic. "
        "Real CMS policies are frequently disjunctive (\"at least one of the "
        "indications\"), where flat conjunctive evaluation would invert the answer.")


def _information_request(info):
    st.markdown("### Information request — what would resolve this")
    st.warning(info.reason)
    if info.missing_items:
        st.markdown("**Missing evidence:**")
        for item in info.missing_items:
            st.markdown(f"- {item}")
    if info.unresolved_criteria:
        st.markdown(f"**Unresolved criteria:** "
                    f"{', '.join(f'Criterion {n}' for n in info.unresolved_criteria)}")
    if info.coding_warnings:
        st.markdown("**Unconfirmed coding:**")
        for warn in info.coding_warnings:
            st.markdown(f"- {warn}")
    st.caption("A PEND is not a dead end: every item above traces back to a specific "
               "INDETERMINATE criterion or an unconfirmable coding flag.")


def _coding_panel(coding):
    scope = ", ".join(coding.policy_ids or ([coding.policy_id] if coding.policy_id else []))
    if coding.consistent:
        st.success(f"Coding consistent with {scope or 'the governing policy'}.")
    else:
        for flag in coding.flags:
            renderer = st.error if flag.severity == "error" else st.warning
            renderer(f"**{flag.type}** ({flag.severity}) — {flag.message}")
    st.caption(f"Requested CPT: {', '.join(coding.requested_cpts) or '—'} · "
               f"policy CPTs: {', '.join(coding.policy_cpts) or '—'} · "
               f"covered ICD-10: {', '.join(coding.policy_covered_icd10) or '—'}")


def _retrieval_panel(retrieval):
    st.markdown(f"**Routing method:** `{retrieval.routing_method}`")
    if retrieval.candidate_policies:
        rows = [{"policy": c.policy_id, "title": c.title or "—",
                 "score": round(c.score, 4), "tier": c.tier}
                for c in retrieval.candidate_policies]
        st.dataframe(rows, use_container_width=True, hide_index=True)
    if retrieval.top_matches:
        st.markdown("**Semantic top-k (grounding):**")
        st.dataframe(
            [{"policy": m.chunk.policy_id, "provision": m.chunk.label(),
              "cosine": round(m.score, 4)} for m in retrieval.top_matches],
            use_container_width=True, hide_index=True)
    for note in retrieval.notes:
        st.caption(f"⚠ {note}")


def _explanation_panel(explanation):
    st.text(explanation.text)
    st.caption(f"generated_by = `{explanation.generated_by}` · "
               f"rephrase_attempted = `{explanation.rephrase_attempted}`")
    if explanation.guard_violations:
        # Surfaced deliberately: a rejected rephrase is the guard doing its job.
        st.error("**An LLM rephrase was REJECTED and discarded.** The grounded "
                 "template above was returned instead. Proven violations:")
        for violation in explanation.guard_violations:
            st.markdown(f"- {violation}")
    if explanation.citations:
        with st.expander("Citations"):
            for cite in dict.fromkeys(explanation.citations):
                st.markdown(f"- {cite}")


# =============================================================================
# App
# =============================================================================

st.title("🩺 Prior Authorization — decision explorer")
st.caption("Every field below is produced by the pipeline; this page computes "
           "nothing. Synthetic data only — no real patient information.")

with st.sidebar:
    st.header("Case selection")

    corpus = st.radio(
        "Corpus",
        options=["Demo (7 hand-authored)", "Generated (combinatorial)"],
        help="The demo corpus is the narrated 7-case set. The generated corpus is "
             "the 255-case combinatorial set whose labels come from an independent "
             "oracle.")
    data_dir = DEMO_DIR if corpus.startswith("Demo") else EVAL_DIR
    rows = _index(data_dir)

    if not rows:
        st.error(f"No cases_index.json in {data_dir}. "
                 "Run `python scripts/generate_eval_cases.py`.")
        st.stop()

    outcomes = sorted({r["expected_outcome"] for r in rows})
    wanted = st.multiselect("Filter by expected outcome", outcomes, default=outcomes)
    visible = [r for r in rows if r["expected_outcome"] in wanted] or rows

    case_id = st.selectbox(
        f"Case ({len(visible)} of {len(rows)})",
        [r["case_id"] for r in visible],
        format_func=lambda cid: f"{cid}  ·  "
                                f"{next(r for r in rows if r['case_id'] == cid)['expected_outcome']}")
    row = next(r for r in rows if r["case_id"] == case_id)

    st.divider()
    st.header("Configuration")
    # 'none' is FIRST so it is the default: rules-only is the production
    # configuration and the one every reported number was produced with.
    llm_name = st.selectbox(
        "LLM provider", options=["none", "gemini", "openai"], index=0,
        format_func=lambda n: {
            "none": "none — rules-only (default)",
            "gemini": "gemini",
            "openai": "openai / compatible (Groq, OpenRouter)",
        }[n],
        help="'none' is deterministic, free, and needs no key — it is the "
             "configuration behind every metric in the report. The other two let "
             "the LLM interpret genuinely free-text criteria and rephrase the "
             "explanation, both still constrained: a rule must defer before the "
             "LLM is consulted, and any rephrase is mechanically verified.")

    model = ""
    if llm_name != "none":
        model = st.text_input(
            "Model", value=settings.model_for(llm_name),
            help="Overrides the configured model for this session only. .env is "
                 "not modified.")

    provider, graph = _graph(llm_name, model)
    if llm_name == "none":
        st.caption(f"provider `{provider.name}` · deterministic")
    else:
        st.caption(f"provider `{provider.name}` · model `{provider.model}` · "
                   f"enabled `{provider.enabled}`")
    if llm_name != "none" and not provider.enabled:
        st.warning(f"LLM unavailable — falling back to rules. {provider.last_error}")

    st.divider()
    st.caption(f"expected: **{row['expected_outcome']}**")
    if row.get("variation"):
        st.caption(f"varies: {row['variation']}")
    if row.get("rationale"):
        st.caption(row["rationale"])

# -- run the pipeline -------------------------------------------------------
prev_dir = settings.fhir_dir
settings.fhir_dir = data_dir
try:
    result = run_case_graph(case_id, llm=provider, graph=graph)
except PipelineFailure as failure:
    st.error(f"Pipeline failed at node `{failure.error.node}`: "
             f"{failure.error.error_type}: {failure.error.message}")
    st.stop()
finally:
    settings.fhir_dir = prev_dir

_outcome_header(result, row["expected_outcome"])
st.markdown("")
_completeness_metric(result.decision)
st.markdown(f"**Why.** {result.decision.rationale}")

if result.information_request:
    _information_request(result.information_request)

st.divider()

tabs = st.tabs(["Criteria", "Coverage structure", "Coding", "Retrieval",
                "Explanation", "Request & trace"])

with tabs[0]:
    st.markdown("Each criterion pairs the **policy provision** that states the "
                "requirement with the **FHIR evidence** that settled it. Failed and "
                "undecidable criteria are expanded by default.")
    _criterion_table(result.criteria)

with tabs[1]:
    _structure_panel(result.decision)

with tabs[2]:
    _coding_panel(result.coding)

with tabs[3]:
    _retrieval_panel(result.retrieval)

with tabs[4]:
    _explanation_panel(result.explanation)

with tabs[5]:
    st.markdown("**Request as the pipeline received it:**")
    st.json(result.request.model_dump())
    st.markdown("**Graph node path** (the conditional PEND edge shows as "
                "`pend_review`):")
    st.code(" → ".join(result.trace), language=None)
    with st.expander("Full AuthorizationResult (JSON)"):
        st.json(json.loads(result.model_dump_json()))
