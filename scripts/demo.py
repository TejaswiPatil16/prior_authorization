"""
demo.py
-------
Narrated, presenter-friendly walkthrough of the WHOLE 5-agent prior-authorization
pipeline. One clean command for a live demo: it walks the story in beats with
section banners, plain-English narration, and Enter-to-advance pauses.

Three acts, eleven beats:

  ACT I — Agent 1: Policy Retrieval (grounding)
    1. build the index          4. robust to MESSY real CMS structure
    2. retrieve one request     5. honest metrics + hybrid-vs-semantic ablation
    3. grounding, not deciding

  ACT II — Agents 2–5 turn grounded criteria into a decision (spotlight case)
    6. Clinical Validation      8. Decision (APPROVE / DENY / PEND)
    7. Medical Coding           9. Explanation (grounded, cited)

  ACT III — orchestration
    10. the conditional PEND edge (InformationRequest)
    11. the compiled LangGraph on ALL cases (7/7 vs ground truth)

Everything runs rules-only (LLM_PROVIDER forced to 'none'): deterministic, free,
and reproducible on any machine — no API key needed.

Run from the project root (inside the venv):
    python scripts/demo.py                 # paused, presenter mode
    python scripts/demo.py --no-pause      # runs straight through (rehearsal/CI)
    python scripts/demo.py --case CASE-002 # spotlight a different case (beats 2 & 6-9)
"""

import argparse
import json
import os
import sys
from pathlib import Path

import _bootstrap  # noqa: F401  — puts src/ on sys.path when not pip-installed

from pa_system.agents.policy_retrieval import request_from_case, retrieve
from pa_system.core.config import settings
from pa_system.core.contracts import RawPolicy, Verdict
from pa_system.core.llm import get_llm_provider
from pa_system.graph import build_graph, run_case_graph
from pa_system.rag import evaluation, vector_store
from pa_system.rag.chunker import MarkerChunkStrategy, chunk_policy
from pa_system.rag.embedder import embed_texts
from pa_system.rag.loaders import SyntheticTxtLoader

NO_PAUSE = False


# ---- tiny cross-platform styling (falls back to plain text) ----------------
def _enable():
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleMode(ctypes.windll.kernel32.GetStdHandle(-11), 7)
        except Exception:
            return "", "", "", ""
    if not sys.stdout.isatty():
        return "", "", "", ""
    return "\033[1;36m", "\033[2m", "\033[1;32m", "\033[0m"

BOLD, DIM, GREEN, RESET = _enable()


def banner(title: str):
    print(f"\n{BOLD}{'─' * 70}{RESET}")
    print(f"{BOLD} {title}{RESET}")
    print(f"{BOLD}{'─' * 70}{RESET}")


def say(text: str):
    """Presenter narration (dim) — the line you read aloud."""
    print(f"{DIM}   {text}{RESET}")


def pause():
    if not NO_PAUSE:
        try:
            input(f"{DIM}   [Enter ▸]{RESET}")
        except EOFError:
            pass


# A deliberately MESSY, real-CMS-style policy: numbered items, lettered
# sub-criteria, bullets, "and/or" logic and an "unless" conditional — none of it
# in the clean synthetic "Criterion N:" format.
MESSY_POLICY = """COVERAGE INDICATIONS, LIMITATIONS, AND/OR MEDICAL NECESSITY

The service is considered reasonable and necessary when the following are met:

1. The beneficiary has a documented diagnosis confirmed by imaging, and
   a. the imaging was performed within the prior 12 months, and
   b. the findings correlate with the clinical presentation.
2. Conservative management has been attempted for a sufficient duration, unless
   contraindicated, including:
   - physical therapy
   - pharmacologic management
3. The beneficiary must have a functional deficit documented by a validated tool.

EXCLUSIONS
The service is not covered when performed solely for screening purposes.
"""


def beat_intro():
    banner("Prior Authorization — full 5-agent pipeline (RAG → decision)")
    say("A prior-auth request arrives. Five agents turn it into a decision:")
    say("  1 Policy Retrieval    → find the EXACT coverage criteria (grounding)")
    say("  2 Clinical Validation → judge each criterion vs the FHIR evidence")
    say("  3 Medical Coding      → independent CPT / ICD coverage check")
    say("  4 Decision            → APPROVE / DENY / PEND by an auditable rule ladder")
    say("  5 Explanation         → a grounded, cited justification")
    say("Everything below runs rules-only: deterministic, free, no API key.")
    say("ACT I covers Agent 1; ACT II covers 2-5; ACT III wires them as a graph.")
    pause()


def beat_build():
    banner("ACT I · Beat 1 — Build the index (load → chunk → embed → store)")
    policies = SyntheticTxtLoader().load()
    chunks = []
    for raw in policies:
        cs = chunk_policy(raw)
        crit = sum(c.section == "criterion" for c in cs)
        chunks.extend(cs)
        print(f"   {raw.policy_id}: {len(cs)} chunks ({crit} criteria)")
    embeddings = embed_texts([c.embedding_text() for c in chunks])
    coll = vector_store.reset_collection()
    vector_store.add_chunks(coll, chunks, embeddings)
    print(f"   {GREEN}→ {coll.count()} semantic chunks indexed locally (free, on-CPU).{RESET}")
    say("One criterion per chunk — clean boundaries are why retrieval is accurate.")
    pause()


def _show_case(case_id: str):
    req = request_from_case(case_id)
    expected = _expected().get(case_id, "?")
    res = retrieve(req, mode="hybrid")
    print(f"\n   {BOLD}{case_id}{RESET}  (ground-truth decision: {expected})")
    print(f"   query   : {req.clinical_text}")
    cand = ", ".join(f"{c.policy_id}[{c.tier} {c.score:.2f}]" for c in res.candidate_policies)
    print(f"   routing : {res.routing_method} → {cand}")
    print("   top semantic matches (grounding):")
    for rc in res.top_matches:
        mark = GREEN if rc is res.top_matches[0] else ""
        print(f"     {mark}{rc.score:5.2f}{RESET}  {rc.chunk.label():13s} {rc.chunk.text[:60]}...")
    print(f"   completeness (ALL criteria surfaced): "
          f"{[c.label() for c in res.applicable_criteria]}")
    for note in res.notes:
        print(f"   {DIM}⚠ {note}{RESET}")
    return res


def beat_retrieve(case_id: str):
    banner(f"ACT I · Beat 2 — Retrieve for one request  ({case_id})")
    _show_case(case_id)
    say("Routing found the policy from the CPT code; semantic search ranked the")
    say("criteria; and EVERY criterion is surfaced because coverage needs them all.")
    pause()


def beat_grounding_not_deciding():
    banner("ACT I · Beat 3 — Retrieval is grounding, not deciding")
    say("CASE-002 (DENY) and CASE-003 (PEND) share the SAME request text...")
    _show_case("CASE-002")
    _show_case("CASE-003")
    say("→ Retrieval is identical. The difference is in the EVIDENCE, which the")
    say("  next agent evaluates. Phase 2 correctly stops at grounded criteria.")
    pause()


def beat_real_cms():
    banner("ACT I · Beat 4 — Robust to MESSY real CMS structure")
    say("Real LCD/NCD docs use numbered lists, lettered sub-items, bullets,")
    say("'and/or' logic — not my tidy format. Chunking a realistic messy policy:")
    raw = RawPolicy(policy_id="LCD-REAL-X", title="Realistic Messy Policy",
                    policy_type="LCD", source_file="messy.txt", text=MESSY_POLICY)
    for c in MarkerChunkStrategy().chunk(raw):
        flag = f" {DIM}[conditional]{RESET}" if c.has_conditional_logic else ""
        print(f"   {c.label():12s} ({c.marker_style}): {c.text[:64]}...{flag}")
    say("→ Each numbered criterion stays whole (sub-items a/b kept together),")
    say("  the 'unless' conditional is flagged, exclusions split out. Swapping in")
    say("  real CMS docs is a RE-INDEX, not a rewrite — only the loader changes.")
    pause()


def beat_metrics():
    banner("ACT I · Beat 5 — Honest metrics + hybrid-vs-semantic ablation")
    print(f"   {DIM}⚠ {evaluation.SYNTHETIC_CAVEAT}{RESET}")
    for mode in ("hybrid", "semantic"):
        m = evaluation.evaluate(mode)
        print(f"   {mode:9s} | routing={m['routing_accuracy']:.0%}  "
              f"recall@{settings.top_k}={m['recall_at_k']:.0%}  "
              f"MRR={m['mrr']:.2f}  completeness={m['completeness_cover']:.0%}")
    say("Hybrid beats pure-semantic on recall → CPT routing earns its place.")
    say("recall<100% but completeness=100%: a thin query ranks the diagnosis")
    say("criterion first, yet the completeness guarantee still catches the rest.")
    pause()


# ===========================================================================
# ACT II — Agents 2–5: from grounded criteria to a decision (spotlight case)
# The whole AuthorizationResult is produced ONCE (run_case_graph) and each beat
# narrates one agent's slice of it, so the numbers are exactly what the graph
# produced — no re-running, no drift.
# ===========================================================================

_VERDICT_LABEL = {
    Verdict.MET: "MET",
    Verdict.NOT_MET: "NOT_MET",
    Verdict.INDETERMINATE: "INDETERMINATE",
    Verdict.NOT_APPLICABLE: "N/A (conditional)",
}


def beat_validate(result):
    banner("ACT II · Beat 6 — Agent 2: Clinical Validation (criterion vs evidence)")
    say(f"For {result.case_id}, judge EVERY retrieved criterion against the FHIR bundle:")
    for c in result.criteria:
        color = GREEN if c.verdict == Verdict.MET else ""
        if c.evidence_used:
            basis = "; ".join(e.cite() for e in c.evidence_used)
        elif c.missing_evidence:
            basis = "missing: " + ", ".join(c.missing_evidence)
        else:
            basis = "—"
        print(f"   {color}{c.criterion_label:12} {_VERDICT_LABEL[c.verdict]:16}{RESET}"
              f" [{c.method:7} c={c.certainty:.2f}]  {basis[:64]}")
    say("Rules run FIRST and own numeric/coded criteria. A criterion with no")
    say("evidence stays INDETERMINATE — never guessed. The LLM (off here) may only")
    say("interpret free-text findings over evidence we already grounded.")
    pause()


def beat_coding(result):
    banner("ACT II · Beat 7 — Agent 3: Medical Coding (independent coverage check)")
    coding = result.coding
    print(f"   requested CPT(s): {', '.join(coding.requested_cpts) or '—'}")
    print(f"   policy {coding.policy_id} covers CPT: {', '.join(coding.policy_cpts) or '—'}")
    if coding.consistent:
        print(f"   {GREEN}→ consistent: codes align with the policy and the documented record.{RESET}")
    else:
        for f in coding.flags:
            print(f"   [{f.severity:7}] {f.type}: {f.message[:64]}")
    say("A coding mismatch can DENY on its own (severity=error) or PEND (warning),")
    say("independent of the clinical criteria — so that failure mode stays visible")
    say("and citable instead of buried inside clinical reasoning.")
    pause()


def beat_decision(result):
    banner("ACT II · Beat 8 — Agent 4: Decision (rule-based APPROVE / DENY / PEND)")
    d = result.decision
    drivers = ", ".join(f"Criterion {n}" for n in d.driving_criteria) or "—"
    print(f"   {BOLD}OUTCOME: {d.outcome.value}{RESET}   confidence {d.evidence_completeness:.2f} (uncalibrated)")
    print(f"   rule fired : {d.precedence_rule}")
    print(f"   driven by  : {drivers}")
    print(f"   basis      : {d.completeness_basis}")
    say("A fixed precedence ladder (DENY > PEND > APPROVE) fires the first matching")
    say("rule and RECORDS which one — auditable, never a free-form LLM verdict.")
    say("Confidence is an explicit, uncalibrated proxy for how grounded the call is.")
    pause()


def beat_explanation(result):
    banner("ACT II · Beat 9 — Agent 5: Explanation (grounded, reconstructable)")
    for ln in result.explanation.text.splitlines():
        print(f"   {ln}")
    print(f"   {DIM}(generated_by: {result.explanation.generated_by}; "
          f"{len(result.explanation.citations)} citations){RESET}")
    say("Every line is BUILT from the criterion verdicts + policy chunks + FHIR")
    say("evidence. An LLM may only rephrase these lines — it can add no fact and")
    say("change no citation, so the rationale cannot hallucinate a justification.")
    pause()


# ===========================================================================
# ACT III — orchestration: the conditional PEND edge and the whole graph
# ===========================================================================

def beat_pend_branch(llm, graph, case_id="CASE-003"):
    banner(f"ACT III · Beat 10 — The conditional PEND edge  ({case_id})")
    say("APPROVE/DENY go straight to Explanation. A PEND is routed through an extra")
    say("'pend_review' node that turns the evidence gaps into a concrete request.")
    r = run_case_graph(case_id, llm=llm, graph=graph)
    print(f"\n   path : {' > '.join(r.trace)}")
    print(f"   {BOLD}{r.decision.outcome.value}{RESET}  (confidence {r.decision.evidence_completeness:.2f})")
    info = r.information_request
    if info:
        print(f"   {BOLD}Information request:{RESET} {info.reason}")
        for m in info.missing_items:
            print(f"     • {m}")
        if info.unresolved_criteria:
            print(f"   unresolved criteria: {info.unresolved_criteria}")
    say("→ PEND is a first-class outcome, not a fallback: the branch names exactly")
    say("  what to supply, so a human can resolve the case instead of guessing.")
    pause()


def beat_graph_all(llm, graph):
    banner("ACT III · Beat 11 — The compiled LangGraph on ALL cases (orchestration)")
    say("The five agents wired as a StateGraph. The graph orchestrates; the agents")
    say("reason. Same rules-only provider → deterministic, free, reproducible.")
    cases = json.loads((Path(settings.fhir_dir) / "cases_index.json").read_text(encoding="utf-8"))
    expected = _expected()
    print(f"\n   {'CASE':10} {'EXPECT':8} {'ACTUAL':8} {'CONF':5}  PATH")
    passed = 0
    for c in cases:
        r = run_case_graph(c["case_id"], llm=llm, graph=graph)
        actual = r.decision.outcome.value
        exp = expected.get(c["case_id"], "?")
        ok = actual == exp
        passed += ok
        color = GREEN if ok else ""
        print(f"   {color}{c['case_id']:10} {exp:8} {actual:8}{RESET} "
              f"{r.decision.evidence_completeness:<5.2f} {' > '.join(r.trace)}")
    print(f"\n   {GREEN}→ {passed}/{len(cases)} match the expected outcome (ground truth).{RESET}")
    say("Every decision carries its node path (trace) and its citations — the whole")
    say("authorization packet is auditable end to end. That is the system.")
    pause()


def _expected() -> dict:
    cases = json.loads((Path(settings.fhir_dir) / "cases_index.json").read_text(encoding="utf-8"))
    return {c["case_id"]: c["expected_outcome"] for c in cases}


def main():
    global NO_PAUSE
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pause", action="store_true", help="run straight through")
    ap.add_argument("--case", default="CASE-001",
                    help="case to spotlight in beats 2 & 6-9")
    args = ap.parse_args()
    NO_PAUSE = args.no_pause

    # Rules-only, deterministic, free — no API key needed regardless of .env.
    llm = get_llm_provider("none")

    beat_intro()

    # ACT I — Agent 1: Policy Retrieval (grounding)
    beat_build()
    beat_retrieve(args.case)
    beat_grounding_not_deciding()
    beat_real_cms()
    beat_metrics()

    # ACT II — Agents 2–5 on the spotlight case. Build the graph once (reused in
    # ACT III) and run it end-to-end; each beat narrates one agent's output.
    graph = build_graph(llm=llm)
    result = run_case_graph(args.case, llm=llm, graph=graph)
    beat_validate(result)
    beat_coding(result)
    beat_decision(result)
    beat_explanation(result)

    # ACT III — orchestration: the conditional PEND edge + the whole graph.
    beat_pend_branch(llm, graph)
    beat_graph_all(llm, graph)

    banner("Demo complete — full 5-agent pipeline, grounded and auditable end to end")
    return 0


if __name__ == "__main__":
    sys.exit(main())
