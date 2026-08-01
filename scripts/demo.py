"""
demo.py
-------
Narrated, presenter-friendly walkthrough of the WHOLE 5-agent prior-authorization
pipeline. One clean command for a live demo: it walks the story in beats with
section banners, plain-English narration, and Enter-to-advance pauses.

Four acts, fifteen beats. ACTS I-III show WHAT THE SYSTEM DOES on seven cases;
ACT IV shows WHETHER IT WORKS, at scale and against alternatives. Both halves are
needed: the first without the second is an architecture tour, and the second
without the first is a table of numbers nobody can interpret.

  ACT I — Agent 1: Policy Retrieval (grounding)
    1. build the index          4. the SAME chunker on AUTHENTIC CMS documents
    2. retrieve one request     5. honest metrics + hybrid-vs-semantic ablation
    3. grounding, not deciding

  ACT II — Agents 2–5 turn grounded criteria into a decision (spotlight case)
    6. Clinical Validation      8. Decision (APPROVE / DENY / PEND)
    7. Medical Coding           9. Explanation (grounded, cited)

  ACT III — orchestration
    10. the conditional PEND edge (InformationRequest)
    11. the compiled LangGraph on ALL cases (7/7 vs ground truth)

  ACT IV — the evidence
    12. 255 generated cases: full metrics + asymmetric error rates
    13. the 98-case AUTHENTIC-CMS arm (generalisation, measured)
    14. what CPT routing is worth + why confidence is NOT calibrated
    15. three-way baseline comparison — the result that carries the thesis

Everything runs rules-only (LLM_PROVIDER forced to 'none'): deterministic, free,
and reproducible on any machine — no API key needed. The single exception is the
beat-15 baseline table, READ from data/baselines_all3.json because it cost 108
live LLM calls; the file records model and provider so it stays attributable.

Run from the project root (inside the venv):
    python scripts/demo.py                 # paused, presenter mode (~15 min)
    python scripts/demo.py --no-pause      # runs straight through (rehearsal/CI)
    python scripts/demo.py --case CASE-002 # spotlight a different case (beats 2 & 6-9)
    python scripts/demo.py --no-act4       # ACTS I-III only, for a short slot
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import _bootstrap  # noqa: F401  — puts src/ on sys.path when not pip-installed
from _llm import add_llm_args, apply_llm_args, describe

# Chroma emits a housekeeping warning ("...could benefit from vacuuming...") from
# SqliteDB.start(), which fires LAZILY on first collection access — i.e. in the
# middle of beat 1's output, not at import. It says nothing about this system and
# it lands mid-sentence on a projector. Scoped to the demo script only: the
# library's logging is left alone everywhere else, so a real Chroma problem still
# surfaces in the API, the tests and every other script.
logging.getLogger("chromadb").setLevel(logging.ERROR)

from pa_system.agents.policy_retrieval import request_from_case, retrieve
from pa_system.core.config import settings
from pa_system.core.contracts import Verdict
from pa_system.core.llm import get_llm_provider
from pa_system.eval import calibration, dataset, metrics
from pa_system.graph import build_graph, run_case_graph
from pa_system.rag import evaluation, vector_store
from pa_system.rag.chunker import chunk_policy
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
            return "", "", "", "", ""
    if not sys.stdout.isatty():
        return "", "", "", "", ""
    return "\033[1;36m", "\033[2m", "\033[1;32m", "\033[1;33m", "\033[0m"

BOLD, DIM, GREEN, RED, RESET = _enable()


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


# The authentic-CMS corpus. Beat 4 runs against THESE files — three real CMS
# coverage documents extracted from the published PDFs in data/policies_real/raw
# by rag/cms_loader.py — not against a hand-written imitation of messy structure.
# Demonstrating robustness to real documents on a synthetic stand-in would prove
# nothing, and the real ones are already in the repo.
REAL_POLICIES_DIR = "data/policies_real"


def beat_intro(llm=None):
    banner("Prior Authorization — full 5-agent pipeline (RAG → decision)")
    say("A prior-auth request arrives. Five agents turn it into a decision:")
    say("  1 Policy Retrieval    → find the EXACT coverage criteria (grounding)")
    say("  2 Clinical Validation → judge each criterion vs the FHIR evidence")
    say("  3 Medical Coding      → independent CPT / ICD coverage check")
    say("  4 Decision            → APPROVE / DENY / PEND by an auditable rule ladder")
    say("  5 Explanation         → a grounded, cited justification")
    say("ACT I covers Agent 1; ACT II covers 2-5; ACT III wires them as a graph;")
    say("ACT IV is the evidence that it works.")
    if llm is not None:
        # Stated up front, not buried: whether an LLM is in the loop changes how
        # every subsequent number should be read.
        state = ("rules-only: deterministic, free, no API key"
                 if not llm.enabled else
                 f"LIVE LLM in agents 2 and 5 — {describe(llm)}")
        say("")
        say(f"   {BOLD}This run: {state}{RESET}")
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
    banner("ACT I · Beat 4 — The SAME chunker on AUTHENTIC CMS documents")
    say("These are three real CMS coverage documents — not a mock-up of one.")
    say("Published as PDFs, extracted by rag/cms_loader.py into data/policies_real:")

    policies = SyntheticTxtLoader(REAL_POLICIES_DIR).load()
    total_chunks = total_crit = 0
    for raw in policies:
        chunks = chunk_policy(raw)
        crit = [c for c in chunks if c.section == "criterion"]
        cond = sum(c.has_conditional_logic for c in chunks)
        total_chunks += len(chunks)
        total_crit += len(crit)
        codes = f"{len(raw.cpt_codes)} CPT" if raw.cpt_codes else f"{RED}no CPT codes{RESET}"
        print(f"   {BOLD}{raw.policy_id:12s}{RESET} {raw.title[:28]:30s} "
              f"{len(raw.text):>6,} chars → {len(chunks)} chunks, "
              f"{len(crit)} criteria, {cond} conditional  [{codes}]")

    say(f"→ {total_chunks} chunks, {total_crit} criteria, from documents the chunker")
    say("  has never been tuned on. No agent changed; only the loader is new.")

    # Show that the criteria really are real policy language, not a template.
    # Numbered by position, NOT by c.label(): a real LCD restarts its numbering
    # in each covered-indication block, so two distinct chunks both legitimately
    # label themselves "Criterion 1". Printing the labels raw looks like a bug.
    sample = next((p for p in policies if p.policy_id == "LCD-L33822"), policies[0])
    print(f"\n   {DIM}Actual criteria extracted from {sample.policy_id}:{RESET}")
    for i, c in enumerate([c for c in chunk_policy(sample)
                           if c.section == "criterion"][:3], start=1):
        flag = f" {DIM}[conditional]{RESET}" if c.has_conditional_logic else ""
        print(f"     chunk {i} ({c.marker_style}): "
              f"{' '.join(c.text.split())[:64]}...{flag}")

    say("")
    say("WHAT REAL DOCUMENTS BROKE (measured, in cms_loader.py):")
    say("  • NCD-220-2 carries NO code list — CMS puts codes in a SEPARATE")
    say("    Billing & Coding Article. CPT routing cannot fire, so the request")
    say("    falls through to semantic_fallback. Beat 14 prices that at 16 points.")
    say("  • Indentation arrives as non-breaking spaces (89 in L37848 alone), so")
    say("    the sub-item regex silently missed every lettered sub-criterion.")
    say("  • Ligatures: 'Deﬁnitions' is one codepoint; NFKC fixes it.")
    say("  • Hard line-wraps mid-sentence, because the source is a paginated PDF.")
    say("→ These are reported, not papered over. The claim is 'generalises, with")
    say("  known degradation', and beat 13 measures it on 98 real-corpus cases.")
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


# ===========================================================================
# ACT IV — evidence: does it WORK, at scale, against alternatives?
#
# Acts I-III show the architecture on 7 hand-authored cases. That demonstrates
# what the system does, not that it works. These beats carry the quantitative
# claims: 255 generated cases, the 98-case authentic-CMS arm, the routing
# ablation with its calibration finding, and the three-way baseline comparison.
#
# All of it is rules-only and offline. The one exception is the baseline table,
# which is READ from data/baselines_all3.json rather than recomputed — it cost
# 108 live Groq calls and cannot be re-run in a demo. The file records the model
# and provider so the number stays attributable.
# ===========================================================================

def _score_dataset(llm, data_dir: str, policies: str | None = None,
                   collection: str | None = None):
    """Run the graph over a labelled dataset and return computed metrics."""
    prev_pol, prev_coll = settings.policies_dir, settings.collection_name
    if policies:
        settings.policies_dir = policies
    if collection:
        settings.collection_name = collection
    try:
        rows = dataset.load_index(data_dir)
        graph = build_graph(llm=llm)
        predicted, confidence = {}, {}
        print(f"   scoring {len(rows)} cases ", end="", flush=True)
        with dataset.using_dataset(data_dir):
            for i, row in enumerate(rows, start=1):
                cid = row["case_id"]
                try:
                    r = run_case_graph(cid, llm=llm, graph=graph)
                    predicted[cid] = r.decision.outcome.value
                    confidence[cid] = r.decision.evidence_completeness
                except Exception:  # noqa: BLE001
                    predicted[cid] = "ERROR"
                if i % 25 == 0:
                    print(".", end="", flush=True)
        print(" done")
        preds = metrics.predictions_from_rows(rows, predicted, confidence)
        return metrics.compute(preds), preds
    finally:
        settings.policies_dir, settings.collection_name = prev_pol, prev_coll


def _metrics_line(label: str, m) -> str:
    return (f"   {label:22s} n={m.n:<5d} acc={m.accuracy:.3f}  "
            f"macroF1={m.macro_f1:.3f}  kappa={m.cohen_kappa:.3f}")


def beat_eval_scale(llm):
    banner("ACT IV · Beat 12 — Does it hold at scale? (255 generated cases)")
    say("Seven cases prove the wiring. They do not prove the rules. This is the")
    say("full generated corpus, stratified across every criterion and edge case:")
    m, _ = _score_dataset(llm, str(dataset.DEFAULT_DIR))
    print()
    print(_metrics_line("agentic (synthetic)", m))
    print(f"   {DIM}majority-class baseline acc={m.majority_baseline_accuracy:.3f}   "
          f"always-PEND acc={m.always_pend_accuracy:.3f} (safe but useless){RESET}")
    print(f"\n   {BOLD}Asymmetric error rates{RESET} — not all mistakes cost the same:")
    print(f"     false-approve   {m.false_approve_rate:.3f}   authorised an excluded service")
    print(f"     false-deny      {m.false_deny_rate:.3f}   refused covered care")
    print(f"     forced-decision {m.forced_decision_rate:.3f}   truth PEND -> decided "
          f"(the failure mode this design targets)")
    print(f"     over-pend       {m.over_pend_rate:.3f}   truth decidable -> PEND "
          f"(rebuilding the manual queue)")
    say("")
    say(f"{RED}READ THIS HONESTLY.{RESET} A perfect score is NOT evidence the system is")
    say("perfect. These labels derive from the same criterion semantics the")
    say("decision layer implements, and retrieval is held constant — so this")
    say("measures the decision layer IN ISOLATION. It shows the rules are")
    say("internally consistent, not that they are clinically right. The result")
    say("that carries weight is beat 15, where alternatives see identical inputs.")
    pause()


def beat_eval_real(llm):
    banner("ACT IV · Beat 13 — The same pipeline on the AUTHENTIC-CMS arm (98 cases)")
    say("Beat 4 showed real documents chunk. This shows the whole pipeline decide")
    say("on them: 98 cases built against the real LCD/NCD criteria, own index.")
    m, _ = _score_dataset(llm, "data/fhir_eval_real",
                          policies=REAL_POLICIES_DIR, collection="cms_policies_real")
    print()
    print(_metrics_line("agentic (real CMS)", m))
    print(f"   {DIM}majority-class baseline acc={m.majority_baseline_accuracy:.3f}"
          f"  — a harder floor than the synthetic arm's, the class mix is skewed{RESET}")
    say("→ The swap needed no agent change: a different loader, a different Chroma")
    say("  collection, two CLI flags. That the architecture survives the swap is")
    say("  the generalisation claim — measured, not asserted.")
    pause()


def beat_ablation(llm):
    banner("ACT IV · Beat 14 — What CPT routing is worth, and why confidence is NOT calibrated")
    say("Ablation: disable CPT routing, keep everything else, re-score all 255.")

    prev = settings.retrieval_mode
    arms = {}
    try:
        for mode in ("hybrid", "semantic"):
            settings.retrieval_mode = mode
            print(f"   [{mode}]", end=" ")
            m, preds = _score_dataset(llm, str(dataset.DEFAULT_DIR))
            arms[mode] = (m, preds)
    finally:
        settings.retrieval_mode = prev

    print()
    for mode, (m, _) in arms.items():
        tag = "hybrid (production)" if mode == "hybrid" else "semantic (ablation)"
        print(_metrics_line(tag, m))
    drop = arms["hybrid"][0].accuracy - arms["semantic"][0].accuracy
    print(f"\n   {GREEN}→ CPT routing is worth {drop:.3f} accuracy "
          f"({drop * 100:.0f} points). It earns its place.{RESET}")

    # Calibration on the ablation arm — the only arm with enough errors to ask.
    say("")
    say("Now the uncomfortable measurement. `evidence_completeness` LOOKS like a")
    say("confidence. Does it actually predict correctness? AUROC answers that:")
    points = [calibration.CalibrationPoint(case_id=p.case_id, confidence=p.confidence or 0.0,
                                           correct=p.predicted == p.expected)
              for p in arms["semantic"][1]]
    report = calibration.analyse(points, n_bins=10)
    head = (f"\n   semantic arm: n={report.n}  acc={report.accuracy:.3f}  "
            f"mean confidence={report.mean_confidence:.3f}  ECE={report.ece:.3f}  ")
    if report.auroc is None:
        print(head + "AUROC undefined (a single outcome class — no errors to rank)")
    else:
        print(head + f"{BOLD}AUROC={report.auroc:.3f}{RESET}")
    say("")
    say(f"{RED}AUROC 0.5 is chance.{RESET} This score does not discriminate correct from")
    say("incorrect decisions. So it is labelled an EVIDENCE measure everywhere it")
    say("appears — never a confidence, never a probability — and the UI says so on")
    say("screen. Isotonic recalibration cannot repair AUROC ~ 0.5: it reorders")
    say("nothing, because there is no ordering to exploit. Reporting it as a")
    say("confidence would mislead exactly the audience most likely to trust it.")
    say("(The hybrid arm makes no errors at all, so AUROC there is undefined —")
    say(" which is why the honest place to ask this question is the ablation.)")
    pause()


def beat_baselines():
    banner("ACT IV · Beat 15 — Against the alternatives (the result that counts)")
    path = Path("data/baselines_all3.json")
    if not path.exists():
        say(f"{RED}data/baselines_all3.json not found — skipping.{RESET}")
        pause()
        return None
    b = json.loads(path.read_text(encoding="utf-8"))
    say("Three systems, ONE identical stratified subsample, same model, same")
    say("inputs. The only variable is the architecture:")
    print(f"\n   model    : {b['model']}")
    print(f"   provider : {b['provider']}      n = {b['n']} cases\n")
    print(f"   {'system':22s} {'accuracy':>9s} {'macro-F1':>9s} {'kappa':>7s}   what it is")
    blurb = {
        "B1_llm_only": "all policies + record -> one LLM call, no retrieval",
        "B2_rag_single": "retrieval, then ONE call decides everything",
        "B3_agentic": "this system: five agents, rules-led",
    }
    for key, label in (("B1_llm_only", "B1 llm_only"),
                       ("B2_rag_single", "B2 rag_single"),
                       ("B3_agentic", "B3 agentic")):
        s = b["systems"].get(key)
        if not s:
            continue
        color = GREEN if key == "B3_agentic" else ""
        print(f"   {color}{label:22s} {s['accuracy']:>9.3f} {s['macro_f1']:>9.3f} "
              f"{s['cohen_kappa']:>7.3f}{RESET}   {blurb[key]}")
    say("")
    say("→ Retrieval alone buys nothing (B2 = B1 on accuracy, and B2 is WORSE on")
    say("  macro-F1). What closes the gap is decomposing the decision into")
    say("  per-criterion verdicts a rule ladder resolves. That is the thesis.")
    say("")
    say("These 108 calls are NOT re-run live — they are read from the saved run,")
    say("which records model and provider so the number stays attributable.")
    say(f"{DIM}   Four earlier baseline files in data/baselines_superseded/ contain")
    say("   truncated arms: Groq returns 429 with a retry hint in the body, and a")
    say("   2/4/8s backoff ladder ignored it, so every attempt expired inside the")
    say("   same blocked minute and the case scored as 'no prediction'. The harness")
    say(f"   looked like an unreliable MODEL. See data/BASELINES.md.{RESET}")
    pause()


def main():
    global NO_PAUSE
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pause", action="store_true", help="run straight through")
    ap.add_argument("--case", default="CASE-001",
                    help="case to spotlight in beats 2 & 6-9")
    # ACT IV scores 255 + 98 + 510 cases, which takes ~40s of compute. That is
    # fine in a viva and wrong in a 5-minute slot, so it can be dropped without
    # touching anything else.
    ap.add_argument("--no-act4", action="store_true",
                    help="stop after ACT III (skip the evaluation evidence)")
    add_llm_args(ap)
    args = ap.parse_args()
    NO_PAUSE = args.no_pause

    # Rules-only by DEFAULT, deterministic and free — no API key needed whatever
    # .env says. `--llm gemini|openai` opts in for a live demo of the two agents
    # that use one; every number ACT IV prints is then no longer the reproducible
    # rules-only figure, which is why the provider is echoed in the banner.
    selected = apply_llm_args(args)
    llm = get_llm_provider(selected or "none")

    beat_intro(llm)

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

    if args.no_act4:
        banner("Demo complete (ACTS I-III) — architecture shown, evidence skipped")
        return 0

    # ACT IV — the evidence: scale, real corpus, ablation, baselines.
    beat_eval_scale(llm)
    beat_eval_real(llm)
    beat_ablation(llm)
    beat_baselines()

    banner("Demo complete — architecture (I-III) and the evidence for it (IV)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
