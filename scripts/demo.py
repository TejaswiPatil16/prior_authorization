"""
demo.py
-------
Narrated, presenter-friendly walkthrough of the Policy Retrieval Agent. One
clean command for a live demo: it walks the story in beats with section
banners, plain-English narration, and Enter-to-advance pauses.

Beats:

  1. the problem            4. retrieval is grounding, not deciding
  2. build the index        5. robustness to MESSY real CMS structure
  3. retrieve one case      6. honest metrics + hybrid-vs-semantic ablation

Run from the project root (inside the venv):
    python scripts/demo.py                 # paused, presenter mode
    python scripts/demo.py --no-pause      # runs straight through (rehearsal/CI)
    python scripts/demo.py --case CASE-002 # spotlight a different case
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pa_system.core.config import settings
from pa_system.core.contracts import RawPolicy
from pa_system.agents.policy_retrieval import request_from_case, retrieve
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
    banner("Prior Authorization — Agent 1: Policy Retrieval (RAG)")
    say("Problem: a prior-auth request arrives; the system must find the EXACT")
    say("coverage criteria that govern it — grounded, cited, and cheap.")
    say("This agent retrieves; it does NOT decide. Deciding is a later agent.")
    pause()


def beat_build():
    banner("Beat 1 — Build the index (load → chunk → embed → store)")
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
    banner(f"Beat 2 — Retrieve for one request  ({case_id})")
    _show_case(case_id)
    say("Routing found the policy from the CPT code; semantic search ranked the")
    say("criteria; and EVERY criterion is surfaced because coverage needs them all.")
    pause()


def beat_grounding_not_deciding():
    banner("Beat 3 — Retrieval is grounding, not deciding")
    say("CASE-002 (DENY) and CASE-003 (PEND) share the SAME request text...")
    _show_case("CASE-002")
    _show_case("CASE-003")
    say("→ Retrieval is identical. The difference is in the EVIDENCE, which the")
    say("  next agent evaluates. Phase 2 correctly stops at grounded criteria.")
    pause()


def beat_real_cms():
    banner("Beat 4 — Robust to MESSY real CMS structure")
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
    banner("Beat 5 — Honest metrics + hybrid-vs-semantic ablation")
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


def _expected() -> dict:
    cases = json.loads((Path(settings.fhir_dir) / "cases_index.json").read_text(encoding="utf-8"))
    return {c["case_id"]: c["expected_outcome"] for c in cases}


def main():
    global NO_PAUSE
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pause", action="store_true", help="run straight through")
    ap.add_argument("--case", default="CASE-005", help="case to spotlight in Beat 2")
    args = ap.parse_args()
    NO_PAUSE = args.no_pause

    beat_intro()
    beat_build()
    beat_retrieve(args.case)
    beat_grounding_not_deciding()
    beat_real_cms()
    beat_metrics()
    banner("Demo complete — next: Agent 2, Clinical Validation")
    return 0


if __name__ == "__main__":
    sys.exit(main())
