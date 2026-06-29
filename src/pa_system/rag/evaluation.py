"""
evaluation.py
-------------
Honest, source-agnostic retrieval metrics. NOTHING here is hardcoded to the 7
synthetic cases: it reads a ground-truth labels file + a cases index, both
swappable. A real-CMS test set drops in the same schema and these identical
metrics run unchanged.

Metrics (per retrieval mode):
  routing_accuracy     - did the correct policy appear among the candidates?
  recall_at_k          - is the determining provision in the semantic top-k?
  mrr                  - mean reciprocal rank of the determining provision
  completeness_cover   - is the determining provision present in the Stage-A
                         (all-provisions) set? (the completeness guarantee)

IMPORTANT HONESTY CAVEAT (dissertation §4.6): results on synthetic data are
LIKELY OPTIMISTIC. The labels file is separate precisely so the same harness can
later score messy real-CMS cases without code changes.
"""

import json
from pathlib import Path

from pa_system.core.config import settings
from pa_system.agents.policy_retrieval import request_from_case, retrieve

SYNTHETIC_CAVEAT = "SYNTHETIC DATA — results likely optimistic (dissertation §4.6)."


def load_labels(labels_path: str | None = None) -> list[dict]:
    path = Path(labels_path or (Path(settings.fhir_dir) / "retrieval_labels.json"))
    return json.loads(path.read_text(encoding="utf-8"))


def _is_determining(chunk, label: dict) -> bool:
    """Does a retrieved/stored chunk match the labelled determining provision?"""
    if chunk.policy_id != label["policy_id"]:
        return False
    if label["determining_section"] == "criterion":
        return chunk.section == "criterion" and chunk.criterion_no in label["determining_criteria"]
    return chunk.section == label["determining_section"]


def evaluate(mode: str, labels_path: str | None = None, top_k: int | None = None) -> dict:
    labels = load_labels(labels_path)
    n = len(labels)
    routing_hits = recall_hits = completeness_hits = 0
    rr_sum = 0.0
    per_case = []

    for label in labels:
        req = request_from_case(label["case_id"])
        result = retrieve(req, mode=mode, top_k=top_k)

        cand_ids = [c.policy_id for c in result.candidate_policies]
        routing_ok = label["policy_id"] in cand_ids
        routing_hits += routing_ok

        # recall@k + reciprocal rank over the semantic top-k
        rank = next((i + 1 for i, rc in enumerate(result.top_matches)
                     if _is_determining(rc.chunk, label)), 0)
        recall_ok = rank > 0
        recall_hits += recall_ok
        rr_sum += (1.0 / rank) if rank else 0.0

        completeness_ok = any(_is_determining(c, label) for c in result.applicable_provisions)
        completeness_hits += completeness_ok

        per_case.append({
            "case_id": label["case_id"], "routing_ok": routing_ok,
            "recall_ok": recall_ok, "rank": rank, "completeness_ok": completeness_ok,
            "routing_method": result.routing_method,
        })

    return {
        "mode": mode,
        "n": n,
        "routing_accuracy": routing_hits / n,
        "recall_at_k": recall_hits / n,
        "mrr": rr_sum / n,
        "completeness_cover": completeness_hits / n,
        "per_case": per_case,
        "caveat": SYNTHETIC_CAVEAT,
    }
