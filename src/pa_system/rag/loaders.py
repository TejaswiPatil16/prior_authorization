"""
loaders.py
----------
The INGESTION SEAM. Everything downstream (chunker, embedder, index, agent)
consumes `RawPolicy` objects and never touches the filesystem format directly.
That means swapping synthetic .txt for real CMS HTML/PDF later changes ONLY this
file — the agent does not move.

INPUT-CLEANLINESS CONTRACT (what every loader MUST guarantee in RawPolicy.text):
  - Plain UTF-8 text (no HTML tags, no PDF artifacts).
  - Section headings on their own line (e.g. "COVERAGE CRITERIA").
  - List items one per line (numbered / lettered / bulleted as in the source).
  - Tables linearized to readable text (not raw grid markup).
  - Navigation / legal boilerplate stripped.
The chunker is tolerant of messy *structure* (see chunker.py) but assumes the
above *cleanliness*. A real-CMS preprocessor's job is to meet this contract.
"""

import json
from abc import ABC, abstractmethod
from pathlib import Path

from pa_system.core.config import settings
from pa_system.core.contracts import RawPolicy


class PolicyLoader(ABC):
    """Interface for turning some source of policies into RawPolicy objects."""

    @abstractmethod
    def load(self) -> list[RawPolicy]:
        ...


class SyntheticTxtLoader(PolicyLoader):
    """Working loader for the Phase-1 synthetic corpus: reads policy_index.json
    plus the .txt files it points to. ASSUMPTIONS: files are clean UTF-8 with
    uppercase section headers and one criterion per paragraph (true by
    construction for the synthetic data)."""

    def __init__(self, policies_dir: str | None = None):
        self.policies_dir = Path(policies_dir or settings.policies_dir)

    def load(self) -> list[RawPolicy]:
        index = json.loads((self.policies_dir / "policy_index.json").read_text(encoding="utf-8"))
        policies = []
        for meta in index:
            text = (self.policies_dir / meta["file"]).read_text(encoding="utf-8")
            pid = meta["policy_id"]
            policies.append(RawPolicy(
                policy_id=pid,
                title=meta["title"],
                policy_type="NCD" if pid.upper().startswith("NCD") else "LCD",
                source_file=meta["file"],
                text=text,
                cpt_codes=meta.get("cpt_codes", []),
                covered_icd10=meta.get("covered_icd10", []),
            ))
        return policies


class HtmlPolicyLoader(PolicyLoader):
    """STUB for real CMS LCD/NCD documents arriving as HTML.

    CONTRACT for the future implementation: parse the CMS coverage HTML and
    return RawPolicy objects whose `text` satisfies the INPUT-CLEANLINESS
    CONTRACT at the top of this file. Strip <nav>/<header>/<footer> and legal
    boilerplate; preserve <h*> as heading lines; render <ol>/<ul>/<li> as one
    item per line; linearize <table> to text. policy_id/cpt_codes come from the
    CMS metadata (e.g. the coverage-database record id and associated codes).
    """

    def load(self) -> list[RawPolicy]:  # pragma: no cover - intentional stub
        raise NotImplementedError(
            "HtmlPolicyLoader is a documented stub. Implement CMS-HTML -> clean "
            "text here; the rest of the pipeline already expects RawPolicy."
        )


class PdfPolicyLoader(PolicyLoader):
    """STUB for real CMS documents arriving as PDF. Same CONTRACT as
    HtmlPolicyLoader: produce clean, heading-and-list-preserving UTF-8 text.
    A future implementation would use a PDF text extractor plus layout cleanup;
    we deliberately do NOT build that now (keep Phase 2 lean)."""

    def load(self) -> list[RawPolicy]:  # pragma: no cover - intentional stub
        raise NotImplementedError(
            "PdfPolicyLoader is a documented stub. Implement CMS-PDF -> clean "
            "text here; the rest of the pipeline already expects RawPolicy."
        )
