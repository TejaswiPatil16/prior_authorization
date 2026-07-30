"""
cms_loader.py  —  authentic CMS LCD/NCD documents -> RawPolicy
--------------------------------------------------------------
The real-data half of the staged corpus the README commits to: build and debug the
pipeline on clean synthetic policies, then swap in authentic CMS documents and
report what breaks.

This implements the `PdfPolicyLoader` contract that loaders.py has carried as a
documented stub since Phase 2. Nothing downstream changes: it emits `RawPolicy`,
so the chunker, embedder, index and every agent are untouched. That the swap needs
only a new loader is itself a claim the project makes, and this file is the test of
it.

-----------------------------------------------------------------------------
WHAT REAL DOCUMENTS ACTUALLY LOOK LIKE (measured, not assumed)

Five documents, 168 pages, ~239k characters. Findings that shaped this code:

1. THE CODES ARE IN A DIFFERENT DOCUMENT. An LCD carries the clinical criteria; a
   separate "Billing and Coding" Article carries the CPT/HCPCS and ICD-10 lists.
   L37848 contains NO code list at all. Any loader that reads only the LCD produces
   a policy with empty `cpt_codes`, which silently breaks CPT routing — the request
   falls through to semantic_fallback and the ablation in run_calibration.py shows
   that costs 16 points of accuracy. So a policy is assembled from a PAIR.

2. NCDs USE DIFFERENT SECTION VOCABULARY. LCDs head their rules with "Coverage
   Indications, Limitations, and/or Medical Necessity"; NCD 220.2 uses "Indications
   and Limitations of Coverage". A loader keyed to the LCD heading extracts NOTHING
   from an NCD — and silently, which is the dangerous part. Hence SECTION_ALIASES.

3. INDENTATION IS ENCODED AS NON-BREAKING SPACES. Sub-items arrive as
   "\\xa0\\xa0\\xa0\\xa0 a. Congenital deformities," — 89 of them in L37848 alone. Left
   as-is, the chunker's lettered-sub-item regex (which anchors on optional leading
   whitespace) does not match \\xa0, so every sub-item would be misread as body
   text and multi-condition criteria would lose their parts.

4. LIGATURES. "Deﬁnitions" arrives with a single ﬁ codepoint. Unicode NFKC
   normalisation fixes this; without it, keyword matching on "definitions" fails on
   a word that looks correct on screen.

5. HARD LINE WRAPS mid-sentence throughout, because the source is a paginated PDF.
   Sentences must be rejoined WITHOUT merging genuine list items, which is the one
   piece of real judgement in this file (see `_rejoin_wrapped_lines`).

-----------------------------------------------------------------------------
SCOPE / HONESTY

Text extraction from PDF is lossy: tables linearise imperfectly and column order is
not always recoverable. This loader targets the CLEANLINESS CONTRACT in loaders.py
(plain UTF-8, headings on their own line, list items one per line) and reports what
it could not achieve rather than pretending. `scripts/ingest_real_policies.py`
prints that report, and it is the evidence for the "generalises to authentic
coverage language" claim — including where it does not.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from pa_system.core.config import settings
from pa_system.core.contracts import RawPolicy
from pa_system.rag.loaders import PolicyLoader

DEFAULT_REAL_DIR = Path(settings.project_root) / "data" / "policies_real"

# Headings whose body holds the coverage rules. LCDs and NCDs disagree, and an
# NCD-shaped document yields nothing under the LCD heading (finding 2 above).
SECTION_ALIASES = [
    "Coverage Indications, Limitations, and/or Medical Necessity",
    "Indications and Limitations of Coverage",
    "Coverage Indications, Limitations and/or Medical Necessity",
]
# Where the coverage section ends. CMS follows it with administrative matter that
# is not policy and must not be chunked as criteria.
END_MARKERS = [
    "Summary of Evidence", "Analysis of Evidence", "General Information",
    "Associated Documents", "Bibliography", "Revision History",
    "Public Version", "Sources of Information", "Coding Information",
    "Transmittal Information", "National Coverage Analysis",
]
DOC_SECTION_ALIASES = ["Documentation Requirements", "Documentation Requirement"]

# Legal / navigational boilerplate that appears on every CMS document.
BOILERPLATE = [
    re.compile(r"^\s*Contractor Information\s*$", re.M),
    re.compile(r"CPT codes, descriptions,? and other data only are copyright.*?"
               r"(?=\n[A-Z]|\Z)", re.S | re.I),
    re.compile(r"Current Dental Terminology.*?(?=\n[A-Z]|\Z)", re.S | re.I),
    re.compile(r"Copyright ©.*?American (Medical|Dental) Association.*?(?=\n|\Z)", re.I),
    re.compile(r"^\s*Page \d+ of \d+\s*$", re.M),
    re.compile(r"^\s*Created on \d.*$", re.M),
]

CODE_BLOCK_RE = re.compile(r"\b([A-Z]\d{4}|\d{5})\b")
ICD10_RE = re.compile(r"\b([A-TV-Z]\d{2}(?:\.[A-Z0-9]{1,4})?)\b")


@dataclass
class IngestionReport:
    """What the loader could and could not do — the honest half of the result."""

    policy_id: str
    source_pages: int
    raw_chars: int
    clean_chars: int
    coverage_section_found: bool
    coverage_heading_used: str | None
    coverage_chars: int
    documentation_found: bool
    cpt_codes_found: int
    icd10_codes_found: int
    codes_from: str | None                 # which document supplied the codes
    nbsp_replaced: int
    ligatures_normalised: int
    lines_rejoined: int
    warnings: list[str] = field(default_factory=list)


# =============================================================================
# Cleaning
# =============================================================================


def _extract_pdf_text(path: Path) -> tuple[str, int]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [(page.extract_text() or "") for page in reader.pages]
    return "\n".join(pages), len(reader.pages)


def _rejoin_wrapped_lines(text: str) -> tuple[str, int]:
    """Undo the PDF's hard wrapping WITHOUT merging genuine list items.

    The judgement call in this file. A line is a continuation of the previous one
    when the previous line does not end a sentence AND the current line does not
    begin a new structural unit (list marker, heading, or capitalised sentence after
    a terminator). Getting this wrong in either direction is costly: too eager and
    "a. Congenital deformities," is swallowed into the parent, destroying the
    sub-item the chunker needs; too shy and every criterion is split across several
    fragments that embed separately and retrieve poorly.
    """
    starts_unit = re.compile(
        r"^\s*("
        r"\d+\s*[.)]|"                 # 1.  2)
        r"\(?[a-zA-Z]\)|"              # (a)  a)
        r"[a-zA-Z]\s*[.)]\s|"          # a.  b.
        r"[-•*▪◦]|"                    # bullets
        r"[A-Z][A-Za-z ,/&-]{2,58}$"   # short heading-like line
        r")")
    out: list[str] = []
    joined = 0
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            out.append("")
            continue
        if (out and out[-1].strip()
                and not re.search(r"[.:;!?]$", out[-1].strip())
                and not starts_unit.match(line)
                and not out[-1].strip().endswith(",")):
            out[-1] = out[-1].rstrip() + " " + stripped
            joined += 1
        else:
            out.append(stripped)
    return "\n".join(out), joined


def clean_cms_text(raw: str) -> tuple[str, dict]:
    """Raw PDF extraction -> the cleanliness contract in loaders.py."""
    stats = {"nbsp": raw.count("\xa0"),
             "ligatures": sum(raw.count(c) for c in "ﬁﬂﬀﬃﬄ")}

    # NFKC folds ligatures (ﬁ -> fi) and other compatibility forms. Without it,
    # a keyword search for "definitions" misses a word that looks right on screen.
    text = unicodedata.normalize("NFKC", raw)
    # NFKC leaves NBSP intact; indentation must become ordinary spaces or the
    # chunker's sub-item regexes never match.
    text = text.replace("\xa0", " ")
    text = text.replace("–", "-").replace("—", "-")
    text = text.replace("‘", "'").replace("’", "'")
    text = text.replace("“", '"').replace("”", '"')

    for pattern in BOILERPLATE:
        text = pattern.sub("", text)

    text, joined = _rejoin_wrapped_lines(text)
    stats["joined"] = joined

    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip(), stats


def _find_section(text: str, aliases: list[str],
                  end_markers: list[str]) -> tuple[str, str | None]:
    """Body of the first matching heading, up to the first end marker."""
    lowered = text.lower()
    for alias in aliases:
        start = lowered.find(alias.lower())
        if start == -1:
            continue
        body_start = start + len(alias)
        end = len(text)
        for marker in end_markers:
            pos = lowered.find(marker.lower(), body_start)
            if pos != -1:
                end = min(end, pos)
        return text[body_start:end].strip(), alias
    return "", None


# The code lists live under their own headings. Extraction MUST be scoped to them.
CPT_SECTION_HEADS = ["CPT/HCPCS Codes", "HCPCS CODES", "CPT/HCPCS CODES"]
ICD_SECTION_HEADS = ["ICD-10-CM Codes that Support Medical Necessity",
                     "ICD-10-CM CODES THAT SUPPORT MEDICAL NECESSITY"]
CODE_SECTION_ENDS = ["ICD-10-CM Codes that DO NOT Support Medical Necessity",
                     "ICD-10-PCS Codes", "Additional ICD-10 Information",
                     "General Information", "Revision History", "Associated Documents",
                     "Bibliography", "Other Coding Information", "Coding Guidelines",
                     "ICD-10-CM Codes that Support Medical Necessity"]


def _extract_codes(text: str) -> tuple[list[str], list[str]]:
    """CPT/HCPCS and ICD-10 codes, scoped to the sections that declare them.

    SCOPING IS NOT OPTIONAL, and the first version of this function got it wrong.
    Matching \\d{5} across the whole document harvested the CONTRACTOR CONTRACT
    NUMBERS out of the Contractor Information table that opens every CMS document —
    10111, 10112, 10211, 17013, 18003 — and filed them as covered procedure codes.
    L37848 came out with 19 "CPT codes" of which only 5 were real (22533, 22558,
    22612, 22630, 22633).

    That is worse than missing codes. A polluted covered-CPT set makes the coding
    agent accept procedures the policy does not cover, and CPT routing match on a
    contract number, so the failure is silent and permissive. Restricting to the
    "CPT/HCPCS Codes" and "ICD-10-CM Codes that Support Medical Necessity" sections
    fixes it — and a real code list that is short is far better than a long one that
    is wrong.
    """
    lowered = text.lower()

    def _section(heads: list[str]) -> str:
        for head in heads:
            start = lowered.find(head.lower())
            if start == -1:
                continue
            body = start + len(head)
            end = len(text)
            for marker in CODE_SECTION_ENDS:
                if marker.lower() == head.lower():
                    continue
                pos = lowered.find(marker.lower(), body)
                if pos != -1:
                    end = min(end, pos)
            return text[body:end]
        return ""

    cpts: list[str] = []
    for match in CODE_BLOCK_RE.finditer(_section(CPT_SECTION_HEADS)):
        code = match.group(1)
        if code not in cpts:
            cpts.append(code)

    icds: list[str] = []
    for match in ICD10_RE.finditer(_section(ICD_SECTION_HEADS)):
        code = match.group(1)
        if code not in icds:
            icds.append(code)
    return cpts, icds


# =============================================================================
# Loader
# =============================================================================


class CmsPdfLoader(PolicyLoader):
    """Load authentic CMS documents described by data/policies_real/retrieved.json.

    Each entry names an LCD/NCD PDF and, optionally, the Billing & Coding article
    that carries its codes. `reports` is populated on load() with a per-policy
    account of what succeeded — consult it rather than assuming.
    """

    def __init__(self, policies_dir: str | Path | None = None):
        self.dir = Path(policies_dir or DEFAULT_REAL_DIR)
        self.reports: list[IngestionReport] = []

    def manifest(self) -> list[dict]:
        path = self.dir / "retrieved.json"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. It records the CMS id, VERSION and retrieval date "
                f"of each document — CMS revises LCDs continuously, so results without "
                f"it are neither reproducible nor citable.")
        return json.loads(path.read_text(encoding="utf-8"))

    def load(self) -> list[RawPolicy]:
        self.reports = []
        policies: list[RawPolicy] = []

        for entry in self.manifest():
            pid = entry["policy_id"]
            pdf = self.dir / entry["raw_file"]
            warnings: list[str] = []
            if not pdf.exists():
                warnings.append(f"missing source file {pdf}")
                self.reports.append(IngestionReport(
                    policy_id=pid, source_pages=0, raw_chars=0, clean_chars=0,
                    coverage_section_found=False, coverage_heading_used=None,
                    coverage_chars=0, documentation_found=False, cpt_codes_found=0,
                    icd10_codes_found=0, codes_from=None, nbsp_replaced=0,
                    ligatures_normalised=0, lines_rejoined=0, warnings=warnings))
                continue

            raw_text, pages = _extract_pdf_text(pdf)
            clean, stats = clean_cms_text(raw_text)

            coverage, heading = _find_section(clean, SECTION_ALIASES, END_MARKERS)
            if not coverage:
                warnings.append(
                    "no coverage section found under any known heading "
                    f"({', '.join(SECTION_ALIASES)}) — the document may use another "
                    "vocabulary; nothing was chunked as criteria")
            documentation, _ = _find_section(clean, DOC_SECTION_ALIASES, END_MARKERS)

            # Codes come from the paired Billing & Coding article when present.
            article = entry.get("billing_article")
            cpts: list[str] = []
            icds: list[str] = []
            codes_from = None
            if article:
                art_pdf = self.dir / article["raw_file"]
                if art_pdf.exists():
                    art_raw, _ = _extract_pdf_text(art_pdf)
                    art_clean, _ = clean_cms_text(art_raw)
                    cpts, icds = _extract_codes(art_clean)
                    codes_from = article["cms_id"]
                else:
                    warnings.append(f"billing article {art_pdf} missing — no codes")
            if not cpts:
                cpts, icds = _extract_codes(clean)
                codes_from = codes_from or entry["cms_id"]
                if not cpts:
                    warnings.append(
                        "no CPT/HCPCS codes found — CPT routing cannot fire for this "
                        "policy and requests will fall back to semantic retrieval")

            body = "\n\n".join(part for part in [
                f"COVERAGE INDICATIONS, LIMITATIONS, AND/OR MEDICAL NECESSITY\n{coverage}"
                if coverage else "",
                f"DOCUMENTATION REQUIREMENTS\n{documentation}" if documentation else "",
            ] if part)

            policies.append(RawPolicy(
                policy_id=pid, title=entry["title"],
                policy_type=entry.get("policy_type", "LCD"),
                source_file=entry["raw_file"],
                text=body or clean,
                cpt_codes=cpts, covered_icd10=icds))

            self.reports.append(IngestionReport(
                policy_id=pid, source_pages=pages, raw_chars=len(raw_text),
                clean_chars=len(clean), coverage_section_found=bool(coverage),
                coverage_heading_used=heading, coverage_chars=len(coverage),
                documentation_found=bool(documentation), cpt_codes_found=len(cpts),
                icd10_codes_found=len(icds), codes_from=codes_from,
                nbsp_replaced=stats["nbsp"], ligatures_normalised=stats["ligatures"],
                lines_rejoined=stats["joined"], warnings=warnings))

        return policies

    def write_policy_index(self, policies: list[RawPolicy]) -> Path:
        """Emit policy_index.json in the SAME schema the synthetic corpus uses, so
        routing and the coding agent work against real policies with no code change
        — which is the swap the README promises."""
        # `file` must point at the EXTRACTED TEXT, not the source PDF. The index is
        # consumed by SyntheticTxtLoader, which read_text()s whatever `file` names —
        # pointing it at raw/L37848.pdf raised UnicodeDecodeError on the PDF's binary
        # header. `source_file` stays the PDF on the RawPolicy itself, because that
        # is the provenance a citation should carry.
        index = [{
            "policy_id": p.policy_id, "title": p.title,
            "service": p.title, "cpt_codes": p.cpt_codes,
            "covered_icd10": p.covered_icd10,
            "file": f"{p.policy_id}.txt",
            "source_document": p.source_file,
        } for p in policies]
        path = self.dir / "policy_index.json"
        path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
        return path

    def write_clean_text(self, policies: list[RawPolicy]) -> list[Path]:
        """Write the extracted plain text beside the raw PDFs. Regenerable, but
        having it on disk makes the extraction auditable by eye — you can see
        exactly what the chunker was given."""
        written = []
        for p in policies:
            path = self.dir / f"{p.policy_id}.txt"
            path.write_text(p.text, encoding="utf-8")
            written.append(path)
        return written
