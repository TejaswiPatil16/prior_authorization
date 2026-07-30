"""
chunker.py
----------
Semantic chunking: split a policy so each chunk holds ONE self-contained
criterion. Per the dissertation, chunk boundaries matter more than the search
step — a criterion split across two chunks can never be retrieved cleanly.

REAL-CMS HARDENING (why this is not a 5-line regex):
Real LCD/NCD docs do NOT use tidy "Criterion 1:" markers. They use numbered
lists ("1."), lettered sub-items ("(a)"), bullets, "and/or" logic, and
requirements buried mid-paragraph. So chunking is a STRATEGY:

  MarkerChunkStrategy   - recognizes many enumeration styles + a prose fallback;
                          lettered/bulleted sub-items attach to their parent
                          criterion so a multi-condition criterion stays whole.
  RecursiveChunkStrategy- structure-aware splitter (paragraph/sentence bounds,
                          never mid-sentence) for unstructured prose.
  AutoChunkStrategy     - marker-based, falling back to recursive when no
                          criteria-like units are found.

Strategy is selected via config.chunk_strategy so you can compare strategies on
real docs WITHOUT touching the agent.
"""

import re
from abc import ABC, abstractmethod

from pa_system.core.config import settings
from pa_system.core.contracts import PolicyChunk, RawPolicy

# Known synthetic headers + generic ALL-CAPS heading detection covers real docs.
KNOWN_HEADERS = {
    "DESCRIPTION", "INDICATIONS AND LIMITATIONS OF COVERAGE", "COVERAGE CRITERIA",
    "INDICATIONS", "LIMITATIONS", "EXCLUSIONS", "DOCUMENTATION REQUIREMENTS",
    "COVERAGE INDICATIONS", "MEDICAL NECESSITY",
}
# Headings whose body holds the actual coverage rules.
CRITERIA_HEADING_RE = re.compile(r"coverage|indication|criteria|medical necessity|limitations", re.I)
EXCLUSION_HEADING_RE = re.compile(r"exclusion|not covered|non-?coverage", re.I)
DOC_HEADING_RE = re.compile(r"documentation", re.I)

# Top-level criterion markers (each starts a NEW chunk).
TOP_MARKERS = [
    ("criterion", re.compile(r"^\s*Criterion\s+(\d+)\s*[:.)]", re.I)),
    ("numbered",  re.compile(r"^\s*(\d+)\s*[.)]\s+\S")),
]
# Sub-item markers (attach to the CURRENT chunk; keep a criterion whole).
SUB_MARKERS = [
    ("lettered", re.compile(r"^\s*\(?[a-zA-Z]\)[.)]?\s+\S|^\s*[a-zA-Z]\s*[.)]\s+\S")),
    ("bullet",   re.compile(r"^\s*[-•*▪◦]\s+\S")),
]
# Prose requirement cues (used only when no enumeration exists at all).
MODAL_CUE_RE = re.compile(
    r"\b(must|shall|is required|are required|covered (only )?(when|if)|"
    r"considered medically necessary (only )?(when|if))\b", re.I)
# Nested conditional logic worth flagging for a future phase.
CONDITIONAL_CUE_RE = re.compile(r"\b(unless|except|provided that|if\b|and/or|either|whichever)\b", re.I)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


def _normalize(text: str) -> str:
    """Collapse internal whitespace/newlines to single spaces."""
    return re.sub(r"\s+", " ", text).strip()


def _is_heading(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if s.upper() in KNOWN_HEADERS:
        return True
    # Generic heading: short, mostly uppercase letters, not a sentence.
    letters = [c for c in s if c.isalpha()]
    if letters and len(s) <= 60 and not s.endswith("."):
        if sum(c.isupper() for c in letters) / len(letters) > 0.8:
            return True
    return False


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Return [(heading, body), ...] preserving order. The pre-heading preamble
    is returned under the heading 'HEADER'."""
    sections: list[tuple[str, list[str]]] = [("HEADER", [])]
    for line in text.splitlines():
        if _is_heading(line):
            sections.append((line.strip(), []))
        else:
            sections[-1][1].append(line)
    return [(h, "\n".join(body).strip()) for h, body in sections]


def _classify(line: str):
    """-> ('top', style, number) | ('sub', style, None) | ('body', None, None)."""
    for style, rx in TOP_MARKERS:
        m = rx.match(line)
        if m:
            return "top", style, int(m.group(1))
    for style, rx in SUB_MARKERS:
        if rx.match(line):
            return "sub", style, None
    return "body", None, None


class ChunkStrategy(ABC):
    name = "base"

    @abstractmethod
    def chunk(self, raw: RawPolicy) -> list[PolicyChunk]:
        ...

    def _make(self, raw, section, text, criterion_no=None, marker_style=None) -> PolicyChunk:
        norm = _normalize(text)
        return PolicyChunk(
            policy_id=raw.policy_id, policy_title=raw.title, policy_type=raw.policy_type,
            section=section, criterion_no=criterion_no, text=norm, source_file=raw.source_file,
            cpt_codes=raw.cpt_codes, covered_icd10=raw.covered_icd10,
            chunk_strategy=self.name, marker_style=marker_style,
            has_conditional_logic=bool(CONDITIONAL_CUE_RE.search(norm)),
        )


class MarkerChunkStrategy(ChunkStrategy):
    """Marker-aware criterion chunker robust to multiple real-CMS styles."""

    name = "marker"

    @staticmethod
    def _has_top_marker(body: str) -> bool:
        return any(_classify(line)[0] == "top" for line in body.splitlines())

    def _criteria_from_markers(self, raw, body) -> list[PolicyChunk]:
        """Split an enumerated region. Sub-items (a/b/bullets) attach to their
        parent criterion. Any preamble BEFORE the first top marker is dropped
        (it's a lead-in sentence, not a criterion)."""
        chunks, cur_lines, cur_no, cur_style, started = [], [], None, None, False

        def flush():
            nonlocal cur_lines, cur_no, cur_style
            if started and cur_lines and _normalize("\n".join(cur_lines)):
                chunks.append(self._make(raw, "criterion", "\n".join(cur_lines),
                                         criterion_no=cur_no, marker_style=cur_style))
            cur_lines, cur_no, cur_style = [], None, None

        for line in body.splitlines():
            kind, style, number = _classify(line)
            if kind == "top":
                flush()
                cur_lines, cur_no, cur_style, started = [line], number, style, True
            elif started:
                # sub-items and continuation lines stay with the current criterion
                cur_lines.append(line)
            # else: preamble before the first marker -> ignore
        flush()
        return chunks

    def _criteria_from_prose(self, raw, body) -> list[PolicyChunk]:
        """No enumeration: extract sentences carrying requirement cues so a rule
        buried mid-paragraph still becomes its own chunk."""
        out = []
        for sent in SENTENCE_SPLIT_RE.split(body):
            if MODAL_CUE_RE.search(sent) and len(_normalize(sent)) >= 40:
                out.append(self._make(raw, "criterion", sent, marker_style="prose"))
        return out

    def chunk(self, raw: RawPolicy) -> list[PolicyChunk]:
        sections = _split_sections(raw.text)
        chunks: list[PolicyChunk] = []

        # 1) criteria region(s): headings whose body holds the coverage rules.
        candidate_regions = [(h, b) for h, b in sections if CRITERIA_HEADING_RE.search(h) and b]
        if not candidate_regions:
            candidate_regions = [("BODY", raw.text)]  # real doc w/ no clear heading

        # Prefer enumerated regions; only fall to prose when NONE are enumerated.
        enumerated = [(h, b) for h, b in candidate_regions if self._has_top_marker(b)]
        if enumerated:
            for _, body in enumerated:
                chunks.extend(self._criteria_from_markers(raw, body))
        else:
            for _, body in candidate_regions:
                chunks.extend(self._criteria_from_prose(raw, body))

        # 2) exclusions (DENY triggers) and 3) documentation (PEND lever)
        for h, b in sections:
            if not b:
                continue
            if EXCLUSION_HEADING_RE.search(h):
                chunks.append(self._make(raw, "exclusion", b, marker_style="section"))
            elif DOC_HEADING_RE.search(h):
                chunks.append(self._make(raw, "documentation", b, marker_style="section"))
        return chunks


class RecursiveChunkStrategy(ChunkStrategy):
    """Structure-aware fallback for unstructured prose. Respects paragraph and
    list boundaries; only ever subdivides on SENTENCE boundaries so a chunk
    never cuts mid-sentence. Bounded by config.chunk_min_chars / chunk_max_chars."""

    name = "recursive"

    def chunk(self, raw: RawPolicy) -> list[PolicyChunk]:
        paras = [p.strip() for p in re.split(r"\n\s*\n", raw.text) if p.strip()]
        units: list[str] = []
        buf = ""
        for para in paras:
            # Long paragraph: break into sentence-bounded pieces.
            if len(para) > settings.chunk_max_chars:
                if buf:
                    units.append(buf)
                    buf = ""
                piece = ""
                for sent in SENTENCE_SPLIT_RE.split(para):
                    if len(piece) + len(sent) + 1 > settings.chunk_max_chars and piece:
                        units.append(piece)
                        piece = sent
                    else:
                        piece = (piece + " " + sent).strip()
                if piece:
                    units.append(piece)
            elif len(buf) + len(para) + 1 <= settings.chunk_max_chars:
                buf = (buf + "\n" + para).strip()
            else:
                if buf:
                    units.append(buf)
                buf = para
        if buf:
            units.append(buf)

        # Merge any sub-min fragments forward so we avoid context-poor chunks.
        merged: list[str] = []
        for u in units:
            if merged and len(u) < settings.chunk_min_chars:
                merged[-1] = merged[-1] + " " + u
            else:
                merged.append(u)
        return [self._make(raw, "other", u, marker_style="recursive") for u in merged]


class AutoChunkStrategy(ChunkStrategy):
    """Try marker-based; fall back to recursive only when no criteria emerge."""

    name = "auto"

    def chunk(self, raw: RawPolicy) -> list[PolicyChunk]:
        marker = MarkerChunkStrategy().chunk(raw)
        if any(c.section == "criterion" for c in marker):
            return marker
        return RecursiveChunkStrategy().chunk(raw)


def get_strategy(name: str | None = None) -> ChunkStrategy:
    name = (name or settings.chunk_strategy).lower()
    return {"auto": AutoChunkStrategy, "marker": MarkerChunkStrategy,
            "recursive": RecursiveChunkStrategy}.get(name, AutoChunkStrategy)()


def chunk_policy(raw: RawPolicy, strategy: str | None = None) -> list[PolicyChunk]:
    """Chunk a policy and stamp each criterion with a UNIQUE sequence number.

    `criterion_no` is whatever the document itself says, and real policies reuse
    those numbers: an LCD covering several device categories restarts at 1 for each.
    Measured on the ingested corpus — L33822 yields criteria numbered 1,2,1,2,3,4,5
    and NCD 220.2 yields 1,2,3,1,2. Anything that keys by criterion_no alone loses
    the earlier duplicate without a word.

    `criterion_seq` is assigned here, in chunk order, so identity is unique while
    citations keep the policy's own numbering.
    """
    chunks = get_strategy(strategy).chunk(raw)
    seq = 0
    for chunk in chunks:
        if chunk.section == "criterion":
            seq += 1
            chunk.criterion_seq = seq
    return chunks
