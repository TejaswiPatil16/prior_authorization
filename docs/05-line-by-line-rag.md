# 05 — Line-by-Line: The RAG Pipeline (§4, §5, §6, §11)

← [04 Core](04-line-by-line-core.md) | Next → [06-line-by-line-agent-scripts.md](06-line-by-line-agent-scripts.md)

Covers `loaders.py`, `chunker.py`, `embedder.py`, `vector_store.py`,
`routing.py`, `evaluation.py`.

---
## `rag/loaders.py` — the ingestion seam

```python
import json
from abc import ABC, abstractmethod
from pathlib import Path
from pa_system.core.config import settings
from pa_system.core.contracts import RawPolicy
```
- **`json`** parse index/text; **`abc`** define an abstract interface;
  **`Path`** filesystem; **settings/RawPolicy** config + output type.
- **Interview:** *What is `abc`?* → Abstract Base Classes: declare methods a
  subclass *must* implement; enforce an interface.

```python
class PolicyLoader(ABC):
    @abstractmethod
    def load(self) -> list[RawPolicy]:
        ...
```
- **What:** the loader **interface** — any loader must return `list[RawPolicy]`.
- **Why abstract:** decouples the pipeline from *how* policies are read (Strategy
  / Dependency-Inversion). You can't instantiate `PolicyLoader` directly.
- **`...`** (Ellipsis) = empty body placeholder (like `pass`).
- **If removed:** you lose the enforced contract; concrete loaders could drift.
- **Design pattern:** **Strategy** (interchangeable loaders) + **Dependency
  Inversion** (agent depends on the abstraction).

```python
class SyntheticTxtLoader(PolicyLoader):
    def __init__(self, policies_dir: str | None = None):
        self.policies_dir = Path(policies_dir or settings.policies_dir)
```
- **Constructor:** optional dir override, else config default (`or` short-circuit).
- **`str | None`** = union type hint. **`Path(...)`** wraps for path ops.
- **Why override-able:** tests can point at a fixture dir.

```python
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
```
- **Line by line:**
  - read+parse `policy_index.json` (the catalog).
  - loop each policy entry; read its `.txt` as UTF-8.
  - `policy_type` inferred from the id prefix (`NCD…` → NCD else LCD).
  - `.get("cpt_codes", [])` → safe default if key missing.
  - build a validated `RawPolicy`.
- **`encoding="utf-8"` everywhere:** policy text has special chars (·, –); avoids
  Windows codepage errors. **If removed:** `UnicodeDecodeError` risk on Windows.
- **Exceptions:** `FileNotFoundError` (missing index/file), `KeyError` (missing
  required field), `json.JSONDecodeError` (malformed).
- **Complexity:** O(P) policies × file size. **Interview:** *Why `.get` with a
  default vs `[]` indexing?* → tolerate optional metadata without `KeyError`.

```python
class HtmlPolicyLoader(PolicyLoader):
    def load(self):
        raise NotImplementedError("... documented stub ...")
class PdfPolicyLoader(PolicyLoader):
    def load(self):
        raise NotImplementedError("... documented stub ...")
```
- **What:** deliberate stubs for real CMS HTML/PDF.
- **Why keep non-working code:** they *document the seam* — the exact contract a
  future loader must satisfy (clean UTF-8 meeting the cleanliness contract).
- **Interview:** *Why raise `NotImplementedError` instead of deleting them?* →
  signal intended extension points; fail loudly if used prematurely.

---
## `rag/chunker.py` — semantic chunking (the hardest file)

### Imports & module patterns
```python
import re
from abc import ABC, abstractmethod
from pa_system.core.config import settings
from pa_system.core.contracts import PolicyChunk, RawPolicy
```
- **`re`** regular expressions (the whole file is pattern-driven).

```python
KNOWN_HEADERS = {"DESCRIPTION", "COVERAGE CRITERIA", "EXCLUSIONS", ...}
```
- **What:** a **set** of exact section titles. **Why a set:** O(1) membership
  test (`s.upper() in KNOWN_HEADERS`). **If a list:** O(n) lookups — negligible
  here but set is idiomatic.

```python
CRITERIA_HEADING_RE = re.compile(r"coverage|indication|criteria|medical necessity|limitations", re.I)
EXCLUSION_HEADING_RE = re.compile(r"exclusion|not covered|non-?coverage", re.I)
DOC_HEADING_RE = re.compile(r"documentation", re.I)
```
- **What:** compiled regexes identifying which heading holds rules / exclusions /
  docs. **`re.I`** = case-insensitive. **`non-?coverage`** = optional hyphen.
- **Why `re.compile` at module load:** compile once, reuse many times (faster
  than recompiling per call).
- **Interview:** *Why compile regexes at module level?* → one-time compilation,
  reused across all policies.

```python
TOP_MARKERS = [
    ("criterion", re.compile(r"^\s*Criterion\s+(\d+)\s*[:.)]", re.I)),
    ("numbered",  re.compile(r"^\s*(\d+)\s*[.)]\s+\S")),
]
SUB_MARKERS = [
    ("lettered", re.compile(r"^\s*\(?[a-zA-Z]\)[.)]?\s+\S|^\s*[a-zA-Z]\s*[.)]\s+\S")),
    ("bullet",   re.compile(r"^\s*[-•*▪◦]\s+\S")),
]
```
- **THE central design idea:** **TOP** markers *start a new chunk*; **SUB**
  markers *attach to the current chunk*. This keeps a multi-part criterion whole.
- **Regex decode (say this in viva):**
  - `^\s*` start, optional leading space.
  - `Criterion\s+(\d+)` literal + spaces + **captured** number (group 1).
  - `[:.)]` a colon/dot/paren after the number.
  - `(\d+)\s*[.)]\s+\S` matches "1. text" or "2) text" (number, dot/paren, space,
    a non-space so empty "1." lines don't match).
  - lettered `\(?[a-zA-Z]\)` matches "(a)" or "a)".
  - bullet char class `[-•*▪◦]`.
- **If SUB were treated as TOP:** "1. …a. …b." would explode into 3 chunks —
  breaking a single criterion. *(This is exactly what the messy-CMS test guards.)*

```python
MODAL_CUE_RE = re.compile(r"\b(must|shall|is required|are required|covered (only )?(when|if)|...)\b", re.I)
CONDITIONAL_CUE_RE = re.compile(r"\b(unless|except|provided that|if\b|and/or|either|whichever)\b", re.I)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")
```
- **`MODAL_CUE_RE`** finds requirement sentences in *prose* (no enumeration).
- **`CONDITIONAL_CUE_RE`** flags nested logic to warn later phases.
- **`SENTENCE_SPLIT_RE`** splits on whitespace that **follows** `.?!` (lookbehind
  `(?<=...)`) and **precedes** a capital/paren (lookahead `(?=...)`) — so it
  doesn't split "e.g." or decimals. **`\b`** = word boundary.
- **Interview:** *What are lookbehind/lookahead?* → zero-width assertions that
  match position without consuming characters.

### Helper functions
```python
def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()
```
- Collapse any whitespace run to one space; trim. **Why:** stable, compact chunk
  text (multiline criteria become one clean line). **Complexity:** O(n).

```python
def _is_heading(line: str) -> bool:
    s = line.strip()
    if not s: return False
    if s.upper() in KNOWN_HEADERS: return True
    letters = [c for c in s if c.isalpha()]
    if letters and len(s) <= 60 and not s.endswith("."):
        if sum(c.isupper() for c in letters) / len(letters) > 0.8:
            return True
    return False
```
- **What:** is this line a section heading? Known title OR a **generic** heading
  (short, >80% uppercase letters, no trailing period).
- **Why the generic branch:** real CMS headings we didn't hardcode still get
  detected. **`sum(c.isupper() ...)/len(letters)`** = uppercase ratio.
- **If removed:** sections wouldn't split → everything becomes one blob.
- **Edge case:** a short ALL-CAPS *sentence* ending without a period could be
  misread as a heading (accepted trade-off).

```python
def _split_sections(text: str) -> list[tuple[str, str]]:
    sections = [("HEADER", [])]
    for line in text.splitlines():
        if _is_heading(line):
            sections.append((line.strip(), []))
        else:
            sections[-1][1].append(line)
    return [(h, "\n".join(body).strip()) for h, body in sections]
```
- **What:** partition text into `(heading, body)` pairs, order preserved;
  pre-heading preamble bucketed as "HEADER".
- **`sections[-1][1].append`** adds to the current section's body list.
- **Return:** join each body's lines back into a string.
- **Complexity:** O(L) lines. **Interview:** *Why keep a running `sections[-1]`?*
  → classic accumulator pattern while scanning lines.

```python
def _classify(line: str):
    for style, rx in TOP_MARKERS:
        m = rx.match(line)
        if m: return "top", style, int(m.group(1))
    for style, rx in SUB_MARKERS:
        if rx.match(line): return "sub", style, None
    return "body", None, None
```
- **What:** classify a line as top/sub/body + capture criterion number.
- **`m.group(1)`** = the captured digits; `int(...)` → number. **Returns a
  tuple** consumed by the marker splitter.

### `ChunkStrategy` base (abstract) + `_make` factory
```python
class ChunkStrategy(ABC):
    name = "base"
    @abstractmethod
    def chunk(self, raw: RawPolicy) -> list[PolicyChunk]: ...
    def _make(self, raw, section, text, criterion_no=None, marker_style=None) -> PolicyChunk:
        norm = _normalize(text)
        return PolicyChunk(policy_id=raw.policy_id, policy_title=raw.title,
            policy_type=raw.policy_type, section=section, criterion_no=criterion_no,
            text=norm, source_file=raw.source_file, cpt_codes=raw.cpt_codes,
            covered_icd10=raw.covered_icd10, chunk_strategy=self.name,
            marker_style=marker_style,
            has_conditional_logic=bool(CONDITIONAL_CUE_RE.search(norm)))
```
- **Why a base class + `_make`:** every strategy stamps chunks *identically*
  (strategy name, conditional flag, provenance). **Design pattern: Strategy** +
  a **Factory Method** (`_make`) + **Template** (shared `_make`, varying `chunk`).
- **`has_conditional_logic=bool(...search(norm))`** auto-flags if/unless/and-or.

### `MarkerChunkStrategy` (the primary strategy)
```python
    name = "marker"
    @staticmethod
    def _has_top_marker(body):
        return any(_classify(line)[0] == "top" for line in body.splitlines())
```
- **`@staticmethod`** — no `self` needed (pure helper). **`any(...)`** short-circuits.

```python
    def _criteria_from_markers(self, raw, body):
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
                cur_lines.append(line)
        flush()
        return chunks
```
- **Algorithm (state machine):** accumulate lines into the current criterion;
  when a new TOP marker appears, `flush()` the previous and start fresh. SUB
  lines and continuations append to the current. Preamble before the first TOP is
  ignored (`elif started`).
- **`nonlocal`** lets the inner `flush` reassign the enclosing locals. **Why an
  inner function:** flush logic is used twice (loop + final) — DRY.
- **Guard `_normalize(...)`** avoids emitting an empty criterion.
- **Complexity:** O(L). **Edge case:** two consecutive TOP markers → first flushes
  empty-safe.
- **Interview:** *Why `nonlocal`?* → mutate enclosing scope variables from a nested
  function (not `global`, not a new local).

```python
    def _criteria_from_prose(self, raw, body):
        out = []
        for sent in SENTENCE_SPLIT_RE.split(body):
            if MODAL_CUE_RE.search(sent) and len(_normalize(sent)) >= 40:
                out.append(self._make(raw, "criterion", sent, marker_style="prose"))
        return out
```
- **What:** fallback when a region has no enumeration — pull requirement
  sentences ("must", "shall") of length ≥ 40 chars.
- **Why length gate:** skip trivial fragments.

```python
    def chunk(self, raw):
        sections = _split_sections(raw.text)
        chunks = []
        candidate_regions = [(h, b) for h, b in sections if CRITERIA_HEADING_RE.search(h) and b]
        if not candidate_regions:
            candidate_regions = [("BODY", raw.text)]
        enumerated = [(h, b) for h, b in candidate_regions if self._has_top_marker(b)]
        if enumerated:
            for _, body in enumerated:
                chunks.extend(self._criteria_from_markers(raw, body))
        else:
            for _, body in candidate_regions:
                chunks.extend(self._criteria_from_prose(raw, body))
        for h, b in sections:
            if not b: continue
            if EXCLUSION_HEADING_RE.search(h):
                chunks.append(self._make(raw, "exclusion", b, marker_style="section"))
            elif DOC_HEADING_RE.search(h):
                chunks.append(self._make(raw, "documentation", b, marker_style="section"))
        return chunks
```
- **Steps:** (1) find rule-bearing regions (heading matches + non-empty body);
  fallback to whole doc. (2) **prefer enumerated** regions; only use prose
  extraction if none enumerate. (3) capture **exclusions** and **documentation**
  as their own chunks.
- **Why exclusions/docs matter:** exclusions are DENY triggers; documentation is
  a PEND lever downstream.
- **On LCD-PA-001 → 6 chunks** (4 criteria + exclusion + documentation).

### `RecursiveChunkStrategy` (fallback for unstructured prose)
```python
    name = "recursive"
    def chunk(self, raw):
        paras = [p.strip() for p in re.split(r"\n\s*\n", raw.text) if p.strip()]
        units, buf = [], ""
        for para in paras:
            if len(para) > settings.chunk_max_chars:
                if buf: units.append(buf); buf = ""
                piece = ""
                for sent in SENTENCE_SPLIT_RE.split(para):
                    if len(piece) + len(sent) + 1 > settings.chunk_max_chars and piece:
                        units.append(piece); piece = sent
                    else:
                        piece = (piece + " " + sent).strip()
                if piece: units.append(piece)
            elif len(buf) + len(para) + 1 <= settings.chunk_max_chars:
                buf = (buf + "\n" + para).strip()
            else:
                if buf: units.append(buf)
                buf = para
        if buf: units.append(buf)
        merged = []
        for u in units:
            if merged and len(u) < settings.chunk_min_chars:
                merged[-1] = merged[-1] + " " + u
            else:
                merged.append(u)
        return [self._make(raw, "other", u, marker_style="recursive") for u in merged]
```
- **Algorithm:** split into paragraphs; pack them into `units` up to
  `chunk_max_chars`; if a paragraph alone exceeds the max, split it on **sentence
  boundaries** (never mid-sentence); finally **merge** any sub-`chunk_min_chars`
  fragment into the previous unit.
- **Why bounds:** `chunk_max_chars` caps size (fits the embedder context and
  keeps chunks focused); `chunk_min_chars` prevents context-poor fragments.
- **These are the ONLY places `chunk_max_chars`/`chunk_min_chars` are used.**
- **Complexity:** O(total chars). **Interview:** *Why never split mid-sentence?* →
  preserves meaning so the embedding is coherent.

### `AutoChunkStrategy` + selectors
```python
    name = "auto"
    def chunk(self, raw):
        marker = MarkerChunkStrategy().chunk(raw)
        if any(c.section == "criterion" for c in marker):
            return marker
        return RecursiveChunkStrategy().chunk(raw)

def get_strategy(name=None):
    name = (name or settings.chunk_strategy).lower()
    return {"auto": AutoChunkStrategy, "marker": MarkerChunkStrategy,
            "recursive": RecursiveChunkStrategy}.get(name, AutoChunkStrategy)()

def chunk_policy(raw, strategy=None):
    return get_strategy(strategy).chunk(raw)
```
- **`AutoChunkStrategy`** = marker first, recursive only if no criteria emerged.
- **`get_strategy`** = a **Factory**: dict-dispatch on name, default `Auto`, `()`
  instantiates. **`chunk_policy`** = the public one-liner API.
- **Interview:** *Which pattern is `get_strategy`?* → Factory (creates the right
  Strategy object from a string).

---
## `rag/embedder.py`

```python
from functools import lru_cache
from pa_system.core.config import settings

@lru_cache(maxsize=1)
def get_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(settings.embedding_model)
```
- **`@lru_cache(maxsize=1)`** — memoize: load the 80MB model **once**, reuse
  forever (a lazy Singleton). **Import inside the function** so merely importing
  the module doesn't drag in PyTorch (keeps unit tests fast).
- **If `maxsize=1` removed / no cache:** the model reloads every call = seconds
  of latency each time. **Interview:** *How is a Singleton achieved here?* →
  `lru_cache` returns the same cached instance.

```python
def embed_texts(texts: list[str]) -> list[list[float]]:
    model = get_model()
    vecs = model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)
    return vecs.tolist()
```
- **What:** batch-encode strings → vectors. **`normalize_embeddings=True`** →
  unit length so cosine = dot product (pairs with Chroma cosine space).
- **`convert_to_numpy=True`** then `.tolist()` → plain Python lists (JSON-safe for
  Chroma). **Batching** is efficient (one forward pass).
- **If `normalize` removed:** cosine math still works but you'd rely on Chroma's
  normalization; keeping it explicit guarantees the invariant.

```python
def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]
```
- **What:** embed one string, return its vector. **Why reuse `embed_texts`:** same
  model + same normalization for query and chunks — **the key RAG invariant.**
- **Interview:** *Why must query and documents use the same embedder?* → else they
  live in different vector spaces and similarity is meaningless.

---
## `rag/vector_store.py` (§11 storage)

```python
import logging
import chromadb
from pa_system.core.config import settings
from pa_system.core.contracts import PolicyChunk, RetrievedChunk
logging.getLogger("chromadb.telemetry").setLevel(logging.CRITICAL)
```
- **What:** silence Chroma's noisy telemetry logger (posthog mismatch spam).
- **Why at import:** applies before any Chroma call. **If removed:** console
  floods with harmless "Failed to send telemetry" lines (ugly in a demo).

```python
def _client():
    return chromadb.PersistentClient(path=settings.chroma_dir,
        settings=chromadb.Settings(anonymized_telemetry=False))
```
- **`PersistentClient`** = on-disk store (survives restarts) vs in-memory.
  **`anonymized_telemetry=False`** = also disable telemetry at the client.
- **If in-memory instead:** index vanishes each run → must rebuild every time.

```python
def get_collection():
    return _client().get_or_create_collection(name=settings.collection_name,
        metadata={"hnsw:space": "cosine"})
```
- **What:** open (or create) the collection with **cosine** distance.
- **Why cosine:** correct metric for normalized sentence embeddings (Chroma
  defaults to L2/Euclidean, which is *wrong* here). **`hnsw:space`** configures
  the HNSW index metric. **This one line is a common bug source if omitted.**
- **Interview:** *Cosine vs Euclidean here?* → normalized vectors → cosine
  (angle) is the meaningful similarity; L2 would over-weight magnitude.

```python
def reset_collection():
    client = _client()
    try:
        client.delete_collection(settings.collection_name)
    except Exception:
        pass
    return client.get_or_create_collection(name=settings.collection_name,
        metadata={"hnsw:space": "cosine"})
```
- **What:** drop + recreate → **idempotent** rebuild (no stale/duplicate chunks).
- **`try/except Exception: pass`** — deleting a non-existent collection is fine.
- **Interview:** *Why reset before building?* → avoid duplicate ids/stale chunks;
  makes `build_index` safe to re-run.

```python
def _to_meta(c: PolicyChunk) -> dict:
    return {"policy_id": c.policy_id, "policy_title": c.policy_title, "policy_type": c.policy_type,
        "section": c.section, "criterion_no": c.criterion_no if c.criterion_no is not None else -1,
        "cpt_codes": ",".join(c.cpt_codes), "covered_icd10": ",".join(c.covered_icd10),
        "source_file": c.source_file, "chunk_strategy": c.chunk_strategy,
        "marker_style": c.marker_style or "", "has_conditional_logic": c.has_conditional_logic}
```
- **What:** flatten a chunk to Chroma metadata. **Chroma requires scalar values**
  (str/int/bool) → lists are **comma-joined**; `None` not allowed → `-1` sentinel
  for missing criterion number, `""` for missing marker_style.
- **Interview:** *Why `-1` and comma-join?* → Chroma metadata can't hold `None`
  or lists.

```python
def _from_meta(meta, document) -> PolicyChunk:
    cno = meta.get("criterion_no", -1)
    return PolicyChunk(..., criterion_no=None if cno in (-1, None) else int(cno),
        text=document,
        cpt_codes=meta["cpt_codes"].split(",") if meta.get("cpt_codes") else [],
        covered_icd10=meta["covered_icd10"].split(",") if meta.get("covered_icd10") else [],
        marker_style=meta.get("marker_style") or None,
        has_conditional_logic=bool(meta.get("has_conditional_logic", False)))
```
- **What:** the inverse — rebuild a `PolicyChunk` from stored metadata + text.
  Turns `-1`→`None`, splits comma strings back to lists, `""`→`None`.
- **Why a round-trip pair:** store scalars, reconstruct rich objects — keeps the
  rest of the code working with typed models.

```python
def add_chunks(collection, chunks, embeddings):
    collection.add(ids=[c.chunk_id() for c in chunks], embeddings=embeddings,
        documents=[c.text for c in chunks], metadatas=[_to_meta(c) for c in chunks])
```
- **What:** insert parallel lists — element *i* of ids/embeddings/documents/
  metadatas all describe chunk *i*. **Persisted** to disk immediately.

```python
def query(collection, query_vec, top_k, where=None) -> list[RetrievedChunk]:
    res = collection.query(query_embeddings=[query_vec], n_results=top_k, where=where)
    out = []
    for meta, doc, dist in zip(res["metadatas"][0], res["documents"][0], res["distances"][0]):
        out.append(RetrievedChunk(chunk=_from_meta(meta, doc), score=1.0 - dist))
    return out
```
- **What:** the core **similarity search**. `where` optionally filters by metadata
  *before* ranking. **`[0]`** unwraps the first query's results (you can query many
  vectors at once). **`score = 1.0 - dist`** because Chroma returns cosine
  *distance* = 1 − similarity.
- **Complexity:** HNSW approximate NN ≈ O(log N). **Interview:** *Why `1 - dist`?*
  → convert distance back to similarity for readable scores.

```python
def get_chunks(collection, policy_id, sections=None) -> list[PolicyChunk]:
    where = {"policy_id": policy_id}
    if sections:
        where = {"$and": [{"policy_id": policy_id}, {"section": {"$in": sections}}]}
    res = collection.get(where=where)
    chunks = [_from_meta(m, d) for m, d in zip(res["metadatas"], res["documents"])]
    chunks.sort(key=lambda c: (c.criterion_no if c.criterion_no is not None else 999, c.section))
    return chunks
```
- **What:** **metadata fetch, no vector search** — the deterministic Stage-A
  completeness set. **`$and`/`$in`** = Chroma filter operators.
- **`sort` key** = `(criterion_no or 999, section)` → numbered criteria first
  (1,2,3…), other sections after; stable ordering for display/audit.
- **Interview:** *Why is Stage A not a vector search?* → completeness must be
  exhaustive and deterministic, not similarity-ranked.

```python
def policy_ids(collection):
    res = collection.get()
    return sorted({m["policy_id"] for m in res["metadatas"]})
```
- Distinct policy ids via a **set comprehension**, sorted. (Utility.)

---
## `rag/routing.py`

```python
def _policy_index():
    path = Path(settings.policies_dir) / "policy_index.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
```
- Load the policy catalog; `[]` if absent (graceful). **Read by** the CPT tier.

```python
def _semantic_candidates(collection, query_vec, limit=3):
    hits = vector_store.query(collection, query_vec, top_k=max(limit * 3, settings.top_k))
    best, titles = {}, {}
    for h in hits:
        pid = h.chunk.policy_id
        titles[pid] = h.chunk.policy_title
        if h.score > best.get(pid, -2.0):
            best[pid] = h.score
    ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:limit]
    return [PolicyCandidate(policy_id=p, title=titles.get(p), score=s, tier="semantic") for p, s in ranked]
```
- **What:** rank *policies* by the **best chunk score** each contributes.
- **`top_k=max(limit*3, settings.top_k)`** — pull enough hits to cover several
  policies. **`best.get(pid, -2.0)`** — start below the −1 cosine floor so the
  first score always wins. **`sorted(..., reverse=True)[:limit]`** — top policies.
- **Interview:** *Why max score per policy, not sum/mean?* → a single strongly
  matching criterion is the signal that a policy governs; averaging dilutes it.

```python
def route(request, collection, query_vec, mode=None):
    mode = (mode or settings.retrieval_mode).lower()
    if mode == "semantic":
        return _semantic_candidates(collection, query_vec), "semantic"
    index = _policy_index()
    matches = [p for p in index if any(c in p.get("cpt_codes", []) for c in request.cpts)]
    if len(matches) == 1:
        p = matches[0]
        return [PolicyCandidate(policy_id=p["policy_id"], title=p.get("title"), score=1.0, tier="cpt_exact")], "cpt_exact"
    if len(matches) > 1:
        cands = [PolicyCandidate(policy_id=p["policy_id"], title=p.get("title"), score=1.0, tier="cpt_multi") for p in matches]
        return cands, "cpt_multi"
    return _semantic_candidates(collection, query_vec), "semantic_fallback"
```
- **Tiered routing:**
  1. `mode=="semantic"` → pure semantic (ablation), method `"semantic"`.
  2. else **CPT-exact**: exactly one policy shares a requested CPT → score 1.0.
  3. **CPT-multi**: several share → return all.
  4. **semantic_fallback**: no CPT match → semantic ranking.
- **`any(c in p.get("cpt_codes", []) for c in request.cpts)`** — overlap between
  request CPTs and policy CPTs. **Score 1.0** for CPT = deterministic certainty.
- **Why tiers:** CPT match is exact and cheap → try it first; semantic is the
  safety net. **Returns `(list, method_string)`** — the method is recorded for
  metrics/audit.
- **Interview:** *Why not always semantic?* → CPT routing is deterministic,
  explainable, and empirically higher-recall (the ablation proves it).

---
## `rag/evaluation.py`

```python
def load_labels(labels_path=None):
    path = Path(labels_path or (Path(settings.fhir_dir) / "retrieval_labels.json"))
    return json.loads(path.read_text(encoding="utf-8"))
```
- Load ground truth; path is **injectable** (a real test set drops in).

```python
def _is_determining(chunk, label):
    if chunk.policy_id != label["policy_id"]:
        return False
    if label["determining_section"] == "criterion":
        return chunk.section == "criterion" and chunk.criterion_no in label["determining_criteria"]
    return chunk.section == label["determining_section"]
```
- **What:** does this chunk match the labelled deciding provision? Matches on
  policy + section (+ criterion number for criteria). **Reused** for both
  recall (top-k) and completeness (Stage A).

```python
def evaluate(mode, labels_path=None, top_k=None):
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
        rank = next((i + 1 for i, rc in enumerate(result.top_matches) if _is_determining(rc.chunk, label)), 0)
        recall_ok = rank > 0
        recall_hits += recall_ok
        rr_sum += (1.0 / rank) if rank else 0.0
        completeness_ok = any(_is_determining(c, label) for c in result.applicable_provisions)
        completeness_hits += completeness_ok
        per_case.append({...})
    return {"mode": mode, "n": n,
        "routing_accuracy": routing_hits / n, "recall_at_k": recall_hits / n,
        "mrr": rr_sum / n, "completeness_cover": completeness_hits / n,
        "per_case": per_case, "caveat": SYNTHETIC_CAVEAT}
```
- **Metrics:**
  - **routing_accuracy** — right policy among candidates.
  - **recall@k** — deciding provision appears in top-k (`rank>0`).
  - **MRR** — mean of `1/rank`; rewards ranking it high; 0 if absent.
  - **completeness_cover** — deciding provision in the Stage-A set (should ≈ 1.0).
- **`next((expr for ... if cond), 0)`** — first matching rank or 0 (no match).
  **`routing_hits += routing_ok`** — `bool` adds as 1/0.
- **Honesty:** `SYNTHETIC_CAVEAT` string is attached — results are likely
  optimistic on synthetic data.
- **Interview:** *Why can recall<100% but completeness=100%?* → a thin query may
  rank the diagnosis criterion above the deciding one (top-k miss), yet Stage A
  pulls *all* provisions so the deciding one is still present.

---
## Viva Summary
- **loaders:** interface + working synthetic loader + documented stubs (Strategy).
- **chunker:** section split → TOP-starts-new / SUB-attaches → criteria +
  exclusions + docs; Auto = marker-then-recursive (Strategy + Factory + Template).
- **embedder:** cached model, normalized vectors, same embedder both sides.
- **vector_store:** cosine collection, scalar metadata round-trip, `query`
  (search) vs `get_chunks` (deterministic completeness).
- **routing:** CPT-exact → CPT-multi → semantic; records the method.
- **evaluation:** routing/recall/MRR/completeness vs a swappable labels file.

## Likely Viva Questions
1. *Why TOP vs SUB markers?* → keep a multi-part criterion whole.
2. *Why cosine space in Chroma?* → normalized embeddings; correct metric.
3. *Why is Stage A a metadata fetch, not a search?* → deterministic completeness.
4. *Why `lru_cache` on the model?* → load once; huge latency saving.
5. *Why record the routing tier?* → audit + metrics + explainability.
6. *Explain recall vs completeness divergence.* → top-k ranking vs exhaustive set.
