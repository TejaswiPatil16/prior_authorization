# 04 — Line-by-Line: `config.py` & `contracts.py` (§4, §5, §6)

← [03 Code Flow](03-code-flow.md) | Next → [05-line-by-line-rag.md](05-line-by-line-rag.md)

> For each line/block I give: **what · why · syntax reason · Python internals ·
> if-removed · alternatives · interview hook.** Trivial lines are grouped; every
> line is covered.

---
<a id="config"></a>
## `src/pa_system/core/config.py`

```python
from pathlib import Path
```
- **What:** import `Path`, an object-oriented filesystem path.
- **Why/syntax:** `Path` gives cross-platform paths (`/` vs `\` handled) and
  operator overloading (`a / b`).
- **Internals:** `pathlib` picks `PosixPath`/`WindowsPath` at runtime by OS.
- **If removed:** `NameError`; you'd fall back to `os.path.join` strings.
- **Alternative:** `os.path`. `pathlib` is the modern, readable choice.
- **Interview:** *Why pathlib over os.path?* → OO, chainable, OS-agnostic, `/`.

```python
from pydantic_settings import BaseSettings, SettingsConfigDict
```
- **What:** base class that loads config from env/`.env`, plus its config holder.
- **Why:** twelve-factor config — settings come from the environment, secrets
  never hard-coded.
- **If removed:** you'd hand-roll `os.environ.get` + validation.
- **Interview:** *Difference between pydantic BaseModel and BaseSettings?* →
  `BaseSettings` auto-reads env vars / `.env`; `BaseModel` does not.

```python
PROJECT_ROOT = Path(__file__).resolve().parents[3]
```
- **What:** absolute path to the repo root.
- **Why:** every data path is derived from it, so the code runs from any CWD.
- **Internals:** `__file__` = this file's path; `.resolve()` → absolute, symlinks
  resolved; `.parents[3]` climbs 4 levels (`core`→`pa_system`→`src`→**root**).
- **If removed:** all default paths break.
- **Alternative:** `os.getcwd()` (fragile — depends where you launch) or an env
  var. Deriving from `__file__` is robust.
- **Interview:** *Why `parents[3]` not a hard-coded path?* → portability;
  independent of where the script is launched.

```python
class Settings(BaseSettings):
```
- **What:** the config schema/class. **Why class:** groups related fields with
  types + validation + a single shared instance (Singleton-ish). **Design
  pattern:** centralized configuration object.

```python
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
```
- **What:** tells Pydantic where `.env` is, its encoding, and to ignore unknown
  keys.
- **Why each:** `env_file` → load secrets; `utf-8` → policy text special chars;
  `extra="ignore"` → a stray var in `.env` won't crash startup.
- **If `extra="ignore"` removed:** default is `"ignore"` in pydantic-settings for
  env, but explicit is safer; without it a typo'd env var could raise.
- **Interview:** *What does `extra="ignore"` do?* → unknown env keys are dropped,
  not errors.

### The settings fields (each: what · why this value · effect of change)
Full parameter deep-dive is in [07-parameters.md](07-parameters.md); here, the line meaning:

```python
    llm_provider: str = "gemini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
```
- **What:** LLM provider selector + credentials + model ids. **Type annotation
  `: str`** makes Pydantic validate/coerce to string. **Default `""`** for keys
  = "not set" (safe: no secret in code). **Why defaults at all:** the app boots
  without a `.env`. **If removed:** those become required → crash if `.env`
  absent. **Note:** *no LLM is called in this phase* — these are wired for later.

```python
    embedding_model: str = "all-MiniLM-L6-v2"
```
- **What:** the sentence-transformers model name. **Why this one:** 80MB,
  384-dim, CPU-fast, free, good enough for short policy text. **Effect of
  change:** you MUST rebuild the index (dimensions/geometry change). See
  [scenarios](11-scenarios-optimization.md).

```python
    chroma_dir: str = str(PROJECT_ROOT / "data" / "chroma")
    collection_name: str = "cms_policies"
```
- **What:** where Chroma persists + the collection ("table") name. `str(...)`
  because Pydantic field is typed `str` (Chroma accepts a string path).
- **If `collection_name` changes:** you point at a different/empty collection →
  must rebuild.

```python
    top_k: int = 4
    chunk_min_chars: int = 200
```
- **What:** number of semantic results; minimum chunk size. **Why 4:** enough to
  ground without noise on small policies. **Why 200:** avoid context-poor chunks.
  See [parameters](07-parameters.md#top_k).

```python
    chunk_strategy: str = "auto"
    chunk_max_chars: int = 600
```
- **What:** chunking mode + recursive upper bound. **`auto`** = marker-first,
  recursive fallback.

```python
    max_criteria_inline: int = 12
```
- **What:** above this criterion count a policy is flagged "oversize" for
  hierarchical/HITL handling. **Why 12:** heuristic ceiling before dumping a huge
  list downstream is unwise.

```python
    retrieval_mode: str = "hybrid"
```
- **What:** `hybrid` (CPT routing + semantic) vs `semantic` (ablation). Drives
  the whole routing branch.

```python
    policies_dir: str = str(PROJECT_ROOT / "data" / "policies")
    fhir_dir: str = str(PROJECT_ROOT / "data" / "fhir")
```
- **What:** input data locations, derived from root.

```python
    @property
    def project_root(self) -> Path:
        return PROJECT_ROOT
```
- **What:** read-only accessor exposing the root as a `Path`. **Why `@property`:**
  call as `settings.project_root` (attribute syntax, no parens), read-only.
- **Interview:** *Why a property, not a field?* → computed/read-only; not loaded
  from env.

```python
settings = Settings()
```
- **What:** instantiate **once** at import; everyone imports this shared object.
- **Why:** Singleton-like — consistent config everywhere, created eagerly so
  misconfig fails fast.
- **Internals:** on construction Pydantic reads `.env` + env vars, validates
  types, fills defaults.
- **If removed:** modules importing `settings` get `ImportError`.
- **Interview:** *Is this a true Singleton?* → Not enforced by language, but the
  module-level instance + Python's module cache makes it effectively one shared
  instance (import once, reused).

---
<a id="contracts"></a>
## `src/pa_system/core/contracts.py`

```python
from typing import Optional
from pydantic import BaseModel, Field
```
- **`Optional[X]`** = `X | None`; documents "may be absent." **`BaseModel`** =
  validated data class. **`Field`** = per-field defaults/metadata.
- **Interview:** *Why Pydantic model over a plain dict or `@dataclass`?* →
  runtime type validation at boundaries, JSON (de)serialization, clear schema.
  A dataclass validates nothing at runtime.

### Class `RawPolicy` — a policy *before* chunking
```python
class RawPolicy(BaseModel):
    policy_id: str
    title: str
    policy_type: str
    source_file: str
    text: str
    cpt_codes: list[str] = Field(default_factory=list)
    covered_icd10: list[str] = Field(default_factory=list)
```
- **Why class:** it's the stable output shape of *any* loader (the seam).
- **Each field:** `policy_id` primary key; `policy_type` "LCD"/"NCD"/"UNKNOWN";
  `source_file` = provenance; `text` = clean body; code lists route/cite.
- **`Field(default_factory=list)`:** creates a **new** empty list per instance.
  - **Why not `= []`:** a bare `[]` default is a *shared mutable* — the classic
    Python gotcha where every instance mutates the same list. `default_factory`
    calls `list()` fresh each time.
  - **Interview (very common):** *Why `default_factory=list` instead of `[]`?* →
    to avoid the shared-mutable-default bug.
- **If removed (the whole class):** loaders have no output type; downstream
  breaks. **Alternative:** a dict — but you lose validation + autocomplete.

### Class `PolicyChunk` — one retrievable rule + metadata
```python
    policy_id, policy_title, policy_type, section: str
    criterion_no: Optional[int] = None
    text, source_file: str
    cpt_codes, covered_icd10: list[str] = Field(default_factory=list)
    chunk_strategy: str = "marker"
    marker_style: Optional[str] = None
    has_conditional_logic: bool = False
```
- **`section`** ∈ {criterion, exclusion, documentation, other} — drives Stage A
  filtering and DENY/PEND semantics downstream.
- **`criterion_no: Optional[int] = None`** — numbered criteria carry 1,2,3…;
  everything else `None`. **Why Optional:** exclusions/docs have no number.
- **`chunk_strategy` / `marker_style` / `has_conditional_logic`** — *auditability*:
  record how the chunk was produced, so when real CMS docs flow through you know
  which strategy handled each chunk and whether nested logic exists.
- **Interview:** *Why store how a chunk was made?* → auditability &
  explainability; lets you debug retrieval failures by strategy.

```python
    def chunk_id(self) -> str:
        suffix = f"crit{self.criterion_no}" if self.criterion_no is not None else self.section
        return f"{self.policy_id}::{suffix}::{abs(hash(self.text)) % 100000}"
```
- **What:** stable unique primary key for the vector store.
- **Why the parts:** `policy_id` namespaces; `crit{n}`/section disambiguates;
  `hash(text) % 100000` avoids collisions when two chunks share a number but
  differ in text.
- **Internals:** `hash()` is Python's built-in hash; `abs()` because hashes can
  be negative; `% 100000` shortens it.
- **Caveat to state in viva:** `hash()` of strings is **randomized per process**
  (PYTHONHASHSEED) unless disabled — so ids are stable *within a build run* (all
  chunks hashed in one process) but could differ across runs. Since
  `reset_collection()` wipes and rebuilds each time, that's fine here.
  **Improvement:** use `hashlib.md5(text).hexdigest()[:8]` for cross-run
  stability. *(Great "possible improvement" answer.)*
- **Complexity:** O(len(text)) to hash. **If removed:** `add_chunks` has no ids.

```python
    def label(self) -> str:
        if self.section == "criterion" and self.criterion_no is not None:
            return f"Criterion {self.criterion_no}"
        return self.section.capitalize()
```
- **What:** human label for citations ("Criterion 2", "Exclusion").
- **Why:** explainability — printed in results and used by future citation.

```python
    def embedding_text(self) -> str:
        return f"[{self.policy_id} · {self.policy_title} · {self.label()}] {self.text}"
```
- **What:** the text we actually embed — chunk text **prefixed** with policy id,
  title, label.
- **Why (important):** a chunk retrieved in isolation still encodes *which policy*
  it's from. This measurably improves retrieval and makes the stored vector
  self-describing. **This is a "context-enrichment" / "prepend-metadata"
  technique.**
- **If removed (embed bare `text`):** cross-policy confusion rises; a criterion
  about "6 months therapy" could match the wrong policy.
- **Interview:** *Why embed metadata with the text?* → disambiguation + better
  recall; the embedding carries provenance.

### Class `RetrievedChunk`
```python
class RetrievedChunk(BaseModel):
    chunk: PolicyChunk
    score: float
```
- **What:** a chunk + its similarity score (nested model). **`score: float`** =
  cosine similarity in [−1,1]. **Why nest:** keep the chunk intact and attach the
  score without polluting `PolicyChunk`.

### Class `PolicyCandidate`
```python
    policy_id: str
    title: Optional[str] = None
    score: float
    tier: str
```
- **What:** a policy the router thinks applies. **`tier`** records which routing
  tier fired (`cpt_exact`/`cpt_multi`/`semantic`) — for audit/metrics.
- **Why a list of these, not one:** real requests can map to several policies (or
  none). Never assume exactly one governing policy.

### Class `PARequest` — input to the agent
```python
    case_id: str
    cpts: list[str] = Field(default_factory=list)
    requested_service: str
    icd10: list[str] = Field(default_factory=list)
    clinical_text: str
```
- **`cpts` is a LIST:** real requests can carry multiple procedure codes.
- **`clinical_text`:** the string embedded as the query. Built deterministically
  now; an LLM summary could replace it later via the same field (interface
  stability).

### Class `RetrievalResult` — output of the agent
```python
    request: PARequest
    candidate_policies: list[PolicyCandidate] = Field(default_factory=list)
    routing_method: str
    applicable_criteria: list[PolicyChunk] = Field(default_factory=list)
    applicable_provisions: list[PolicyChunk] = Field(default_factory=list)
    top_matches: list[RetrievedChunk] = Field(default_factory=list)
    oversize_policies: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
```
- **Two truths in one object:** `applicable_*` = **completeness** (Stage A, every
  provision); `top_matches` = **grounding** (Stage B, ranked). `oversize_policies`
  + `notes` = audit flags.
- **Why one combined object:** the next agent needs both relevance *and* the
  guarantee that nothing required was dropped.

```python
    @property
    def governing_policy_id(self) -> Optional[str]:
        return self.candidate_policies[0].policy_id if self.candidate_policies else None
```
- **What:** convenience accessor for the top candidate, or `None`.
- **Why property + guard:** callers that legitimately need one policy can ask,
  without the model pretending there's always exactly one; the `if ... else None`
  avoids an `IndexError` on empty list.
- **Interview:** *Why guard with `if self.candidate_policies`?* → empty list would
  raise `IndexError` on `[0]`.

---

## Object lifecycle & memory (for §6 "object lifecycle")
- These models are **short-lived value objects**: created, passed down the
  pipeline, garbage-collected when out of scope. No caching, no shared state.
- Pydantic stores fields in `__dict__` (or slots in v2 internals); each instance
  is a small heap object. Lists use `default_factory` so no accidental sharing.
- **Inheritance:** all inherit `BaseModel` (validation, `.model_dump()`,
  `.model_validate()`). **Polymorphism:** none among these; the *strategy*
  classes in the chunker are where polymorphism lives (see next file).

## Viva Summary
- `config.py` = one Pydantic `Settings` singleton, paths derived from
  `PROJECT_ROOT`, secrets from `.env`.
- `contracts.py` = six value objects; the two that matter most are `PolicyChunk`
  (with `chunk_id`, `label`, `embedding_text`) and `RetrievalResult` (completeness
  + grounding + audit).
- Know **`default_factory=list`**, **`embedding_text` prepending**, and the
  **`hash()` randomization caveat** cold.

## Likely Viva Questions
1. *Why `default_factory=list`?* → avoid shared mutable default.
2. *Why prepend policy info in `embedding_text`?* → disambiguation + recall.
3. *Is `settings` a Singleton?* → effectively yes via module cache.
4. *What could make `chunk_id` unstable across runs?* → `hash()` randomization;
   fix with `hashlib`.
5. *Why `Optional[int]` for `criterion_no`?* → non-criterion chunks have no number.
6. *Why return a list of candidates?* → a request may govern to several/none.
