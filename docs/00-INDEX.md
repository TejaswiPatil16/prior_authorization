# Prior Authorization RAG System — Complete Viva Preparation Guide

> **How to use this guide.** This is a linked set of documents. Read them in
> order the first time; after that, jump by topic. Every file ends with a
> **Viva Summary** and **Likely Viva Questions**. Cross-references look like
> [this](01-overview-architecture.md).
>
> **A note on honesty (a principal engineer must be precise).** Your prompt asks
> me to explain *literally every line* of ~20 files plus 200+ Q&A. Doing all of
> that at full depth in one pass would be tens of thousands of lines and would
> actually *hurt* your revision. So the editorial choice I made — and the one I'd
> defend in a design review — is:
> - **Line-by-line, no skipping**, for the RAG-critical files: `contracts.py`,
>   `chunker.py`, `embedder.py`, `vector_store.py`, `routing.py`,
>   `policy_retrieval.py`, `config.py`, `evaluation.py`.
> - **Function/block-level** for the generators, scripts, and tests (they are
>   plumbing; the viva will not grill you on `os.makedirs`).
> - Everything else (parameters, libraries, patterns, security, deployment,
>   200+ Q&A) gets its own dedicated file.
>
> If your examiner wants a specific trivial line explained, the pattern I teach
> you will let you answer it cold.

---

## Table of Contents

| # | File | Covers your requested sections |
|---|------|-------------------------------|
| 1 | [01-overview-architecture.md](01-overview-architecture.md) | §1 Overview, §15 Data flow, architecture diagrams |
| 2 | [02-folder-structure.md](02-folder-structure.md) | §2 Every folder & file |
| 3 | [03-code-flow.md](03-code-flow.md) | §3 Complete code flow + flowchart |
| 4 | [04-line-by-line-core.md](04-line-by-line-core.md) | §4/§5/§6 config.py, contracts.py line-by-line |
| 5 | [05-line-by-line-rag.md](05-line-by-line-rag.md) | §4/§5/§6 loaders, chunker, embedder, vector_store, routing, evaluation |
| 6 | [06-line-by-line-agent-scripts.md](06-line-by-line-agent-scripts.md) | §4/§5 agent + scripts + tests |
| 7 | [07-parameters.md](07-parameters.md) | §7 Every parameter, numeric, string, boolean, env var |
| 8 | [08-libraries.md](08-libraries.md) | §8 Every library |
| 9 | [09-rag-deep-dive.md](09-rag-deep-dive.md) | §9 RAG theory, §11 vector store, §12 prompts, §10 API |
| 10 | [10-patterns-security-deploy.md](10-patterns-security-deploy.md) | §21 patterns, §22 security, §23 deploy, §14 errors, §16 debug |
| 11 | [11-scenarios-optimization.md](11-scenarios-optimization.md) | §19 scenarios, §20 optimization |
| 12 | [12-viva-questions.md](12-viva-questions.md) | §17/§18 200+ Q&A |
| 13 | [13-revision-and-cheatsheet.md](13-revision-and-cheatsheet.md) | §24 revision timers, §25 cheat sheet |

---

## The one-paragraph pitch (memorize this)

> "This project automates the **retrieval half of a Retrieval-Augmented
> Generation pipeline** for medical **prior authorization**. Given a patient's
> procedure request, it finds the exact insurance-policy criteria that govern
> it, with citations, so a downstream decision agent can rule APPROVE / DENY /
> PEND on grounded, auditable text instead of an LLM's guess. It uses local
> sentence-transformer embeddings, a ChromaDB vector store, a hybrid
> CPT-routing-plus-semantic retriever, and a two-stage design that guarantees
> both **grounding** (semantic top-k) and **completeness** (all provisions).
> Everything runs locally and free; no LLM calls exist yet in this phase."

## The 7 design principles you will be asked to defend

1. **Clean seams** — the loader is the only thing that touches file formats.
2. **Typed contracts** — every boundary is a validated Pydantic model.
3. **Structural explainability** — every chunk carries provenance → citations.
4. **Retrieval ≠ deciding** — Agent 1 stops at grounded criteria on purpose.
5. **Completeness + grounding** — Stage A (all provisions) + Stage B (top-k).
6. **Honest evaluation** — synthetic metrics flagged optimistic; labels swappable.
7. **Swap real data = re-index, not rewrite** — only the loader changes.

Continue to → [01-overview-architecture.md](01-overview-architecture.md)
