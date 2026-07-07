# 01 — Project Overview & Architecture (§1, §15)

← [Index](00-INDEX.md) | Next → [02-folder-structure.md](02-folder-structure.md)

---

## 1.1 What problem does this project solve?

**Real-world analogy.** Before your insurance pays for an expensive surgery, a
human reviewer opens a thick rulebook, finds the *one* rule that applies to your
procedure, reads every condition, checks your medical chart against each, and
stamps APPROVE, DENY, or "PEND" (needs a human). It's slow, costly, and
inconsistent between reviewers.

**Technical statement.** *Prior Authorization (PA)* is the insurer's
pre-approval step. This system automates the hardest, most error-prone part of
it: **finding the exact coverage criteria that govern a request and grounding
them with citations**, so a decision can be made on real policy text rather than
a model's memory.

The three-way outcome drives the whole design:

| Outcome | Meaning |
|---------|---------|
| **APPROVE** | Every required criterion is satisfied by evidence |
| **DENY** | A required criterion is clearly unmet, or an exclusion is hit |
| **PEND** | Evidence is missing/indeterminate → a human must review |

> **Why three outcomes and not two?** Because "we don't have enough evidence" is
> *not* the same as "no." Conflating PEND into DENY would wrongly reject
> patients whose paperwork is merely incomplete. This distinction is the single
> most important domain insight in the project — expect a viva question on it.

## 1.2 Why RAG?

**Analogy.** An LLM alone is a brilliant doctor with amnesia about *your*
insurer's specific rulebook. Ask it "is this covered?" and it will confidently
invent a plausible-sounding rule (a *hallucination*). RAG hands the doctor the
actual page from the rulebook before asking.

**Technical reasons RAG is the right tool here:**

1. **Private, changing knowledge.** Coverage policies are the insurer's own
   documents and change often. Fine-tuning an LLM on them is expensive and
   stale the moment a policy updates. RAG just re-indexes.
2. **Grounding & citation.** A denied claim is a legal/financial event. You must
   cite *which criterion of which policy* drove it. RAG retrieves citable units;
   a bare LLM cannot prove its source.
3. **Hallucination control.** By constraining the model to retrieved text, you
   shrink the space in which it can invent rules.
4. **Cost.** Embedding + vector search is cheap and local; you only spend LLM
   tokens on the small, relevant slice of text.

> **Nuance you should say out loud in a viva:** *This phase implements only the
> Retrieval part of RAG.* The "Generation" (an LLM writing the decision) is a
> later agent. So strictly, this is a **retriever** that will feed a future
> generator. Saying this shows you understand RAG's two halves.

## 1.3 Business use case

- **Who uses it:** payer (insurance) utilization-management teams, or a
  clearinghouse processing PA requests on providers' behalf.
- **Value:** cut reviewer time per case, improve consistency, and produce an
  **audit trail** (every decision cites policy provisions) that satisfies
  regulators and appeals.
- **Constraint that shapes everything:** patient data is **PHI** under HIPAA, so
  all patient records here are **synthetic**. Policies (LCD/NCD) are public US
  government documents, so they *can* be real later — hence the "synthetic
  first, real CMS later" strategy.

## 1.4 High-level architecture

```mermaid
flowchart TB
    subgraph BUILD["BUILD TIME (run once) — scripts/build_index.py"]
        P[data/policies/*.txt] --> L[loaders.py<br/>SyntheticTxtLoader]
        L -->|RawPolicy| C[chunker.py<br/>Auto/Marker/Recursive]
        C -->|PolicyChunk list| E1[embedder.py<br/>all-MiniLM-L6-v2]
        E1 -->|384-dim vectors| VS[(ChromaDB<br/>data/chroma)]
    end

    subgraph QUERY["QUERY TIME — agents/policy_retrieval.py :: retrieve()"]
        F[data/fhir/CASE-*.json] --> RQ[request_from_case<br/>→ PARequest]
        RQ -->|clinical_text| E2[embedder.py<br/>embed_query]
        E2 -->|query vector| R[routing.py<br/>route]
        R -->|candidate policies| SB[Stage B: vector_store.query<br/>semantic top-k = GROUNDING]
        R -->|candidate policies| SA[Stage A: vector_store.get_chunks<br/>ALL provisions = COMPLETENESS]
        VS -.reads.-> SB
        VS -.reads.-> SA
        SB --> RES[RetrievalResult]
        SA --> RES
    end

    RES --> NEXT[["Future: Decision Agent<br/>APPROVE / DENY / PEND (LLM)"]]

    subgraph EVAL["EVALUATION — evaluation.py"]
        GT[retrieval_labels.json<br/>ground truth] --> M[evaluate<br/>routing / recall@k / MRR / completeness]
        RES -.scored by.-> M
    end
```

**Read the diagram as two journeys:** everything in BUILD happens once to create
the index; everything in QUERY happens per request and never writes to the
index. This separation is deliberate (see [design patterns](10-patterns-security-deploy.md)).

## 1.5 End-to-end workflow (words)

1. **Ingest** policies from `.txt` → `RawPolicy` objects (`loaders.py`).
2. **Chunk** each policy so *one criterion = one chunk* (`chunker.py`).
3. **Embed** each chunk to a 384-dim unit vector (`embedder.py`).
4. **Index** vectors + metadata into ChromaDB (`vector_store.py`).
   *(Steps 1–4 = build time, done by `build_index.py`.)*
5. **Build a request** from a FHIR patient case → `PARequest` with a
   deterministic `clinical_text` query (`request_from_case`).
6. **Embed the query** with the *same* model (critical invariant).
7. **Route** to the governing policy: CPT-exact → CPT-multi → semantic
   (`routing.py`).
8. **Stage B** — semantic top-k *within* the candidate policy = grounding.
9. **Stage A** — fetch *all* provisions of the candidate = completeness.
10. **Package** into a `RetrievalResult` with audit notes; **stop** (no
    decision).
11. **Evaluate** offline against `retrieval_labels.json` (`evaluation.py`).

## 1.6 Data flow of a single request (§15 preview)

```mermaid
sequenceDiagram
    participant U as Caller (script/test)
    participant A as policy_retrieval.retrieve
    participant EM as embedder
    participant RO as routing
    participant VS as vector_store (Chroma)

    U->>A: PARequest (case_id, cpts, clinical_text)
    A->>EM: embed_query(clinical_text)
    EM-->>A: query_vec (384 floats, unit length)
    A->>RO: route(request, collection, query_vec)
    RO->>RO: match CPT in policy_index.json
    alt exactly one CPT match
        RO-->>A: [cpt_exact candidate], "cpt_exact"
    else no CPT match
        RO->>VS: query(query_vec) to rank policies
        VS-->>RO: hits
        RO-->>A: [semantic candidates], "semantic_fallback"
    end
    A->>VS: query(query_vec, top_k, where=candidate)  %% Stage B
    VS-->>A: top_matches (RetrievedChunk[])
    A->>VS: get_chunks(pid, sections=...)             %% Stage A
    VS-->>A: all provisions (PolicyChunk[])
    A-->>U: RetrievalResult (candidates+top_matches+provisions+notes)
```

Full line-level trace of CASE-002 lives in [03-code-flow.md](03-code-flow.md#full-trace).

---

## Viva Summary

- The system solves **medical prior authorization** by **retrieving grounded,
  citable coverage criteria**; deciding is a *separate future agent*.
- **RAG** is used for private/changing knowledge, citation, hallucination
  control, and cost — but only the **retriever** half exists now.
- Architecture = **BUILD** (load→chunk→embed→index, once) + **QUERY**
  (embed→route→Stage B grounding + Stage A completeness) + **EVAL**.
- The **three-way outcome** and the **grounding-vs-completeness** split are the
  two ideas most likely to be tested.

## Likely Viva Questions

1. *Why RAG instead of fine-tuning?* → Private, frequently-changing policies;
   need citations; cheaper; re-index on change vs retrain.
2. *Is this a full RAG system?* → No — it's the retriever; generation (LLM
   decision) is a later agent. Honesty scores points.
3. *Why three outcomes?* → PEND (missing evidence) must not be collapsed into
   DENY (evidence contradicts).
4. *Why is patient data synthetic but policy data can be real?* → HIPAA protects
   PHI; LCD/NCD are public government documents.
5. *What are the two stages and why both?* → Stage B ranks relevance (grounding);
   Stage A guarantees no required provision is missed (completeness).
