# 12 — Viva & Interview Question Bank (§17, §18)

← [11 Scenarios](11-scenarios-optimization.md) | Next → [13-revision-and-cheatsheet.md](13-revision-and-cheatsheet.md)

> 200+ Q&A with ideal answers, grouped: **A. Beginner (50) · B. Intermediate (50)
> · C. Advanced (50) · D. Project-specific (50+).** Answer in your own words; the
> ideal answers are the "must-hit" points.

---
## A. BEGINNER (1–50)

1. **What is RAG?** Retrieval-Augmented Generation: retrieve relevant documents,
   then let an LLM answer using them — grounding the output in real data.
2. **Which half of RAG does this project implement?** The **retrieval** half; the
   LLM generation is a future agent.
3. **What is prior authorization?** An insurer's pre-approval that a procedure
   meets coverage rules before it's paid.
4. **What are the three outcomes?** APPROVE, DENY, PEND (needs human review).
5. **What is an embedding?** A fixed-length numeric vector representing a text's
   meaning.
6. **How many dimensions here?** 384 (`all-MiniLM-L6-v2`).
7. **What is a vector database?** A store optimized for nearest-neighbour search
   over embeddings; here ChromaDB.
8. **What is cosine similarity?** Cosine of the angle between two vectors; [−1,1];
   higher = more similar.
9. **Why normalize embeddings?** So cosine = dot product and it pairs with Chroma's
   cosine space.
10. **What is chunking?** Splitting documents into small retrievable units.
11. **The project's chunking rule?** One coverage criterion per chunk.
12. **What is FHIR?** The standard JSON format for clinical data (Bundle → entries
    → resources).
13. **What is an ICD-10 code?** A diagnosis code (e.g. M43.16).
14. **What is a CPT code?** A procedure code (e.g. 22612).
15. **What is LCD/NCD?** Local/National Coverage Determination — CMS policy docs.
16. **What is `settings`?** The single shared config object from `config.py`.
17. **Where do secrets live?** In `.env` (gitignored), read by pydantic-settings.
18. **What model embeds text?** `all-MiniLM-L6-v2` via sentence-transformers.
19. **Why local embeddings?** Free, offline, private (no PHI egress), 8GB-friendly.
20. **What does `build_index.py` do?** LOAD→CHUNK→EMBED→INDEX (run once).
21. **What does `retrieve()` return?** A `RetrievalResult` (candidates, top-k,
    provisions, notes). No decision.
22. **Does the agent decide APPROVE/DENY?** No — deliberately out of scope.
23. **What is `top_k`?** Number of semantic results returned (4).
24. **What is a Pydantic model?** A typed, validated data class.
25. **Why Pydantic over dict?** Runtime validation + clear schema + serialization.
26. **What is `PolicyChunk`?** One retrievable rule + metadata (section, number,
    provenance).
27. **What is `PARequest`?** The input: case id, CPTs, service, clinical_text.
28. **What is `clinical_text`?** The query string that gets embedded.
29. **How is `clinical_text` built?** Deterministically from FHIR: service +
    diagnoses. No LLM.
30. **What is routing?** Choosing which policy governs a request.
31. **First routing tier?** CPT-exact (one policy matches the CPT → score 1.0).
32. **What if no CPT matches?** Semantic fallback (rank policies by similarity).
33. **What is Stage B?** Semantic top-k = grounding.
34. **What is Stage A?** All provisions of the candidate = completeness.
35. **Why two stages?** Ranking (relevance) + guarantee (nothing missed).
36. **What is provenance?** Recorded origin of a chunk (policy, section, file).
37. **Why provenance?** Citations / explainability / audit.
38. **What is `chunk_id()`?** A stable unique key for the vector store.
39. **What is `embedding_text()`?** Chunk text prefixed with policy id/title/label
    before embedding.
40. **Why prefix it?** Disambiguation + better recall + self-describing vectors.
41. **What runs the tests?** pytest.
42. **Why do retrieval tests skip sometimes?** If the model/Chroma can't load
    offline — environment, not code, failure.
43. **What is `check_env.py`?** A doctor printing PASS/WARN/FAIL for setup.
44. **Where is the index stored?** `data/chroma/` (persisted).
45. **Is patient data real?** No — synthetic (HIPAA).
46. **Can policy data be real later?** Yes — LCD/NCD are public gov docs.
47. **What single file changes to load real CMS docs?** `loaders.py`.
48. **What are the synthetic policies about?** Spinal fusion, lumbar MRI, CGM.
49. **How many cases?** 7 (3 APPROVE, 2 DENY, 2 PEND).
50. **What is the difference between DENY and PEND?** DENY = evidence contradicts a
    rule; PEND = evidence is missing/unclear.

---
## B. INTERMEDIATE (51–100)

51. **Why hybrid over pure-semantic routing?** CPT is exact, explainable, and
    empirically higher recall; semantic is the fallback.
52. **How does the ablation prove CPT routing's value?** Running `mode="semantic"`
    drops recall vs `hybrid`.
53. **Why cosine not Euclidean in Chroma?** Normalized vectors → compare direction
    (meaning); L2 over-weights magnitude.
54. **How is distance converted to score?** `score = 1 − distance` (cosine).
55. **Why `default_factory=list` not `[]`?** Avoid the shared-mutable-default bug.
56. **How is the embedding model cached?** `@lru_cache(maxsize=1)` on `get_model`.
57. **Why import sentence-transformers inside the function?** So importing the
    module doesn't load PyTorch (fast tests).
58. **What is the key RAG invariant?** Query and documents embedded with the same
    model + normalization.
59. **Why must Chroma metadata be scalars?** It can't store lists/None → comma-join
    + `-1`/`""` sentinels.
60. **How does Stage A filter sections?** `where={"$and":[policy_id,{"section":{"$in":...}}]}`.
61. **Why is Stage A not a vector search?** Completeness must be exhaustive and
    deterministic.
62. **What are TOP vs SUB markers?** TOP starts a new chunk; SUB attaches to the
    current one (keeps a criterion whole).
63. **What does `_is_heading` detect?** Known titles or short >80%-uppercase lines.
64. **How does the prose fallback work?** Extract sentences with modal cues
    ("must", "shall") ≥40 chars.
65. **What flags conditional logic?** `CONDITIONAL_CUE_RE` (if/unless/and-or) →
    `has_conditional_logic`.
66. **What does the agent do with that flag?** Adds an audit note; does not resolve
    it (Phase-3 job).
67. **What is `max_criteria_inline`?** Threshold (12) above which a policy is
    flagged oversize.
68. **Why flag oversize policies?** Avoid dumping huge criteria lists downstream;
    signal hierarchical/HITL handling.
69. **What does `reset_collection` guarantee?** Idempotent rebuild — no stale
    duplicates.
70. **Why is the query embedded only once in `retrieve`?** Reused by routing
    (semantic) and Stage B — efficiency + consistency.
71. **How does semantic routing rank policies?** By each policy's **best** chunk
    score.
72. **Why best score, not average?** One strong criterion is the governing signal;
    averaging dilutes it.
73. **What does `governing_policy_id` guard against?** `IndexError` on empty
    candidates.
74. **What metrics does `evaluate` compute?** routing_accuracy, recall@k, MRR,
    completeness_cover.
75. **What is MRR?** Mean of 1/rank of the deciding provision; rewards ranking it
    high.
76. **Why can recall<100% but completeness=100%?** Top-k may rank the wrong
    criterion first, but Stage A pulls all provisions.
77. **Why keep the labels file separate?** So a real-CMS test set drops in with the
    same schema, unchanged code.
78. **What is the "cleanliness contract"?** The loader must output clean UTF-8
    (no HTML/PDF artifacts) so the chunker works.
79. **Why are HTML/PDF loaders stubs?** Documented extension points; not built to
    keep Phase 2 lean.
80. **What Python feature does `flush()` use?** `nonlocal` to mutate enclosing
    locals.
81. **Why `re.compile` at module level?** Compile once, reuse across policies.
82. **What do lookbehind/lookahead do in the sentence splitter?** Zero-width
    assertions so `.`/capital boundaries split without being consumed.
83. **How are scripts made importable?** `sys.path.insert(0, ROOT/"src")` (src
    layout).
84. **Why a fixed `TODAY` in the FHIR generator?** Reproducible relative dates.
85. **What does `check_env` return on failure?** Exit code 1 (CI gate).
86. **What are the WARN vs FAIL semantics?** WARN = later-phase need; FAIL = blocks
    now.
87. **Why disable Chroma telemetry?** Privacy + clean console.
88. **What's the difference between `applicable_criteria` and
    `applicable_provisions`?** Criteria only vs criteria + exclusions +
    documentation.
89. **Why include exclusions/documentation?** Exclusions = DENY triggers; docs =
    PEND levers.
90. **What is the seam pattern here?** `loaders.py` — the single swap point for
    real data.
91. **Which patterns are in the chunker?** Strategy + Factory + Template.
92. **What is `get_strategy`?** A factory mapping a name string → strategy object.
93. **Why is `settings` effectively a Singleton?** Module-level instance + Python's
    import cache.
94. **What could make `chunk_id` unstable across runs?** `hash()` randomization;
    fix with hashlib.
95. **Why does that not bite here?** `reset_collection` rebuilds all ids in one
    process each time.
96. **What is the `where` optimization in Stage B for one candidate?**
    `{policy_id: value}` instead of `$in` — simpler/faster.
97. **How would you add a score threshold?** Filter Stage-B hits below a cosine
    cutoff before returning.
98. **Where would re-ranking sit?** After Stage B, a cross-encoder re-scores top-k.
99. **What limits chunk size?** MiniLM's 256-token window (truncation beyond it).
100. **Why 384-dim over 768-dim?** Speed/memory on 8GB; sufficient for short policy
     text.

---
## C. ADVANCED (101–150)

101. **Design a re-ranking stage — inputs/outputs?** Input: query + Stage-B top-k;
     a cross-encoder scores (query, chunk) pairs jointly; output: reordered top-k;
     cost: N extra transformer passes → cap N small.
102. **How would you support multi-CPT requests that map to several policies?**
     Already handled: `cpt_multi` returns all; Stage A/B loop over each candidate.
103. **How to make retrieval incremental (no full rebuild)?** Stable hashlib ids +
     `collection.upsert`; re-embed only changed policies.
104. **How to evaluate on real CMS docs without code change?** Provide a new
     `retrieval_labels.json` + policies; the harness reads paths from config.
105. **Where's the biggest hallucination risk when the LLM is added?** The LLM
     inventing criteria not in context → constrain to retrieved text + schema-
     validated output + citations.
106. **How to guarantee every criterion is considered by the decision agent?**
     Feed `applicable_provisions` (Stage A completeness), not just top-k.
107. **What breaks if you embed query and chunks with different models?** Different
     geometry → similarity meaningless → garbage retrieval.
108. **Why not fine-tune an LLM on the policies?** Cost, staleness on policy change,
     no citations, hallucination risk; RAG re-indexes instead.
109. **How would you handle a 60-criterion policy?** `max_criteria_inline` flags it;
     do hierarchical retrieval (retrieve sections, then criteria) / HITL.
110. **How to defend against prompt injection from patient notes?** Treat patient
     free-text as untrusted; fence/escape it; never let it override system role;
     validate output schema.
111. **Cosine vs dot vs Euclidean — when each?** Cosine/dot for normalized semantic
     vectors (identical here); Euclidean when magnitude is meaningful (not here).
112. **How does HNSW trade accuracy for speed?** Approximate graph traversal; recall
     tunable via `ef`/`M` params; ~O(log N) vs brute O(N).
113. **What consistency issue could arise with concurrent index writes?** Chroma
     single-writer; concurrent `add`/`reset` can corrupt — serialize builds.
114. **How to make `evaluate` scale to thousands of cases?** Batch-embed queries;
     parallelize per-case with a process pool; cache embeddings.
115. **Why is `completeness_cover` expected ≈100%?** Stage A returns all provisions,
     so the deciding one is always present (assuming correct routing).
116. **When would completeness drop below 100%?** If routing picks the wrong policy
     → the deciding provision isn't fetched.
117. **How to raise recall@k on thin queries?** Enrich `clinical_text` with
     procedure/observation summaries; add re-ranking.
118. **What's the risk of enriching the query with an LLM summary?** Introduces LLM
     cost + a hallucination surface *before* retrieval; keep it factual/extractive.
119. **How to A/B test chunking strategies?** Flip `chunk_strategy`, rebuild, run
     `evaluate` for each; compare metrics — the config makes this a one-line change.
120. **What is the vector store's schema-scalar limitation's downside?** Lossy
     lists (comma-join) require careful split-back; a richer store (Qdrant) allows
     native arrays.
121. **How to add caching for repeated queries?** LRU on `embed_query(text)`; keyed
     by the exact string.
122. **Async design for the future API?** LLM/HTTP calls `async`; CPU work
     (embed/Chroma) in a threadpool; backpressure via a queue.
123. **How to keep decisions auditable end-to-end?** Persist the `RetrievalResult`
     (candidates, provisions, scores) + the LLM prompt/response + citations per
     case.
124. **What determinism guarantees does retrieval have?** CPT routing + Stage A are
     deterministic; Stage B ranking is deterministic given a fixed model + index.
125. **Where is non-determinism possible?** `hash()`-based ids across processes;
     HNSW approximate ties; float ordering — all benign here.
126. **How would you shard by policy domain?** Separate collections per specialty;
     route to a collection first, then search — cuts search space.
127. **How to handle policy versioning?** Store `effective_date`/`version` in
     metadata; filter to the version in force at the request date.
128. **What's the failure mode if `hnsw:space` is omitted?** Defaults to L2 → wrong
     ranking for normalized vectors → subtly worse retrieval.
129. **Why return `(candidates, method)` from `route`?** The method string is an
     audit/metric signal (which tier fired).
130. **How to unit-test retrieval without a network?** Skip on model-load failure
     (as done) or mock the embedder to return fixed vectors.
131. **How to make the embedder swappable?** Put it behind an interface like the
     loader; inject via config — currently a thin module, easily abstracted.
132. **What's the cost model once Gemini is added?** Tokens = retrieved provisions +
     evidence + output; `max_criteria_inline` bounds context; Flash keeps $/call low.
133. **How to bound LLM context for oversize policies?** Hierarchical retrieval +
     summarize sections; never dump all criteria.
134. **Why keep `RawPolicy` separate from `PolicyChunk`?** Loader output vs
     retrievable unit — different lifecycles; the seam depends on `RawPolicy` only.
135. **What's the risk of `% 100000` in `chunk_id`?** Birthday-paradox collisions at
     ~scale of thousands of same-numbered chunks; hashlib + longer suffix removes it.
136. **How to detect index/model drift in prod?** Store the model name + dimension
     in collection metadata; refuse to query if they mismatch.
137. **What's the correct outcome when routing finds nothing?** PEND (unknown
     governing policy) — never a silent DENY.
138. **How would you add explanations now (pre-LLM)?** Template-fill citations from
     `applicable_provisions` + scores — deterministic, no LLM.
139. **Why is `evaluation` importing the agent a layering smell?** Eval depends on
     the agent (acceptable — it's a test/analysis layer above the agent).
140. **How to parallelize build-time embedding?** sentence-transformers batches
     internally; increase batch size / use GPU for large corpora.
141. **What if two policies share a CPT?** `cpt_multi` — both become candidates;
     Stage A/B run for each; the decision agent reconciles.
142. **How to guard against embedding truncation silently hurting recall?** Assert
     chunk token length < model max at build; warn/split if exceeded.
143. **Why is the two-stage design more robust than top-k alone?** Top-k can miss a
     required criterion; Stage A's exhaustive fetch backstops it.
144. **How to migrate to Qdrant with minimal change?** Reimplement `vector_store`'s
     ~6 functions behind the same signatures — the facade/repository pays off.
145. **What telemetry would you add in prod?** Per-request latency, routing tier
     distribution, recall on a labelled slice, PEND rate, LLM token spend.
146. **How to prevent PHI leakage to the LLM provider?** Use a HIPAA-eligible/on-prem
     model, or redact identifiers, and sign a BAA.
147. **Why is deterministic query construction a feature, not a limitation?**
     Reproducibility + auditability + free; the LLM-summary option remains open.
148. **What's the retrieval failure a clean synthetic corpus hides?** Messy
     real-CMS structure — mitigated by the marker/recursive strategies + the messy
     test.
149. **How would caching invalidate on policy update?** Re-run build (new ids for
     changed text); bust any query cache keyed by corpus version.
150. **What single metric best captures this phase's goal?** `completeness_cover`
     (did we surface the deciding provision at all) — the guarantee the phase sells.

---
## D. PROJECT-SPECIFIC (151–205)

151. **Walk me through CASE-002 end to end.** See [03 trace](03-code-flow.md#full-trace):
     CPT 22612 → cpt_exact LCD-PA-001 → Stage B top-4 → Stage A all provisions →
     future agent sees Criterion 2 (≥6mo) vs 2mo evidence → DENY.
152. **Why do CASE-002 and CASE-003 retrieve identically?** Same service +
     diagnosis → same query → same routing/retrieval; only the *evidence* differs.
153. **What proves "retrieval ≠ deciding"?** That identical retrieval yields DENY
     (002, contradicting evidence) vs PEND (003, missing evidence).
154. **Which case exercises an exclusion?** CASE-005 (acute <4wk MRI) →
     `determining_section = "exclusion"`.
155. **Which case is a red-flag APPROVE?** CASE-004 (radiculopathy + motor
     weakness) satisfies MRI Criterion 1 directly.
156. **How many chunks does LCD-PA-001 produce?** 6 (4 criteria + exclusion +
     documentation).
157. **What CPTs map to LCD-PA-001?** 22612, 22630, 22633.
158. **Why does the CGM policy (NCD-PA-003) start with NCD?** National vs Local
     determination; the loader infers `policy_type` from the prefix.
159. **What's CASE-007's determining criterion?** Criterion 3 (glucose-testing
     frequency) — undocumented → PEND.
160. **Where is ground truth for the *decision*?** `cases_index.json`
     `expected_outcome`. For *retrieval*: `retrieval_labels.json`.
161. **Why two ground-truth files?** Decision correctness vs retrieval correctness
     are different questions.
162. **What does `demo.py beat_real_cms` demonstrate?** The chunker survives messy
     real-CMS structure (numbered/lettered/bullets/"unless").
163. **What does `run_retrieval.py` default to?** Both modes + per-case detail
     (the ablation).
164. **Which config flips the ablation?** `retrieval_mode` (hybrid vs semantic).
165. **What is the `MESSY_POLICY` constant for?** A realistic messy snippet to
     prove chunker robustness in the demo/tests.
166. **What does the messy-CMS test assert?** 3 numbered criteria (not 1 blob/not
     exploded), criterion 1 keeps sub-items, criterion 2 flagged conditional,
     exclusion captured.
167. **How is `policy_type` decided?** `"NCD" if id.startswith("NCD") else "LCD"`.
168. **What happens if you run a script from `scripts/`?** `sys.path` bootstrap
     targets the wrong root → possible `ModuleNotFoundError`; run from project root.
169. **What's the first command a new user runs?** `check_env.py`.
170. **Why is `data/chroma` gitignored?** Large regenerable binaries; rebuildable.
171. **What is `SYNTHETIC_CAVEAT`?** A string flagging that synthetic results are
     likely optimistic — baked into `evaluate` output.
172. **What does `applicable_provisions` add over `applicable_criteria`?**
     Exclusions + documentation.
173. **Why is there no `main()` at package level?** Multiple entry scripts; the
     library exposes functions, not a single CLI.
174. **What object couples routing and retrieval?** The single `query_vec` embedded
     once and passed to both.
175. **How does `evaluation` obtain results?** Calls `request_from_case` +
     `retrieve` per label.
176. **Which files read `policy_index.json`?** `loaders.py` and `routing.py`.
177. **Which file writes `data/chroma`?** `vector_store.add_chunks` (via
     `build_index`).
178. **What's the `notes` field for?** Human-readable audit flags (oversize /
     conditional).
179. **What would you change first to use real CMS HTML?** Implement
     `HtmlPolicyLoader.load()` to meet the cleanliness contract; re-run build.
180. **Why is chunk boundary quality emphasized over search?** A split criterion
     can never be retrieved cleanly — boundaries dominate accuracy.
181. **Which parameter interacts with the model's token window?**
     `chunk_max_chars` (recursive) — keep chunks under 256 tokens.
182. **What's the effect of `marker_style="section"`?** Marks exclusion/doc chunks
     produced from a whole section (audit trail).
183. **How does the demo disable colors when piped?** `sys.stdout.isatty()` check
     in `_enable()`.
184. **Why print criterion counts in `build_index`?** Quick eyeball that chunking
     worked per policy.
185. **What's the risk if `covered_icd10` were used for routing?** Diagnoses are
     shared across policies → ambiguous; CPT (procedure) is the precise key.
186. **Why is the requested service first in `clinical_text`?** It's the strongest
     routing/grounding signal.
187. **What does `_semantic_candidates(limit=3)` return at most?** Top 3 policies by
     best chunk score.
188. **Why `top_k=max(limit*3, settings.top_k)` in semantic routing?** Pull enough
     hits to represent several policies before ranking them.
189. **What's the `-2.0` initial in `best.get(pid, -2.0)`?** A floor below the −1
     cosine minimum so the first real score always wins.
190. **How are chunks ordered in `get_chunks`?** By `(criterion_no or 999, section)`
     → numbered criteria first.
191. **What does `count()` guard in `run_retrieval`?** Empty index → tells you to
     build first.
192. **Which agent number is this?** Agent 1 of 5 (Policy Retrieval).
193. **What are agents 2–5 (planned)?** Clinical validation, decision, explanation,
     orchestration/API.
194. **Where does the LLM first appear?** The decision agent (future), reasoning
     over retrieved criteria.
195. **Why synthetic-first then real-CMS?** Isolate variables on clean data, then
     validate generalization — a methodological choice.
196. **What's the dissertation honesty point?** Synthetic metrics are optimistic;
     the harness is built to score real data unchanged.
197. **What does `has_conditional_logic` on CASE data imply downstream?** Flat
     criterion evaluation may be insufficient; decision agent must parse "if/unless".
198. **Why is `evaluate` re-running `retrieve` acceptable here?** Only 7 cases;
     correctness over micro-optimization at this stage.
199. **What's the one-line pitch?** "A retriever for prior-auth that surfaces
     grounded, cited coverage criteria with a completeness guarantee, fully local."
200. **If asked to extend to generation tomorrow, what do you touch?** Add a
     decision agent that consumes `applicable_provisions` + evidence, prompts an
     LLM at temperature 0, and validates APPROVE/DENY/PEND against a schema — no
     change to the retriever.
201. **What's the weakest part of the current system?** Thin diagnosis-only queries
     hurting recall@k; fix via richer queries + re-ranking.
202. **What's the strongest guarantee?** Completeness — every provision of the
     governing policy is surfaced.
203. **How do you know routing is correct for a case?** `routing_method` +
     candidate id vs the label's `policy_id`.
204. **What's the role of `source_file`?** Provenance for citation/audit back to
     the exact document.
205. **Why is this architecture "swap real data = re-index, not rewrite"?** Only the
     loader touches formats; everything downstream consumes `RawPolicy`.

---
## Viva Summary
- Rehearse the **CASE-002 trace**, the **DENY-vs-PEND** distinction, **hybrid
  routing**, **two-stage retrieval**, **cosine-on-normalized-vectors**, and the
  **absent-LLM-params** answers. Those five carry ~80% of the viva.

## Likely Viva Questions
- Any of the above — but if time-boxed, master #50, #51, #75/76, #151–153, #205.
