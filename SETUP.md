# Environment setup

Do this once on your laptop. Designed for an 8GB machine. Total install footprint
is roughly 1.5–2 GB, almost all of it PyTorch, pulled in by
sentence-transformers.

For what the system *is*, see [README.md](README.md). This file covers only
getting it running, plus the cross-platform and dependency history worth keeping.

## Cross-platform: works on macOS, Windows, and Linux

The code is written to run identically on all three. Specifics:
- All file paths use Python's `pathlib` / `os.path.join`, so the correct
  separator (`/` on macOS/Linux, `\` on Windows) is chosen automatically — no
  path edits needed when you move between machines.
- All files are read and written as UTF-8 explicitly, so the special characters
  in the policy text don't break on Windows' default codepage.
- The doctor script (`check_env.py`) auto-enables terminal colors on modern
  Windows and falls back to plain text where colors aren't supported.

Where commands differ between operating systems, both are shown below.

## Step 1 — Get the code onto your machine

Clone or unzip the project. You should see:

```
prior-authorization/
├── requirements.txt      # runtime deps; the dev/ui extras live in pyproject.toml
├── pyproject.toml        # packaging, pytest, ruff, and the pinned extras
├── .env.example          # copy to .env — every variable maps to core/config.py
├── README.md             # architecture, results, and the command for each number
├── data/                 # synthetic + authentic-CMS policies, FHIR cases, results
├── docs/graph.mmd        # the compiled graph, exported from the live graph object
├── scripts/              # generators, index build, eval runners, demo, check_env
├── src/pa_system/        # the package (agents, graph, rag, fhir, core, eval, api)
├── tests/                # 22 modules, 361 tests
└── ui/app.py             # Streamlit decision explorer (optional extra)
```

## Step 2 — Create a virtual environment

A venv keeps this project's packages separate from your system Python. On 8GB
this also makes it easy to delete and rebuild if anything breaks.

> **Python 3.12 or 3.13.** `pyproject.toml` sets `requires-python = ">=3.12"`.
>
> A note on why the version is called out at all: the project's original `.venv`
> broke when Homebrew moved its default `python3` from 3.12 to 3.13, leaving
> `.venv/bin/python3.12` pointing at a path that no longer existed and nothing in
> the project runnable. The fix was **not** to pin the interpreter backwards. Of
> the pinned dependencies, only `chromadb==0.5.3` actually blocked 3.13 — its
> `chroma-hnswlib==0.7.3` dependency has no cp313 wheel — so `requirements.txt`
> now pins `chromadb==0.5.23`, the last release on the same minor line, whose API
> surface is identical for the calls in `rag/vector_store.py`.
>
> Lesson worth recording in the write-up: a dead venv looked like a "Python
> version problem" but was really a single transitive C-extension pin. Diagnose
> before you downgrade.

**Windows (PowerShell):**
```powershell
cd pa_system
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
cd pa_system
python3 -m venv .venv
source .venv/bin/activate
python -V                          # 3.12.x or 3.13.x
```

You'll know it worked when your prompt shows `(.venv)`.

## Step 3 — Install PyTorch CPU-only FIRST (important on 8GB)

sentence-transformers depends on PyTorch. By default pip may try to download a
multi-GB GPU build you don't need. Install the smaller CPU build first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Step 4 — Install the rest

```bash
pip install -r requirements.txt
pip install -e ".[dev]"     # the package (editable) + pytest, ruff, coverage, scikit-learn
```

scikit-learn is in the dev extra and is **test-only, never a runtime dependency**.
`eval/metrics.py` computes precision, recall, F1, macro averages and Cohen's kappa
by hand, because those formulas belong in the write-up and a metrics module you
cannot audit is worse than no metrics module. scikit-learn exists here purely so
the tests can assert the hand-rolled versions agree with a trusted implementation.

The second line matters. It installs `pa_system` from `src/` in editable mode, so
`import pa_system` resolves everywhere — scripts, tests, notebooks — without any
path juggling. (Scripts also carry a `_bootstrap` fallback so they still run in a
clone where you skipped this step, but the editable install is the intended path.)

The first run that touches retrieval also downloads the embedding model
(all-MiniLM-L6-v2, ~80MB). That is normal, happens once, and is cached afterwards.

## Step 4b — Confirm the suite runs

```bash
pytest -q                                   # 361 pass, ~10s, no network, no API key
pytest --cov --cov-report=term-missing      # with coverage
ruff check .                                # lint — blocking in CI, not advisory
```

`pytest` needs no flags and no `PYTHONPATH`: `pyproject.toml` sets
`pythonpath = ["src"]`, so a local run and the CI run in
`.github/workflows/tests.yml` execute identically. Tests that need the embedding
model **skip** rather than fail when it is unavailable — watch the `-ra` summary
so you notice when the pipeline tests are silently not running.

## Step 4c — The three ways to run the pipeline

The project exposes the same five agents three ways, for three different
audiences. They are independent: none of them needs any other running, and all
three return the same `AuthorizationResult` the evaluation harness scores — so
nothing is shown anywhere that the measurement did not see.

| | file | audience | run with |
|---|---|---|---|
| **HTTP API** | `src/pa_system/api/main.py` | machines / integration | `uvicorn pa_system.api.main:app --reload` |
| **Demo UI** | `ui/app.py` | humans / viva demo | `streamlit run ui/app.py` |
| **Narrated walkthrough** | `scripts/demo.py` | the viva itself | `python scripts/demo.py` |

**The API** returns JSON and exists to show the system is deployable: an EHR or
payer platform can `POST /authorize` a FHIR bundle and receive a structured
`AuthorizationResult`. Interactive docs are generated from the same contracts the
agents produce, at <http://127.0.0.1:8000/docs>.

```
GET  /health          liveness + active LLM provider
GET  /cases           the case catalogue
GET  /cases/{id}      full AuthorizationResult for one synthetic case
POST /authorize       same, for a case_id or a raw FHIR bundle
```

**The demo UI** renders that same result for a person — outcome card, criterion
table with MET / NOT MET / INDETERMINATE badges, the policy provision and the exact
FHIR value behind each verdict, citations, and the information request on a PEND.
It runs the pipeline in-process, so it works whether or not the API is up.

```bash
pip install -e ".[ui]"      # streamlit is an OPTIONAL extra, not a core dependency
streamlit run ui/app.py
```

**The narrated walkthrough** is the one to run in front of an examiner: four acts
and fifteen beats, with section banners and Enter-to-advance pauses. Acts I–III
show *what the system does* on a spotlight case and then across all seven demo
cases; Act IV shows *whether it works* — the 255-case corpus, the authentic-CMS
arm, the retrieval ablation, the calibration result, and the three-way baseline
comparison. Both halves are needed: the first alone is an architecture tour, the
second alone is a table of numbers nobody in the room can interpret.

```bash
python scripts/demo.py                  # presenter mode, paused (~15 min)
python scripts/demo.py --no-pause       # straight through, for rehearsal or CI
python scripts/demo.py --case CASE-002  # spotlight a different case
python scripts/demo.py --no-act4        # Acts I–III only, for a short slot
```

It runs rules-only whatever `.env` holds, so it is deterministic and free and
needs no key. The one exception is stated on screen as it happens: the baseline
table in the last beat is *read* from `data/baselines_all3.json` rather than
recomputed, because producing it cost 108 live API calls. That file records the
model and the provider, so the figure stays attributable.

> **Do not raise the streamlit pin without checking.** `pyproject.toml` pins
> `streamlit>=1.38,<1.51`. Streamlit ≥ ~1.51 replaced tornado with `starlette` and
> requires a version FastAPI 0.111.1 forbids (`<0.38`). Installing streamlit 1.60
> silently upgraded starlette and broke the API — `tests/test_api.py` stopped
> importing entirely, with nothing in this repository having changed.
> `tests/test_dependency_compat.py` now fails loudly if that recurs. If you need a
> newer streamlit, bump fastapi too and re-run `pytest tests/test_api.py`.

## Step 5 — The API key is optional

```bash
cp .env.example .env          # Windows: copy .env.example .env
```

**You do not need a key.** Every script is rules-only by default: deterministic,
free, offline. That is not a degraded fallback — it is the configuration every
number in the README and the report was produced with, and it is what makes those
numbers reproducible on a machine that has never seen an API key.

A key is only worth setting if you want to demonstrate the two agents that can
use a model — Clinical Validation, where a deterministic rule has explicitly
deferred a free-text judgement, and Explanation, which may only rephrase. Open
`.env` and paste a free Gemini key from <https://aistudio.google.com>. The file is
gitignored, so the key stays private.

Then opt in **per run**, rather than by editing configuration and forgetting to
change it back:

```bash
python scripts/run_eval.py                     # provider=none (the default)
python scripts/run_eval.py --llm gemini
python scripts/demo.py --llm openai --model llama-3.3-70b-versatile
python scripts/check_env.py --models           # what YOUR key can actually serve
```

`--llm` is applied before `--model`, so `--model` lands on the newly selected
provider. Both flags are defined once in `scripts/_llm.py` and registered by every
script that could use a model; each script echoes the resolved provider *and*
model in its header, so a screenshot always records what actually answered.

`openai` is not OpenAI-specific — point `OPENAI_BASE_URL` at Groq, OpenRouter,
Together or a local vLLM server and the same adapter works. The baseline study
used Groq because the Gemini free tier's 20 requests/day cannot complete a
510-call comparison.

`.env` also carries four optional per-agent overrides, blank meaning *inherit*.
Leave them blank unless you have a reason; the comments in `.env.example` explain
what they do and why an explicitly-passed provider beats them outright. That
precedence is what keeps `pytest` and every `--llm none` run genuinely offline no
matter what your `.env` says.

> **Use `--models`, don't guess.** Model availability is key-specific: a model can
> sit in a published catalogue and still 404 with "no longer available to new
> users". That is exactly how the original `gemini-2.5-flash` pin failed — the
> provider reported itself healthy and returned nothing on every call.

## Step 6 — Regenerate the data and the indexes (if needed)

The data ships with the repo, but everything below is reproducible from scratch.
Case generation uses no random number generator, so re-running produces
byte-identical output.

```bash
# synthetic corpus: policies, demo cases, and the vector index
python scripts/generate_policies.py
python scripts/generate_fhir.py
python scripts/build_index.py

# the 255-case evaluation corpus
python scripts/generate_eval_cases.py

# authentic-CMS corpus, in its own collection so the two indexes never mix
python scripts/ingest_real_policies.py --write
python scripts/build_index.py --policies data/policies_real \
                              --collection cms_policies_real
python scripts/generate_eval_cases.py --real          # the 98-case real arm
```

`--policies` and `--collection` are registered by every script that reads the
corpus (`build_index.py`, `run_eval.py`, `run_retrieval.py`, `run_calibration.py`),
defined once in `scripts/_corpus.py`.

## Step 7 — Run the doctor

```bash
python scripts/check_env.py
```

You want all green PASS. **WARNs are fine and expected** — a missing API key is a
WARN, not a FAIL, because rules-only is a complete configuration rather than a
broken one. Only FAIL blocks you, and the message says what to fix.

Expected healthy output:
```
  [PASS] Python version — 3.1x.x
  [PASS] synthetic policies — 3 found
  [PASS] synthetic FHIR cases — 7 found
  [PASS] config loads — provider=gemini
  [WARN] Gemini API key — not set          <- fine: every script defaults to none
  [PASS] package: sentence-transformers ...
  ...
  Ready to build.
```

`provider=` echoes whatever `LLM_PROVIDER` your `.env` holds. It reports the
*configured* provider, not the one a given run will use — scripts default to
`none` regardless, and only `--llm` changes that.

## Troubleshooting

- **`pydantic_settings` not found** → `pip install -r requirements.txt` didn't
  finish; re-run it inside the activated venv.
- **torch download huge / slow** → make sure you ran Step 3 (CPU index URL)
  before Step 4.
- **`check_env.py` can't import pa_system** → run it from the project root
  (`pa_system/`), not from inside `scripts/`.
- **Out of memory during install** → close other apps; the heavy step is torch.
- **Tests pass in CI but fail on your machine** → suspect `.env`. Settings not
  passed explicitly to a `Settings(...)` constructor are still read from it, so a
  configured machine exercises a path CI never sees. That has bitten this project
  once already; `tests/test_llm_config.py` records the case.

Once the doctor is green, start with `python scripts/demo.py` for the narrated
tour, then [README.md](README.md) for the architecture and the command behind
every reported number.
