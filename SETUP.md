# Phase 0 — Environment Setup

Do this once on your laptop before building any agents. Designed for an 8GB
machine. Total install footprint is roughly 1.5–2 GB (mostly PyTorch, pulled in
by sentence-transformers).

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

Unzip the project. You should see:

```
pa_system/
├── requirements.txt
├── .env.example
├── .gitignore
├── config/
├── data/            # policies + fhir (already generated in Phase 1)
├── scripts/         # generators + check_env.py
├── src/pa_system/   # the package (config, agents, core)
└── tests/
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
pip install -e ".[dev]"     # the package itself (editable) + pytest/ruff/coverage
```

The second line matters. It installs `pa_system` from `src/` in editable mode, so
`import pa_system` resolves everywhere — scripts, tests, notebooks — without any
path juggling. (Scripts also carry a `_bootstrap` fallback so they still run in a
clone where you skipped this step, but the editable install is the intended path.)

First run will also download the embedding model (~80MB) the first time you use
it in Phase 2 — that's normal and cached afterwards.

## Step 4b — Confirm the suite runs

```bash
pytest -q                                   # all tests
pytest --cov --cov-report=term-missing      # with coverage
ruff check .                                # lint
```

`pytest` needs no flags and no `PYTHONPATH`: `pyproject.toml` sets
`pythonpath = ["src"]`, so a local run and the CI run in
`.github/workflows/tests.yml` execute identically. Tests that need the embedding
model **skip** rather than fail when it is unavailable — watch the `-ra` summary
so you notice when the pipeline tests are silently not running.

## Step 4c — The two web surfaces

The project exposes the same pipeline two ways, for two different audiences. They
are independent: neither needs the other running.

| | file | audience | run with |
|---|---|---|---|
| **HTTP API** | `src/pa_system/api/main.py` | machines / integration | `uvicorn pa_system.api.main:app --reload` |
| **Demo UI** | `ui/app.py` | humans / viva demo | `streamlit run ui/app.py` |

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

> **Do not raise the streamlit pin without checking.** `pyproject.toml` pins
> `streamlit>=1.38,<1.51`. Streamlit ≥ ~1.51 replaced tornado with `starlette` and
> requires a version FastAPI 0.111.1 forbids (`<0.38`). Installing streamlit 1.60
> silently upgraded starlette and broke the API — `tests/test_api.py` stopped
> importing entirely, with nothing in this repository having changed.
> `tests/test_dependency_compat.py` now fails loudly if that recurs. If you need a
> newer streamlit, bump fastapi too and re-run `pytest tests/test_api.py`.

## Step 5 — Set up your API key

```bash
cp .env.example .env          # Windows: copy .env.example .env
```

Open `.env` and paste your free Gemini key (from https://aistudio.google.com).
The `.env` file is gitignored, so your key stays private.

## Step 6 — Regenerate the data (if needed)

The data is already in the zip, but you can regenerate any time:

```bash
python scripts/generate_policies.py
python scripts/generate_fhir.py
```

## Step 7 — Run the doctor

```bash
python scripts/check_env.py
```

You want all green PASS (a couple of WARNs are fine — they're things only
needed in later phases). If you see FAIL, the message tells you what to fix.

Expected healthy output:
```
  [PASS] Python version — 3.1x.x
  [PASS] synthetic policies — 3 found
  [PASS] synthetic FHIR cases — 7 found
  [PASS] config loads — provider=gemini
  [PASS] Gemini API key — loaded from .env
  [PASS] package: sentence-transformers ...
  ...
  Ready to build.
```

## Troubleshooting

- **`pydantic_settings` not found** → `pip install -r requirements.txt` didn't
  finish; re-run it inside the activated venv.
- **torch download huge / slow** → make sure you ran Step 3 (CPU index URL)
  before Step 4.
- **`check_env.py` can't import pa_system** → run it from the project root
  (`pa_system/`), not from inside `scripts/`.
- **Out of memory during install** → close other apps; the heavy step is torch.

Once the doctor is green, you're ready for **Phase 2: the Policy Retrieval Agent**.
