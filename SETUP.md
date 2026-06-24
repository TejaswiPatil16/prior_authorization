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

**Windows (PowerShell):**
```powershell
cd pa_system
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
cd pa_system
python3 -m venv .venv
source .venv/bin/activate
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
```

First run will also download the embedding model (~80MB) the first time you use
it in Phase 2 — that's normal and cached afterwards.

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
