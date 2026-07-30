"""
_bootstrap.py  —  make `import pa_system` work from a bare `python scripts/X.py`
-------------------------------------------------------------------------------
Every script in this directory starts with `import _bootstrap  # noqa: F401`.

WHY THIS EXISTS AT ALL:
The package lives under src/ (the "src layout"), which keeps the importable
package separate from scripts, tests, and data. The standard way to use it is
`pip install -e .` — and after that, this module is a no-op.

But a script must also survive being run by someone who just cloned the repo and
has NOT installed it (a supervisor, an examiner at the viva, you on a fresh
machine at 2am). Previously each of the seven scripts and three test modules
carried its own copy of the two-line sys.path hack. Ten copies of a path
computation is ten chances for one of them to be wrong after a file moves, and it
made the import order in every script look like an accident.

So: ONE guarded, documented location. Tests do not need it — pyproject.toml sets
`pythonpath = ["src"]` for pytest, which is the cleaner mechanism where it is
available.
"""

import sys
from pathlib import Path

# scripts/_bootstrap.py -> project root
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def ensure_importable() -> None:
    """Put src/ on sys.path unless the package already resolves.

    The `find_spec` check means an installed (or already-importable) pa_system
    always wins: we never shadow a real installation with the working tree, which
    is what makes this safe to leave in place permanently rather than something
    to remember to strip out later.
    """
    from importlib.util import find_spec

    try:
        if find_spec("pa_system") is not None:
            return
    except (ImportError, ValueError):
        # A partially-initialised or namespace-shadowed name — fall through and
        # add src/ explicitly rather than guessing.
        pass

    path = str(SRC)
    if path not in sys.path:
        sys.path.insert(0, path)


ensure_importable()
