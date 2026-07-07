"""
export_graph.py
---------------
Export the COMPILED LangGraph as Mermaid text (and optionally write a .mmd file),
so the dissertation figure is the actual compiled pipeline, not a hand drawing.

    python scripts/export_graph.py            # print mermaid to stdout
    python scripts/export_graph.py --write    # also write docs/graph.mmd
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pa_system.graph import export_mermaid  # noqa: E402


def main(write: bool) -> int:
    mermaid = export_mermaid()
    print(mermaid)
    if write:
        out = ROOT / "docs"
        out.mkdir(exist_ok=True)
        (out / "graph.mmd").write_text(mermaid, encoding="utf-8")
        print(f"\n[wrote] {out / 'graph.mmd'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(write="--write" in sys.argv))
