"""
build_index.py
--------------
OFFLINE index build (run once; re-run when policies change). Pipeline:
  LOAD (loader) -> CHUNK (semantic chunker) -> EMBED (MiniLM) -> INDEX (Chroma).

The result persists to config.chroma_dir, so query-time retrieval just loads it.
Swapping in real CMS docs later means: point the loader at them and re-run this
script — no agent code changes.

Run from the project root:
    python scripts/build_index.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pa_system.core.config import settings
from pa_system.rag import vector_store
from pa_system.rag.chunker import chunk_policy
from pa_system.rag.embedder import embed_texts
from pa_system.rag.loaders import SyntheticTxtLoader


def main():
    print("\n=== Building policy index ===\n")
    print(f"  strategy={settings.chunk_strategy}  model={settings.embedding_model}")

    policies = SyntheticTxtLoader().load()
    all_chunks = []
    for raw in policies:
        chunks = chunk_policy(raw)
        crit = sum(c.section == "criterion" for c in chunks)
        all_chunks.extend(chunks)
        flags = " ⚠conditional" if any(c.has_conditional_logic for c in chunks) else ""
        print(f"  {raw.policy_id}: {len(chunks)} chunks ({crit} criteria){flags}")

    if not all_chunks:
        print("\n  No chunks produced — aborting.")
        return 1

    print(f"\n  Embedding {len(all_chunks)} chunks (first run downloads ~80MB model)...")
    embeddings = embed_texts([c.embedding_text() for c in all_chunks])

    collection = vector_store.reset_collection()
    vector_store.add_chunks(collection, all_chunks, embeddings)
    print(f"  Indexed {collection.count()} chunks into '{settings.collection_name}'")
    print(f"  Persisted to {settings.chroma_dir}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
