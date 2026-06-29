"""
embedder.py
-----------
Turns text into embedding vectors using a LOCAL sentence-transformers model
(all-MiniLM-L6-v2): ~80MB, 384 dimensions, runs on CPU, free, no data leaves the
machine. The model is loaded once and cached.

KEY INVARIANT: the SAME model and the SAME normalization must be used to embed
both the policy chunks (build time) and the query (query time) — otherwise the
two live in different geometries and cosine similarity is meaningless.

We normalize vectors to unit length so cosine similarity reduces to a dot
product and pairs with ChromaDB's cosine space.
"""

from functools import lru_cache

from pa_system.core.config import settings


@lru_cache(maxsize=1)
def get_model():
    """Lazy singleton. Import is inside the function so merely importing this
    module (e.g. in fast unit tests) doesn't load PyTorch."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(settings.embedding_model)


def embed_texts(texts: list[str]) -> list[list[float]]:
    model = get_model()
    vecs = model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)
    return vecs.tolist()


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]
