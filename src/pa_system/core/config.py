"""
config.py
---------
Central configuration for the whole system. Everything that might change —
which LLM provider, which embedding model, where data lives, retrieval settings —
is defined here in ONE place, loaded from environment variables / a .env file.

WHY THIS MATTERS (software-engineering hygiene you already know, applied to ML):
- No API keys hard-coded in source (they come from .env, which is gitignored).
- Swapping LLM provider = change LLM_PROVIDER in .env, not editing agent code.
- Tuning retrieval (chunk size, top-k) = change one value, re-run, compare.

Usage from any module:
    from pa_system.core.config import settings
    print(settings.embedding_model)
"""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


# Project root = three levels up from this file
# (.../src/pa_system/core/config.py -> project root)
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    # Tell pydantic to read a .env file at the project root.
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # -------- LLM provider (swappable) --------
    # "gemini" (free tier, recommended) or "openai" or "none" (rules-only).
    llm_provider: str = "gemini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    # -------- Embeddings (local, free) --------
    # all-MiniLM-L6-v2: ~80MB, 384-dim, fast on CPU, good enough for policy text.
    embedding_model: str = "all-MiniLM-L6-v2"

    # -------- Vector store --------
    chroma_dir: str = str(PROJECT_ROOT / "data" / "chroma")
    collection_name: str = "cms_policies"

    # -------- Retrieval tuning --------
    top_k: int = 4              # how many chunks to retrieve per query
    chunk_min_chars: int = 200  # lower bound to avoid tiny, context-poor chunks

    # -------- Data paths --------
    policies_dir: str = str(PROJECT_ROOT / "data" / "policies")
    fhir_dir: str = str(PROJECT_ROOT / "data" / "fhir")

    @property
    def project_root(self) -> Path:
        return PROJECT_ROOT


# A single shared instance the rest of the code imports.
settings = Settings()
