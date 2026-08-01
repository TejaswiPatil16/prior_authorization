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
    # PIN AN EXPLICIT VERSION, never a "-latest" alias: results in the
    # dissertation must be attributable to a specific model. `gemini-2.5-flash`
    # was the original pin and is now withdrawn for new API keys (the endpoint
    # 404s with "no longer available to new users"), which is exactly why the
    # model in use is recorded alongside every baseline result.
    gemini_model: str = "gemini-3.5-flash"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    # Base URL for any OPENAI-COMPATIBLE endpoint. Empty = OpenAI itself.
    # Groq, OpenRouter, Together and most hosted-inference services expose the
    # same /chat/completions contract, so pointing this at one of them makes the
    # existing OpenAIProvider work unchanged — no new SDK, no new adapter.
    # This matters for the baseline study: the Gemini free tier allows 20 requests
    # per DAY, which cannot complete a 510-call comparison, whereas Groq's free
    # tier allows 14,400/day.
    #   Groq:       https://api.groq.com/openai/v1
    #   OpenRouter: https://openrouter.ai/api/v1
    openai_base_url: str = ""

    # -------- Embeddings (local, free) --------
    # all-MiniLM-L6-v2: ~80MB, 384-dim, fast on CPU, good enough for policy text.
    embedding_model: str = "all-MiniLM-L6-v2"

    # -------- Vector store --------
    chroma_dir: str = str(PROJECT_ROOT / "data" / "chroma")
    collection_name: str = "cms_policies"

    # -------- Retrieval tuning --------
    top_k: int = 4              # how many chunks to retrieve per query
    chunk_min_chars: int = 200  # lower bound to avoid tiny, context-poor chunks

    # -------- Chunking strategy (Phase 2; real-CMS-ready) --------
    # "auto"   = try marker-based, fall back to recursive (recommended)
    # "marker" = force the multi-pattern criterion parser
    # "recursive" = force the structure-aware recursive splitter
    chunk_strategy: str = "auto"
    chunk_max_chars: int = 600  # upper bound for recursive/structural chunks

    # -------- Completeness / scaling --------
    # Real policies can have dozens of criteria. Above this count we flag the
    # policy as oversize so a later phase can do hierarchical / human-in-the-loop
    # handling instead of dumping a huge criteria list downstream.
    max_criteria_inline: int = 12

    # -------- Retrieval mode (enables the hybrid-vs-semantic ablation) --------
    # "hybrid"   = CPT routing + semantic grounding (recommended)
    # "semantic" = pure semantic across all policies (no CPT routing)
    retrieval_mode: str = "hybrid"

    # -------- Per-agent provider overrides (optional) --------
    # Only TWO of the five agents ever call an LLM: Clinical Validation (free-text
    # criterion interpretation, and only when a rule defers) and Explanation
    # (rephrasing an already-built rationale). Those are different jobs with
    # different stakes — one influences a clinical verdict, the other only prose —
    # so they need not share a model.
    #
    # EMPTY MEANS INHERIT. Leaving these blank keeps the single-provider setup
    # exactly as it was; that default matters because a split configuration is
    # harder to report in a results table, and every baseline number in this
    # project was produced with one model answering everything.
    #
    # Setting only the *model* (with an empty provider) switches model within the
    # globally selected provider — the common case, e.g. a stronger model for the
    # clinical judgement and a cheap one for prose.
    validation_llm_provider: str = ""
    validation_llm_model: str = ""
    explanation_llm_provider: str = ""
    explanation_llm_model: str = ""

    # -------- Data paths --------
    policies_dir: str = str(PROJECT_ROOT / "data" / "policies")
    fhir_dir: str = str(PROJECT_ROOT / "data" / "fhir")

    @property
    def project_root(self) -> Path:
        return PROJECT_ROOT

    def model_for(self, provider: str | None = None) -> str:
        """The configured model name for `provider` (default: the selected one)."""
        name = (provider or self.llm_provider or "none").lower()
        if name == "gemini":
            return self.gemini_model
        if name == "openai":
            return self.openai_model
        return "none"

    @property
    def active_model(self) -> str:
        """The model name for the CURRENTLY SELECTED provider.

        Callers that report or cache by model must use this rather than reading
        `gemini_model` directly. The response cache is keyed by model name, so
        hardcoding the Gemini model while actually calling an OpenAI-compatible
        endpoint would file Groq's replies under a Gemini key — silently mixing two
        models' answers in one cache, and mislabelling the model in results.
        """
        return self.model_for(self.llm_provider)

    def agent_llm(self, agent: str) -> tuple[str, str]:
        """Resolve (provider, model) for one agent, applying the inherit rules.

        `agent` is "validation" or "explanation". Returns the GLOBAL setting when
        no override is configured, so the common single-provider case is unchanged.
        """
        provider = getattr(self, f"{agent}_llm_provider", "") or self.llm_provider
        model = getattr(self, f"{agent}_llm_model", "") or self.model_for(provider)
        return (provider or "none").lower(), model


# A single shared instance the rest of the code imports.
settings = Settings()
