"""
llm.py  —  the swappable, config-driven LLM provider adapter
------------------------------------------------------------
Every agent that wants an LLM goes through THIS adapter, never through a vendor
SDK directly. Two consequences the dissertation cares about:

  1. LLM usage is OPTIONAL and OFF BY DEFAULT for tests. When
     LLM_PROVIDER=none the factory returns a NoneProvider whose `.enabled` is
     False, so every agent takes its deterministic rules-only path. The whole
     pipeline then runs cost-free and reproducibly (no network, no API key).

  2. LLM usage is SWAPPABLE. Switching gemini/openai/none is a config change,
     not an edit to agent code — exactly the seam we established for embeddings
     and retrieval in Phase 2.

DESIGN RULE the agents rely on: an LLM here may only INTERPRET or REPHRASE text
that is already grounded in retrieved policy chunks + validated FHIR evidence.
It is never a source of new facts. Enforcing that is the agents' job; this
module just provides the (optional) capability.

NOTE (out of scope, MVP): no retry/backoff, rate-limit handling, token
accounting, or response caching. Real deployment needs them; flagged, not built.
"""

from __future__ import annotations

from pa_system.core.config import settings


class LLMProvider:
    """Base adapter. `enabled` is the single flag agents branch on."""

    enabled: bool = False
    name: str = "base"

    def complete(self, prompt: str, *, system: str | None = None) -> str | None:
        """Return the model's text completion, or None if unavailable. Agents
        MUST treat None as 'no LLM' and fall back to rules — so a missing key or
        a provider error degrades to deterministic behaviour, never a crash."""
        raise NotImplementedError


class NoneProvider(LLMProvider):
    """Rules-only mode. Deterministic and free. `complete` always returns None,
    which every agent reads as 'take the deterministic path'."""

    enabled = False
    name = "none"

    def complete(self, prompt: str, *, system: str | None = None) -> str | None:
        return None


class GeminiProvider(LLMProvider):
    """Google Gemini Flash (free tier) via google-generativeai. Constructed lazily
    so importing this module never requires the SDK or a key unless actually used.
    Any construction/call failure downgrades to disabled rather than raising, so
    the pipeline stays runnable."""

    name = "gemini"

    def __init__(self) -> None:
        self._model = None
        self.enabled = False
        key = settings.gemini_api_key
        if not key or key == "paste_your_gemini_key_here":
            return  # no key -> stay disabled, agents use rules
        try:  # pragma: no cover - exercised only with a real key present
            import google.generativeai as genai

            genai.configure(api_key=key)
            self._model = genai.GenerativeModel(settings.gemini_model)
            self.enabled = True
        except Exception:
            self._model = None
            self.enabled = False

    def complete(self, prompt: str, *, system: str | None = None) -> str | None:  # pragma: no cover - needs key
        if not self.enabled or self._model is None:
            return None
        try:
            full = f"{system}\n\n{prompt}" if system else prompt
            resp = self._model.generate_content(full)
            return (resp.text or "").strip() or None
        except Exception:
            return None


class OpenAIProvider(LLMProvider):
    """OpenAI chat completions. Same degrade-to-disabled contract as Gemini."""

    name = "openai"

    def __init__(self) -> None:
        self._client = None
        self.enabled = False
        if not settings.openai_api_key:
            return
        try:  # pragma: no cover - exercised only with a real key present
            from openai import OpenAI

            self._client = OpenAI(api_key=settings.openai_api_key)
            self.enabled = True
        except Exception:
            self._client = None
            self.enabled = False

    def complete(self, prompt: str, *, system: str | None = None) -> str | None:  # pragma: no cover - needs key
        if not self.enabled or self._client is None:
            return None
        try:
            messages = ([{"role": "system", "content": system}] if system else []) + [
                {"role": "user", "content": prompt}
            ]
            resp = self._client.chat.completions.create(
                model=settings.openai_model, messages=messages, temperature=0.0)
            return (resp.choices[0].message.content or "").strip() or None
        except Exception:
            return None


def get_llm_provider(provider: str | None = None) -> LLMProvider:
    """Factory. `provider` overrides config (useful in tests to force 'none').
    Unknown / 'none' -> NoneProvider (rules-only). Never raises: an unreachable
    real provider still returns an object whose `.enabled` is False."""
    name = (provider or settings.llm_provider or "none").lower()
    if name == "gemini":
        return GeminiProvider()
    if name == "openai":
        return OpenAIProvider()
    return NoneProvider()
