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

RATE LIMITING AND DIAGNOSIS (added for the baseline study):
`complete()` still returns None on any failure — every agent depends on that to
fall back to rules — but a swallowed exception used to leave NO way to tell
"no key" from "model retired" from "rate limited". That cost real debugging time:
a configured provider reported `enabled=True` and silently returned None for
every call because the pinned model had been withdrawn.

So failures are now recorded on `last_error` (and counted), and transient
rate-limit / server errors are retried with exponential backoff. The return
contract is unchanged.

NOTE (still out of scope, MVP): token accounting and response caching are not
here. Caching is evaluation infrastructure and lives in eval/llm_cache.py, so
scoring runs are repeatable without re-billing every call.
"""

from __future__ import annotations

import logging
import random
import re
import time
from urllib.parse import urlparse

from pa_system.core.config import settings

log = logging.getLogger("pa_system.llm")

# Exception class NAMES treated as transient. Matched by name so this module never
# has to import a vendor SDK just to reference its error types.
_TRANSIENT = {
    "ResourceExhausted",      # 429 quota / rate limit
    "TooManyRequests",
    "ServiceUnavailable",     # 503
    "InternalServerError",    # 500
    "DeadlineExceeded",
    "RateLimitError",         # openai
    "APIConnectionError",
    "APITimeoutError",
}

MAX_ATTEMPTS = 4
BASE_BACKOFF_SECONDS = 2.0

# A 429 can mean two very different things and they need opposite handling:
#   per-MINUTE rate limit  -> back off a few seconds and it succeeds
#   per-DAY  project quota -> nothing will succeed until tomorrow
# Retrying the second wastes attempts and turns a fast, clear failure into a slow,
# confusing one. Detected by substring because the distinction lives in the error
# body, not the exception type (both surface as ResourceExhausted).
_DAILY_QUOTA_MARKERS = ("perday", "per day", "requestsperday", "quota exceeded for metric")


def _is_daily_quota(exc: Exception) -> bool:
    text = str(exc).lower().replace("_", "").replace("-", "")
    return any(marker.replace("_", "") in text for marker in _DAILY_QUOTA_MARKERS)


def _is_transient(exc: Exception) -> bool:
    if type(exc).__name__ not in _TRANSIENT:
        return False
    return not _is_daily_quota(exc)


# Providers that rate-limit per MINUTE usually say exactly how long to wait, e.g.
#   "Rate limit reached ... Please try again in 55.522s"
#   "... Please try again in 7m10.272s"
# Blind exponential backoff ignores that hint, and on a token-per-minute limit the
# 2/4/8s ladder expires well before the window resets — every attempt is spent
# inside the same blocked minute, so the call returns None even though waiting a
# few more seconds would have succeeded. During the baseline study that produced
# ~1 usable response per two minutes and silently dropped the rest, which is a
# measurement artefact, not a property of the model being measured.
_RETRY_HINT_RE = re.compile(r"try again in\s+(?:(\d+)m)?([\d.]+)s", re.IGNORECASE)

# Ceiling on an honoured hint. A per-minute window never needs more than this, and
# anything longer means the limit is really a daily one wearing a per-minute
# message — better to fail fast and let the caller resume later.
MAX_HINTED_SLEEP_SECONDS = 90.0


def _retry_after_seconds(exc: Exception) -> float | None:
    """Seconds the provider asked us to wait, or None if it did not say."""
    m = _RETRY_HINT_RE.search(str(exc))
    if not m:
        return None
    minutes = float(m.group(1) or 0)
    return minutes * 60 + float(m.group(2))


def _sleep_for_attempt(attempt: int, exc: Exception | None = None,
                       jitter: random.Random | None = None) -> float:
    """Seconds to wait before the next attempt.

    Prefers the provider's own "try again in Xs" hint, padded by a second so we
    wake up after the window rather than exactly on its edge. Falls back to
    exponential backoff with full jitter: 2s, 4s, 8s (+/- jitter).

    Jitter matters on a free tier — a bare doubling sequence makes concurrent
    workers retry in lockstep and re-trigger the same limit.
    """
    if exc is not None:
        hint = _retry_after_seconds(exc)
        if hint is not None and hint <= MAX_HINTED_SLEEP_SECONDS:
            return hint + 1.0
    rng = jitter or random
    return BASE_BACKOFF_SECONDS * (2 ** attempt) * (0.5 + rng.random() / 2)


class LLMProvider:
    """Base adapter. `enabled` is the single flag agents branch on."""

    enabled: bool = False
    name: str = "base"

    def __init__(self, model: str | None = None) -> None:
        self.last_error: str | None = None
        self.call_count: int = 0
        self.error_count: int = 0
        # The model this instance actually calls. Held per-INSTANCE rather than
        # read from settings at call time, because two agents may now run on two
        # different models simultaneously; a settings lookup inside complete()
        # would give both of them whichever one was configured globally.
        self.model: str = model or ""
        # Set once a per-DAY quota rejection is seen. Callers doing bulk work
        # should check it and stop rather than issue hundreds of doomed calls: a
        # daily quota does not recover within a run.
        self.quota_exhausted: bool = False

    def complete(self, prompt: str, *, system: str | None = None,
                 temperature: float = 0.0) -> str | None:
        """Return the model's text completion, or None if unavailable. Agents
        MUST treat None as 'no LLM' and fall back to rules — so a missing key or
        a provider error degrades to deterministic behaviour, never a crash.

        `temperature` defaults to 0.0: for a research harness, the greedy setting
        is the one that makes repeated runs comparable. Determinism is MEASURED
        rather than assumed (see eval/baselines.py) — LLM APIs are not bit-exact
        even at temperature 0, and that residual variability is a finding, not an
        inconvenience to hide.
        """
        raise NotImplementedError

    def _record_failure(self, exc: Exception) -> None:
        self.error_count += 1
        self.last_error = f"{type(exc).__name__}: {exc}"
        if _is_daily_quota(exc):
            self.quota_exhausted = True
            log.error("LLM daily quota exhausted — stop issuing calls: %s",
                      str(exc)[:200])
        else:
            log.warning("LLM call failed: %s", self.last_error)


class NoneProvider(LLMProvider):
    """Rules-only mode. Deterministic and free. `complete` always returns None,
    which every agent reads as 'take the deterministic path'."""

    enabled = False
    name = "none"

    def __init__(self, model: str | None = None) -> None:
        super().__init__(model="none")

    def complete(self, prompt: str, *, system: str | None = None,
                 temperature: float = 0.0) -> str | None:
        return None


class GeminiProvider(LLMProvider):
    """Google Gemini Flash (free tier) via google-generativeai. Constructed lazily
    so importing this module never requires the SDK or a key unless actually used.
    Any construction/call failure downgrades to disabled rather than raising, so
    the pipeline stays runnable."""

    name = "gemini"

    def __init__(self, model: str | None = None) -> None:
        super().__init__(model=model or settings.gemini_model)
        self._model = None
        self.enabled = False
        key = settings.gemini_api_key
        if not key or key == "paste_your_gemini_key_here":
            self.last_error = "no GEMINI_API_KEY configured"
            return  # no key -> stay disabled, agents use rules
        try:  # pragma: no cover - exercised only with a real key present
            import google.generativeai as genai

            genai.configure(api_key=key)
            self._model = genai.GenerativeModel(self.model)
            self.enabled = True
        except Exception as exc:
            self._model = None
            self.enabled = False
            self.last_error = f"{type(exc).__name__}: {exc}"

    def complete(self, prompt: str, *, system: str | None = None,
                 temperature: float = 0.0) -> str | None:  # pragma: no cover - needs key
        # NOTE: construction succeeding does NOT prove the model is usable — the
        # SDK builds a GenerativeModel for any name and only fails at call time
        # (a withdrawn model 404s, an exhausted quota 429s). `last_error` is
        # therefore the only way to distinguish those from "no LLM configured".
        if not self.enabled or self._model is None:
            return None
        full = f"{system}\n\n{prompt}" if system else prompt
        config = {"temperature": temperature}
        for attempt in range(MAX_ATTEMPTS):
            try:
                self.call_count += 1
                resp = self._model.generate_content(full, generation_config=config)
                self.last_error = None
                return (resp.text or "").strip() or None
            except Exception as exc:
                self._record_failure(exc)
                if not _is_transient(exc) or attempt == MAX_ATTEMPTS - 1:
                    return None
                time.sleep(_sleep_for_attempt(attempt, exc))
        return None


class OpenAIProvider(LLMProvider):
    """Any OPENAI-COMPATIBLE chat-completions endpoint.

    Despite the name this is not OpenAI-specific: setting `OPENAI_BASE_URL` points
    it at Groq, OpenRouter, Together, or a local vLLM/Ollama server, all of which
    implement the same /chat/completions contract. One adapter, many providers —
    the same swappability the project claims for embeddings and retrieval.

    This exists because provider quotas, not capability, became the binding
    constraint on the baseline study: the Gemini free tier allows 20 requests per
    DAY, which cannot complete a 510-call comparison in any reasonable time.

    METHODOLOGICAL WARNING: run BOTH LLM baselines (B1 and B2) on the SAME model.
    B2 exists to isolate what agent decomposition contributes over plain RAG; if
    the two arms use different models, any difference is attributable to the model
    instead, and the comparison is worthless. The response cache is keyed by model
    name, so switching starts a fresh cache silently rather than warning you.
    """

    name = "openai"

    def __init__(self, model: str | None = None) -> None:
        super().__init__(model=model or settings.openai_model)
        self._client = None
        self.enabled = False
        if not settings.openai_api_key:
            self.last_error = "no OPENAI_API_KEY configured"
            return
        try:  # pragma: no cover - exercised only with a real key present
            from openai import OpenAI

            kwargs = {"api_key": settings.openai_api_key}
            if settings.openai_base_url:
                kwargs["base_url"] = settings.openai_base_url
                # Report the ACTUAL endpoint, not "openai". This string is written
                # into baseline results and health checks; recording "openai" for a
                # run that actually hit Groq would misdescribe the experiment.
                host = urlparse(settings.openai_base_url).netloc or settings.openai_base_url
                self.name = f"openai-compatible:{host}"
            self._client = OpenAI(**kwargs)
            self.enabled = True
        except Exception as exc:
            self._client = None
            self.enabled = False
            self.last_error = f"{type(exc).__name__}: {exc}"

    def complete(self, prompt: str, *, system: str | None = None,
                 temperature: float = 0.0) -> str | None:  # pragma: no cover - needs key
        if not self.enabled or self._client is None:
            return None
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        for attempt in range(MAX_ATTEMPTS):
            try:
                self.call_count += 1
                resp = self._client.chat.completions.create(
                    model=self.model, messages=messages,
                    temperature=temperature)
                self.last_error = None
                return (resp.choices[0].message.content or "").strip() or None
            except Exception as exc:
                self._record_failure(exc)
                if not _is_transient(exc) or attempt == MAX_ATTEMPTS - 1:
                    return None
                time.sleep(_sleep_for_attempt(attempt, exc))
        return None


def get_llm_provider(provider: str | None = None,
                     model: str | None = None) -> LLMProvider:
    """Factory. `provider` overrides config (useful in tests to force 'none');
    `model` overrides that provider's configured model for this instance only.
    Unknown / 'none' -> NoneProvider (rules-only). Never raises: an unreachable
    real provider still returns an object whose `.enabled` is False."""
    name = (provider or settings.llm_provider or "none").lower()
    if name == "gemini":
        return GeminiProvider(model=model)
    if name == "openai":
        return OpenAIProvider(model=model)
    return NoneProvider()


def get_agent_provider(agent: str, override: LLMProvider | None = None) -> LLMProvider:
    """The provider for one agent ("validation" | "explanation").

    `override` wins outright and is returned unchanged. That precedence is the
    load-bearing part: every script and test that forces `get_llm_provider("none")`
    passes the result down as an override, and a per-agent setting in a developer's
    .env must NOT be able to turn the LLM back on inside a run that asked for
    deterministic, offline behaviour.
    """
    if override is not None:
        return override
    name, model = settings.agent_llm(agent)
    return get_llm_provider(name, model=model)
