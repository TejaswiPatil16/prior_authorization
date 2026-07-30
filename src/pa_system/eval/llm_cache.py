"""
llm_cache.py  —  on-disk response cache for evaluation runs
-----------------------------------------------------------
Wraps any LLMProvider so identical calls are answered from disk instead of the
API. Evaluation infrastructure, deliberately NOT in core/llm.py: the pipeline
should never silently serve a cached clinical judgement, but a scoring run must be
repeatable without re-billing every call.

WHY THIS IS NECESSARY HERE
Scoring 255 cases across two LLM baselines is ~510 calls per pass, and the Gemini
free tier rate-limits well below that (the 2.0-flash models on this key already
return 429). Without a cache, a run that dies at case 180 has to start over, and
re-running the comparison for a corrected metric means paying the whole cost
again. With it, the second pass is instant and the recorded results are stable.

WHY IT DOES NOT UNDERMINE THE DETERMINISM MEASUREMENT
A cache would make any system look perfectly deterministic — same prompt, same
stored answer. That would fake the exact property being measured. So the cache key
includes a `variant` tag, and the determinism experiment issues its repeats under
DIFFERENT variants ("rep0", "rep1", ...), each a genuine separate API call. Repeat
runs of the whole experiment then reuse those distinct calls, which is the
behaviour we want: reproducible reporting of real observed variability.

Cache entries record the model name, so changing models invalidates them rather
than mixing results from two models into one table.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pa_system.core.config import settings
from pa_system.core.llm import LLMProvider

DEFAULT_CACHE_DIR = Path(settings.project_root) / "data" / "llm_cache"


def _key(model: str, system: str | None, prompt: str, temperature: float,
         variant: str) -> str:
    blob = json.dumps(
        {"model": model, "system": system, "prompt": prompt,
         "temperature": temperature, "variant": variant},
        sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]


class CachingProvider(LLMProvider):
    """Decorator over a real provider. Transparent: same `complete` contract."""

    def __init__(self, inner: LLMProvider, cache_dir: Path | str | None = None,
                 model: str | None = None, read: bool = True, write: bool = True,
                 max_live_calls: int | None = None):
        super().__init__()
        self.inner = inner
        self.enabled = inner.enabled
        self.name = f"cached:{inner.name}"
        # active_model, not gemini_model: keying Groq replies under a Gemini
        # model name would mix two models' answers in one cache.
        self.model = model or settings.active_model
        self.dir = Path(cache_dir or DEFAULT_CACHE_DIR)
        self.read = read
        self.write = write
        # Hard ceiling on LIVE calls for this process. Set it to the daily quota
        # and a run stops at the limit instead of spending its last attempts
        # collecting 429s. Cache hits are free and do NOT count against it, so a
        # resumed run replays everything already paid for and spends the budget
        # only on genuinely new work.
        self.max_live_calls = max_live_calls
        self.budget_exhausted = False
        self.hits = 0
        self.misses = 0
        self.dir.mkdir(parents=True, exist_ok=True)

    def complete(self, prompt: str, *, system: str | None = None,
                 temperature: float = 0.0, variant: str = "") -> str | None:
        path = self.dir / f"{_key(self.model, system, prompt, temperature, variant)}.json"
        if self.read and path.exists():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                self.hits += 1
                return payload.get("response")
            except (json.JSONDecodeError, OSError):
                # A truncated entry (interrupted write) must not be trusted or
                # crash the run — drop it and fall through to a live call.
                path.unlink(missing_ok=True)

        # Cache MISS with the daily quota already gone: skip the call. Cached
        # entries above are still served, so a run resumed on a later day makes
        # real progress instead of re-failing everything it already has.
        if self.inner.quota_exhausted:
            self.quota_exhausted = True
            self.last_error = self.inner.last_error
            return None

        if self.max_live_calls is not None and self.misses >= self.max_live_calls:
            self.budget_exhausted = True
            self.last_error = (f"per-run call budget reached "
                               f"({self.misses}/{self.max_live_calls} live calls)")
            return None

        self.misses += 1
        response = self.inner.complete(prompt, system=system, temperature=temperature)
        self.call_count = self.inner.call_count
        self.error_count = self.inner.error_count
        self.last_error = self.inner.last_error
        self.quota_exhausted = self.inner.quota_exhausted

        # Only successes are cached. Caching a None would permanently freeze a
        # transient rate-limit failure into the dataset.
        if self.write and response is not None:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({
                "model": self.model, "system": system, "prompt": prompt,
                "temperature": temperature, "variant": variant,
                "response": response,
            }, indent=2), encoding="utf-8")
            tmp.replace(path)   # atomic: never leaves a half-written entry
        return response

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {"hits": self.hits, "misses": self.misses,
                "hit_rate": self.hits / total if total else 0.0,
                "live_calls": self.misses, "budget": self.max_live_calls,
                "budget_exhausted": self.budget_exhausted,
                "quota_exhausted": self.quota_exhausted,
                "errors": self.error_count, "last_error": self.last_error}

    def stop_requested(self) -> bool:
        """True when no further live call can succeed in this run — either the
        daily quota is gone or the per-run budget is spent."""
        return self.quota_exhausted or self.budget_exhausted
