"""
Shared test doubles.

`FakeLLMProvider` is the reason the LLM-assisted paths are testable at all. Those
paths were previously marked `# pragma: no cover - needs key`: the only way to
exercise them was to hold a live API key, so in practice they were never tested,
and the two places an LLM can influence output — resolving an INDETERMINATE
criterion, and rephrasing the explanation — went unverified in a project whose
central claim is that neither can introduce an unsupported fact.

A scripted fake removes the key requirement, so CI covers them for free and the
adversarial cases (a model that fabricates on purpose) can be expressed as tests
rather than hoped about.
"""

from __future__ import annotations

from pa_system.core.llm import LLMProvider


class FakeLLMProvider(LLMProvider):
    """Scripted LLM. Supply exactly one of:

        responses   a single string returned every call, or a list consumed in
                    order (None once exhausted, which exercises the degrade path)
        by_variant  {variant: response} for cache-variant-aware callers, used to
                    simulate a nondeterministic model in determinism experiments
        handler     callable(prompt, system) -> str | None, for responses that
                    must depend on what was actually asked

    Records every prompt, system prompt and temperature so a test can assert not
    just the result but WHETHER the model was consulted at all — which is how
    "rules run first and the LLM cannot override them" becomes checkable.
    """

    enabled = True
    name = "fake"

    def __init__(self, responses=None, by_variant=None, handler=None,
                 enabled: bool = True):
        super().__init__()
        self.responses = responses
        self.by_variant = by_variant or {}
        self.handler = handler
        self.enabled = enabled
        self.prompts: list[str] = []
        self.systems: list[str | None] = []
        self.temperatures: list[float] = []

    def complete(self, prompt, *, system=None, temperature=0.0, variant=""):
        self.prompts.append(prompt)
        self.systems.append(system)
        self.temperatures.append(temperature)
        self.call_count += 1

        if self.handler is not None:
            return self.handler(prompt, system)
        if variant in self.by_variant:
            return self.by_variant[variant]
        if isinstance(self.responses, list):
            return self.responses.pop(0) if self.responses else None
        return self.responses

    # -- assertions helpers -------------------------------------------------

    @property
    def was_called(self) -> bool:
        return self.call_count > 0

    def last_prompt(self) -> str | None:
        return self.prompts[-1] if self.prompts else None
