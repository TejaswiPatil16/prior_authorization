"""
_llm.py  —  one definition of the provider-selection flags
-----------------------------------------------------------
`--llm` and `--model` let a script choose the LLM provider and model for a single
run, instead of editing `.env` and remembering to change it back.

WHY THIS MODULE EXISTS
`--model` already existed, but only in run_baselines.py, and no script had
`--llm` at all. Every other script hardcoded `get_llm_provider("none")`, so the
one question an examiner is most likely to ask — "show me the difference the LLM
makes" — could not be answered without editing configuration mid-demo. Sibling of
_corpus.py, which exists for the same reason and learned the same lesson.

DEFAULTING IS DELIBERATE
`--llm` defaults to None, meaning "whatever the script already did". It does NOT
default to the configured provider. A script that was deterministic and free
before this module must stay deterministic and free when run with no flags,
because that property is what makes the evaluation numbers reproducible — and a
flag that silently starts spending API quota is a bad flag.

NOTE ON THE MECHANISM
Both flags mutate the `settings` singleton, which is action at a distance and
means one process cannot run two providers at once except through the explicit
per-agent overrides in config.py. Acceptable for one-shot CLI scripts, not
acceptable inside the package — hence scripts/, not pa_system.core.
"""

from pa_system.core.config import settings

CHOICES = ("none", "gemini", "openai")


def add_llm_args(parser) -> None:
    """Register --llm/--model on an argparse parser."""
    parser.add_argument(
        "--llm", default=None, choices=CHOICES,
        help="LLM provider for this run. 'none' = rules-only (deterministic, "
             "free, no key). 'openai' also covers any OpenAI-compatible endpoint "
             "via OPENAI_BASE_URL (Groq, OpenRouter). Omit to keep the script's "
             "own default — which for every evaluation script is 'none'.")
    parser.add_argument(
        "--model", default=None,
        help="override the provider's model for this run, e.g. "
             "'llama-3.3-70b-versatile'. The response cache is keyed by model "
             "name, so two models' answers never mix in one set of results.")


def apply_llm_args(args) -> str | None:
    """Apply --llm/--model to `settings`. Returns the selected provider name, or
    None when --llm was not given (the caller then keeps its own default).

    Order matters: the provider is set BEFORE the model, because `--model` writes
    to whichever provider's field is now selected. Reversing the two would file a
    Groq model name under `gemini_model` and silently call the wrong thing.

    Deliberately tolerant of a parser that never registered the flags, so a script
    can call this unconditionally.
    """
    provider = getattr(args, "llm", None)
    model = getattr(args, "model", None)

    if provider:
        settings.llm_provider = provider
    if model:
        target = (provider or settings.llm_provider or "none").lower()
        if target == "openai":
            settings.openai_model = model
        elif target == "gemini":
            settings.gemini_model = model
        # 'none' ignores --model: there is no model to override, and silently
        # accepting one would imply a run used it.
    return provider


def describe(provider) -> str:
    """One-line provenance string for a run header: what actually answered.

    Prints the resolved endpoint and model rather than the configured provider
    name, because `openai` pointed at Groq is not OpenAI and a results file that
    says otherwise misdescribes the experiment.
    """
    if not getattr(provider, "enabled", False):
        reason = getattr(provider, "last_error", None)
        return f"provider={provider.name} (rules-only{'; ' + reason if reason else ''})"
    return f"provider={provider.name}  model={provider.model or settings.active_model}"
