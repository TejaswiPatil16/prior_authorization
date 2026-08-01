"""
Provider configuration: per-agent overrides, model selection, and the CLI flags.

Only two of the five agents ever call an LLM (Clinical Validation and
Explanation), and they may now run on different providers and models. That
flexibility introduces exactly one way to cause real damage:

    a per-agent override in someone's .env silently turning the LLM back ON
    inside a run that explicitly asked for deterministic, offline behaviour.

Every evaluation script and every fixture in this suite forces
`get_llm_provider("none")` and passes it down. If a settings-level override could
outrank that, `pytest` would start issuing live API calls on a developer's
machine and the reported metrics would stop being reproducible. The precedence
test below is the one that matters; the rest describe the resolution rules.
"""

import argparse

import pytest

from pa_system.core.config import Settings
from pa_system.core.llm import NoneProvider, get_agent_provider, get_llm_provider


@pytest.fixture
def cfg(monkeypatch):
    """A Settings instance isolated from the developer's .env.

    Constructed with explicit values rather than mutating the shared `settings`
    singleton: these tests change provider selection, and leaking that into the
    rest of the session would be exactly the failure mode being guarded against.
    """
    s = Settings(llm_provider="openai", openai_model="gpt-oss-120b",
                 gemini_model="gemini-3.5-flash",
                 openai_api_key="", gemini_api_key="")
    monkeypatch.setattr("pa_system.core.llm.settings", s)
    return s


# --------------------------------------------------------------------------
# Resolution rules
# --------------------------------------------------------------------------

def test_agents_inherit_the_global_provider_when_unset(cfg):
    """Empty per-agent settings must mean 'inherit', not 'none'. This is the
    default state of every existing .env, so it is the compatibility case."""
    assert cfg.agent_llm("validation") == ("openai", "gpt-oss-120b")
    assert cfg.agent_llm("explanation") == ("openai", "gpt-oss-120b")


def test_model_override_alone_stays_on_the_global_provider(cfg):
    """The common split: same endpoint, a stronger model for clinical judgement
    and the cheaper default for prose."""
    cfg.validation_llm_model = "llama-3.3-70b-versatile"
    assert cfg.agent_llm("validation") == ("openai", "llama-3.3-70b-versatile")
    assert cfg.agent_llm("explanation") == ("openai", "gpt-oss-120b")


def test_provider_override_pulls_in_that_providers_model(cfg):
    """Switching an agent to a different provider must pick up THAT provider's
    configured model, not carry the previous provider's model name across — a
    Gemini call with a Groq model name fails at request time, not at config time."""
    cfg.explanation_llm_provider = "gemini"
    assert cfg.agent_llm("explanation") == ("gemini", "gemini-3.5-flash")


def test_active_model_follows_the_selected_provider(cfg):
    """active_model keys the response cache. Reading the wrong provider's model
    files one model's answers under another's key."""
    assert cfg.active_model == "gpt-oss-120b"
    cfg.llm_provider = "gemini"
    assert cfg.active_model == "gemini-3.5-flash"
    cfg.llm_provider = "none"
    assert cfg.active_model == "none"


# --------------------------------------------------------------------------
# The precedence guarantee
# --------------------------------------------------------------------------

def test_explicit_override_beats_per_agent_settings(cfg):
    """THE safety test. A caller that forced 'none' must get 'none' for both
    agents, whatever the per-agent settings say."""
    cfg.validation_llm_provider = "openai"
    cfg.explanation_llm_provider = "gemini"
    forced = get_llm_provider("none")

    for agent in ("validation", "explanation"):
        resolved = get_agent_provider(agent, override=forced)
        assert resolved is forced
        assert isinstance(resolved, NoneProvider)
        assert resolved.enabled is False


def test_build_graph_with_forced_none_ignores_per_agent_settings(cfg):
    """Same guarantee one level up, through the real graph builder — the entry
    point every script and fixture actually uses."""
    from pa_system.graph import workflow

    cfg.validation_llm_provider = "gemini"
    captured = {}

    def spy(llm, as_of, validation_llm=None, explanation_llm=None):
        captured["validation"] = validation_llm
        captured["explanation"] = explanation_llm
        return {}

    # Stop after make_nodes: compiling the graph is not what is under test.
    workflow.node_mod.make_nodes, original = spy, workflow.node_mod.make_nodes
    try:
        with pytest.raises(Exception):  # noqa: B017 - empty node map cannot compile
            workflow.build_graph(llm=get_llm_provider("none"))
    finally:
        workflow.node_mod.make_nodes = original

    assert captured["validation"].enabled is False
    assert captured["explanation"].enabled is False


def test_disabled_provider_still_returns_an_object(cfg):
    """No key configured must degrade to disabled, never raise: a missing key is
    a rules-only run, not a crash."""
    provider = get_llm_provider("openai")
    assert provider.enabled is False
    assert provider.last_error is not None
    assert provider.complete("anything") is None


# --------------------------------------------------------------------------
# CLI flags (scripts/_llm.py)
# --------------------------------------------------------------------------

@pytest.fixture
def parser(monkeypatch):
    """_llm.py lives in scripts/, which is not an importable package."""
    import sys
    from pathlib import Path
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    sys.modules.pop("_llm", None)
    import _llm
    ap = argparse.ArgumentParser()
    _llm.add_llm_args(ap)
    return ap, _llm


def test_no_flags_changes_nothing(parser, cfg, monkeypatch):
    """Omitting --llm must leave the script's own default in force. A flag that
    silently starts spending API quota is a bad flag."""
    ap, _llm = parser
    monkeypatch.setattr(_llm, "settings", cfg)
    assert _llm.apply_llm_args(ap.parse_args([])) is None
    assert cfg.llm_provider == "openai"  # untouched


def test_model_flag_writes_to_the_selected_provider(parser, cfg, monkeypatch):
    """Order matters: --llm is applied before --model, so --model lands on the
    newly selected provider. Reversed, a Groq model name would be filed under
    gemini_model and the wrong thing would be called."""
    ap, _llm = parser
    monkeypatch.setattr(_llm, "settings", cfg)
    _llm.apply_llm_args(ap.parse_args(["--llm", "gemini", "--model", "gemini-2.0-flash"]))
    assert cfg.llm_provider == "gemini"
    assert cfg.gemini_model == "gemini-2.0-flash"
    assert cfg.openai_model == "gpt-oss-120b"  # the other provider is untouched


def test_model_is_ignored_for_none(parser, cfg, monkeypatch):
    """'none' has no model. Accepting one would imply the run used it."""
    ap, _llm = parser
    monkeypatch.setattr(_llm, "settings", cfg)
    _llm.apply_llm_args(ap.parse_args(["--llm", "none", "--model", "gpt-4o"]))
    assert cfg.openai_model == "gpt-oss-120b"
    assert cfg.gemini_model == "gemini-3.5-flash"


def test_unknown_provider_is_rejected_by_argparse(parser):
    """Typos must fail loudly at the CLI rather than silently degrading to
    rules-only, which would look like a working run producing wrong numbers."""
    ap, _ = parser
    with pytest.raises(SystemExit):
        ap.parse_args(["--llm", "grok"])
