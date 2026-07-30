"""
UI contract tests.

`ui/app.py` cannot be imported by pytest — Streamlit scripts need a live script-run
context — so it is the one component the suite cannot execute directly. That makes
it the component most likely to break silently: the `confidence` ->
`evidence_completeness` rename would have taken the demo down with a plain
AttributeError, discovered only when someone launched it, plausibly during a viva.

These tests therefore assert the CONTRACT the UI depends on: that every field it
reads exists on a real pipeline result. They deliberately mirror the attribute
accesses in ui/app.py. If you add a field to the UI, add it here; if a rename
breaks the UI, this fails first.
"""

import json
import re
from pathlib import Path

import pytest

from pa_system.core.config import settings
from pa_system.core.contracts import Outcome, Verdict
from pa_system.graph import build_graph, run_case_graph

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "ui" / "app.py"


@pytest.fixture(scope="module")
def _graph_and_llm(_index_built):  # noqa: PT019
    # Depends on the SESSION-scoped build, not the function-scoped `built_index`
    # handle: a module-scoped fixture cannot request a function-scoped one, and
    # these tests need the index to exist rather than a live collection object.
    from pa_system.core.llm import get_llm_provider
    llm = get_llm_provider("none")
    return llm, build_graph(llm=llm)


def _run(case_id: str, data_dir: str, graph, llm):
    previous = settings.fhir_dir
    settings.fhir_dir = data_dir
    try:
        return run_case_graph(case_id, llm=llm, graph=graph)
    finally:
        settings.fhir_dir = previous


@pytest.mark.parametrize("case_id", ["CASE-001", "CASE-003", "CASE-005"])
def test_every_field_the_ui_reads_exists(case_id, _graph_and_llm, _index_built):
    """One APPROVE, one PEND (exercises the InformationRequest panel), one DENY."""
    llm, graph = _graph_and_llm
    result = _run(case_id, str(ROOT / "data" / "fhir"), graph, llm)

    d = result.decision
    assert isinstance(d.outcome, Outcome)
    assert isinstance(d.precedence_rule, str) and d.precedence_rule
    assert 0.0 <= d.evidence_completeness <= 1.0
    assert isinstance(d.completeness_basis, str) and d.completeness_basis
    assert d.calibrated is False
    assert isinstance(d.rationale, str)
    assert isinstance(d.structure_rule, str)
    assert isinstance(d.structure_declared, bool)
    assert isinstance(d.logic_outline, list)

    for c in result.criteria:
        assert isinstance(c.verdict, Verdict)
        assert c.criterion_label and c.policy_id and c.source_file
        assert isinstance(c.required, bool)
        assert isinstance(c.method, str)
        assert 0.0 <= c.certainty <= 1.0
        assert isinstance(c.criterion_text, str)
        for item in c.evidence_used:
            assert item.cite()
        assert isinstance(c.missing_evidence, list)

    co = result.coding
    assert isinstance(co.policy_ids, list)
    assert isinstance(co.consistent, bool)
    for flag in co.flags:
        assert flag.type and flag.severity in {"error", "warning"} and flag.message

    rt = result.retrieval
    assert rt.routing_method
    for cand in rt.candidate_policies:
        assert cand.policy_id and cand.tier and isinstance(cand.score, float)
    for match in rt.top_matches:
        assert match.chunk.label() and isinstance(match.score, float)
    assert isinstance(rt.notes, list)

    ex = result.explanation
    assert ex.text and ex.generated_by in {"template", "llm"}
    assert isinstance(ex.rephrase_attempted, bool)
    assert isinstance(ex.guard_violations, list)
    assert isinstance(ex.citations, list)

    assert result.request.model_dump()
    assert result.trace
    assert json.loads(result.model_dump_json())


def test_pend_case_populates_the_information_request_panel(_graph_and_llm, _index_built):
    """The panel is the visible proof that a PEND is not a dead end, so it must
    never render empty."""
    llm, graph = _graph_and_llm
    result = _run("CASE-003", str(ROOT / "data" / "fhir"), graph, llm)
    assert result.decision.outcome == Outcome.PEND
    info = result.information_request
    assert info is not None
    assert info.reason
    assert info.missing_items, "a PEND must name what evidence would resolve it"
    assert info.unresolved_criteria
    assert isinstance(info.coding_warnings, list)


def test_ui_works_against_the_generated_corpus(_graph_and_llm, _index_built):
    """The corpus switch in the sidebar must resolve cases from data/fhir_eval too."""
    from pa_system.eval import dataset
    llm, graph = _graph_and_llm
    rows = dataset.load_index()
    result = _run(rows[0]["case_id"], str(dataset.DEFAULT_DIR), graph, llm)
    assert result.decision.outcome.value in {"APPROVE", "DENY", "PEND"}


# =============================================================================
# Static checks on the app source — the parts pytest cannot execute
# =============================================================================

def test_app_does_not_reference_a_confidence_field():
    """Guards the specific regression that motivated this module. The field is
    `evidence_completeness`; a stray `.confidence` would crash the demo at
    launch."""
    source = APP.read_text(encoding="utf-8")
    assert not re.search(r"\bdecision\.confidence\b", source)
    assert not re.search(r"\bd\.confidence\b", source)
    assert "evidence_completeness" in source


def test_app_states_that_the_score_is_not_a_probability():
    """The honest label is a requirement, not decoration: this page is shown to the
    audience most likely to over-trust a number presented as confidence."""
    source = APP.read_text(encoding="utf-8")
    assert "Not a confidence score and not a probability" in source
    assert "0.472" in source, "the measured AUROC should be quoted, not paraphrased"


def test_app_surfaces_rejected_rephrases():
    """A suppressed hallucination is evidence the guard works and must be visible,
    not silently swallowed."""
    source = APP.read_text(encoding="utf-8")
    assert "guard_violations" in source
    assert "REJECTED" in source


def test_app_contains_no_clinical_thresholds():
    """The UI is a rendering layer. If it had to compute anything to be
    presentable, the structured result would be incomplete — which is the opposite
    of what the project claims."""
    source = APP.read_text(encoding="utf-8")
    for forbidden in ("criteria_rules", "DecisionAgent", "ClinicalValidationAgent",
                      "MedicalCodingAgent", "criteria_logic"):
        assert forbidden not in source, (
            f"ui/app.py references {forbidden}; it must render results, not "
            f"reproduce reasoning")
