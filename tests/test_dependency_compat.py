"""
Dependency compatibility guards.

The project deliberately ships TWO web surfaces over the same pipeline:

    FastAPI   src/pa_system/api/main.py   machine-facing JSON API (integration)
    Streamlit ui/app.py                   human-facing demo page (explainability)

Both ultimately sit on `starlette`, and their requirements can conflict. Installing
`streamlit==1.60` upgraded starlette from 0.37.2 to 1.3.1, which FastAPI 0.111.1
forbids (`starlette<0.38`), and the entire API broke — `test_api.py` stopped even
importing, with `Router.__init__() got an unexpected keyword argument`.

That failure mode is nasty because it arrives via a THIRD package: nothing in this
repository changed, the API simply stopped working after an unrelated `pip install`.
These tests make it loud and immediate instead. They check the installed
environment, not our source, which is exactly the point.
"""

from importlib.metadata import PackageNotFoundError, distribution, version

import pytest
from packaging.requirements import Requirement
from packaging.version import Version


def _installed(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _requirements(package: str, dependency: str) -> list[Requirement]:
    """Every declared requirement `package` places on `dependency`."""
    try:
        declared = distribution(package).requires or []
    except PackageNotFoundError:
        return []
    out = []
    for raw in declared:
        req = Requirement(raw)
        if req.name.lower() == dependency.lower():
            out.append(req)
    return out


def test_fastapi_is_installed():
    assert _installed("fastapi"), "the API layer requires fastapi"


def test_installed_starlette_satisfies_fastapi():
    """The exact breakage. If this fails, the API is broken even though no project
    file changed — check what was installed most recently."""
    starlette = _installed("starlette")
    assert starlette, "starlette missing; fastapi cannot work"
    for req in _requirements("fastapi", "starlette"):
        assert req.specifier.contains(Version(starlette), prereleases=True), (
            f"installed starlette {starlette} violates fastapi's requirement "
            f"'{req}'. This breaks src/pa_system/api/main.py. Reinstall a "
            f"compatible starlette, or bump fastapi and re-run tests/test_api.py.")


def test_streamlit_if_present_does_not_conflict_with_fastapi():
    """Streamlit is an OPTIONAL extra, so skip when absent.

    Streamlit <= 1.50 is tornado-based and declares no starlette dependency at all,
    which is why pyproject pins `streamlit>=1.38,<1.51`. Newer releases moved to
    starlette and demand a version FastAPI 0.111.1 rejects. If you raise that bound,
    this test tells you immediately whether the two can still coexist.
    """
    streamlit = _installed("streamlit")
    if streamlit is None:
        pytest.skip("streamlit not installed (optional [ui] extra)")

    starlette = _installed("starlette")
    conflicts = []
    for req in _requirements("streamlit", "starlette"):
        if starlette and not req.specifier.contains(Version(starlette), prereleases=True):
            conflicts.append(f"streamlit needs starlette '{req.specifier}'")
    for req in _requirements("fastapi", "starlette"):
        if starlette and not req.specifier.contains(Version(starlette), prereleases=True):
            conflicts.append(f"fastapi needs starlette '{req.specifier}'")

    assert not conflicts, (
        f"installed starlette {starlette} cannot satisfy both fastapi and "
        f"streamlit: {'; '.join(conflicts)}. The demo UI must not break the API — "
        f"pin streamlit below the version that switched to starlette.")


def test_the_api_still_imports_with_the_current_environment():
    """The end-to-end consequence, asserted directly.

    A version conflict manifests as an ImportError/TypeError deep inside starlette
    routing, so importing the app is the most faithful check that the environment is
    actually usable — and it is the thing that silently regressed last time.
    """
    from pa_system.api.main import create_app
    from pa_system.core.llm import get_llm_provider

    app = create_app(llm=get_llm_provider("none"))
    routes = {getattr(r, "path", None) for r in app.routes}
    for path in ("/health", "/cases", "/cases/{case_id}", "/authorize"):
        assert path in routes, f"missing API route {path}"


def test_streamlit_app_file_exists_and_is_syntactically_valid():
    """Streamlit scripts cannot be imported under pytest (they need a script-run
    context), so compile it instead — that catches syntax errors without executing
    any `st.*` call."""
    import py_compile
    from pathlib import Path

    if _installed("streamlit") is None:
        pytest.skip("streamlit not installed (optional [ui] extra)")

    app = Path(__file__).resolve().parents[1] / "ui" / "app.py"
    assert app.exists(), "ui/app.py is missing"
    py_compile.compile(str(app), doraise=True)
