import sys
import pytest
import warnings
import logging
from ase import Atoms

# Configure pytest-asyncio
#pytest_plugins = ("pytest_asyncio",)

# The optional Academy wrapper tests use pytest.importorskip("academy").


@pytest.fixture(autouse=True)
def isolate_cli_logging():
    """CLI configuration must not disable caplog in subsequent tests."""
    package = logging.getLogger("chemgraph")
    level, propagate, handlers = package.level, package.propagate, list(package.handlers)
    yield
    for handler in package.handlers:
        if handler not in handlers:
            handler.close()
    package.handlers[:] = handlers
    package.setLevel(level)
    package.propagate = propagate


@pytest.fixture(autouse=True)
def _no_live_codex_sdk_in_ui_tests(request, monkeypatch):
    """UI tests must never reach a real Codex runtime or account.

    With ``openai-codex`` installed, anything that is not explicitly faked
    (login status, model catalog, logout, device login) would otherwise
    launch the bundled runtime and read the developer's own account.  Tests
    that exercise the SDK path install their fake ``_load_codex_sdk`` with
    ``monkeypatch``, which overrides this guard.
    """
    if not request.node.path.name.startswith("test_ui_"):
        yield
        return
    from chemgraph.models import codex as codex_model

    def _blocked():
        raise ImportError("The Codex SDK is disabled in UI tests; fake it explicitly.")

    monkeypatch.setattr(codex_model, "_load_codex_sdk", _blocked)
    yield


@pytest.fixture(autouse=True)
def _no_live_cli_preflight(monkeypatch):
    """Readiness tests must explicitly fake probes, never inspect real accounts."""
    from chemgraph.cli import preflight

    def blocked(*args, **kwargs):
        raise RuntimeError("External readiness probes are disabled in tests")

    monkeypatch.setattr(preflight, "_run", blocked)


@pytest.fixture(autouse=True)
def setup_test_env():
    """Setup any test environment variables or configurations needed"""
    # Filter numpy deprecation warnings
    warnings.filterwarnings(
        "ignore",
        message="In future, it will be an error for 'np.bool_' scalars to be interpreted as an index",
        category=DeprecationWarning,
    )
    pass


@pytest.fixture
def simple_h2_molecule():
    """Fixture providing a simple H2 molecule for testing"""
    return Atoms("H2", positions=[[0, 0, 0], [0, 0, 1]])

def pytest_addoption(parser):
    parser.addoption(
        "--run-llm", action="store_true", default=False, help="run tests that call LLM APIs"
    )
    parser.addoption(
        "--run-globus-compute", action="store_true", default=False,
        help="run tests that require a live Globus Compute endpoint"
    )
    parser.addoption(
        "--run-ensemble-launcher", action="store_true", default=False,
        help="run tests that require a live EnsembleLauncher deployment"
    )

def pytest_collection_modifyitems(config, items):
    skip_llm = None
    if not config.getoption("--run-llm"):
        skip_llm = pytest.mark.skip(reason="need --run-llm option to run")

    skip_globus = None
    if not config.getoption("--run-globus-compute"):
        skip_globus = pytest.mark.skip(reason="need --run-globus-compute option to run")

    skip_el = None
    if not config.getoption("--run-ensemble-launcher"):
        skip_el = pytest.mark.skip(reason="need --run-ensemble-launcher option to run")

    for item in items:
        if skip_llm and "llm" in item.keywords:
            item.add_marker(skip_llm)
        if skip_globus and "globus_compute" in item.keywords:
            item.add_marker(skip_globus)
        if skip_el and "ensemble_launcher" in item.keywords:
            item.add_marker(skip_el)


def cli_file_path(workspace, name):
    """Return the file-tool path of *name* in a CLI workspace (virtual on Windows)."""
    import os
    from pathlib import Path

    if os.name == "nt":
        return f"/workspace/{name}"
    return f"{Path(workspace).resolve().as_posix()}/{name}"


@pytest.fixture(autouse=True)
def restore_main_module():
    """Undo Streamlit's AppTest, which leaves its script as ``__main__``.

    Spawned processes import that module, so web workers started by later
    tests would run the script and stop.
    """
    main = sys.modules["__main__"]
    yield
    sys.modules["__main__"] = main
