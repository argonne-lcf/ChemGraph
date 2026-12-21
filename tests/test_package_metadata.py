"""Tests for ChemGraph package metadata."""

import re
import io
import runpy
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import chemgraph
import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _exact_pins(requirements: list[str]) -> dict[str, str]:
    """Return normalized names and versions for exact package pins."""
    pins = {}
    for requirement in requirements:
        requirement = requirement.strip()
        if requirement == "pip:" or requirement.startswith("-r "):
            continue  # Environment structure and supplemental requirements.
        # Conda's name=version syntax; parse Python requirements with packaging.
        requirement = re.sub(r"^([A-Za-z0-9_.-]+)=(?!=)", r"\1==", requirement)
        parsed = Requirement(requirement)
        for specifier in parsed.specifier:
            if specifier.operator != "==" or "*" in specifier.version:
                continue
            name = canonicalize_name(parsed.name)
            assert name not in pins or pins[name] == specifier.version, (
                f"Conflicting exact pins for {name}: {pins[name]} and {specifier.version}"
            )
            pins[name] = specifier.version
    return pins


def _load_toml(path: Path) -> dict[str, Any]:
    """Load TOML data for tests.

    Parameters
    ----------
    path : pathlib.Path
        TOML file to read.

    Returns
    -------
    dict[str, Any]
        Parsed TOML data.
    """
    text = path.read_text(encoding="utf-8")
    try:
        import tomllib

        return tomllib.loads(text)
    except ModuleNotFoundError:
        import toml

        return toml.loads(text)


def test_version_matches_project_metadata() -> None:
    """ChemGraph version should match the project metadata version."""
    pyproject = _REPO_ROOT / "pyproject.toml"
    project_version = _load_toml(pyproject)["project"]["version"]

    assert chemgraph.__version__ == project_version


def test_pyproject_version_fallback_matches_project_metadata() -> None:
    """Source-checkout fallback should read the version from pyproject.toml."""
    pyproject = _REPO_ROOT / "pyproject.toml"
    project_version = _load_toml(pyproject)["project"]["version"]

    assert chemgraph._version_from_pyproject() == project_version


def test_conda_environment_covers_exact_project_pins() -> None:
    """Conda installs should retain every exact core dependency pin."""
    project = _load_toml(_REPO_ROOT / "pyproject.toml")["project"]
    project_pins = _exact_pins(project["dependencies"])
    assert project_pins, "Expected exact project pins to compare with conda"

    environment_text = (_REPO_ROOT / "environment.yml").read_text(encoding="utf-8")
    environment_specs = re.findall(
        r"^\s*-\s+(.+?)\s*$", environment_text, flags=re.MULTILINE
    )
    environment_pins = _exact_pins(environment_specs)

    mismatches = {
        name: {"project": version, "environment": environment_pins.get(name)}
        for name, version in project_pins.items()
        if environment_pins.get(name) != version
    }
    assert not mismatches

    assert "-r requirements/mace-polar.txt" in environment_specs


def test_exact_pin_parser_handles_extras_markers_and_conda():
    assert _exact_pins([
        'Some_Package[extra]==1.2; python_version >= "3.11"',
        "other=2.0", "unpinned>=1", "wildcard==1.*", "pip:", "-r addons.txt",
    ]) == {"some-package": "1.2", "other": "2.0"}


def test_exact_pin_parser_rejects_conflicting_duplicates():
    with pytest.raises(AssertionError, match="Conflicting exact pins"):
        _exact_pins(["Some_Package==1", "some-package==2"])


def test_calculator_pin_matches_all_installation_surfaces() -> None:
    """Conda and container installs should use the calculator-extra TBLite pin."""
    metadata = _load_toml(_REPO_ROOT / "pyproject.toml")["project"]
    calculator_pins = _exact_pins(metadata["optional-dependencies"]["calculators"])
    tblite_version = calculator_pins["tblite"]

    environment_text = (_REPO_ROOT / "environment.yml").read_text(encoding="utf-8")
    environment_specs = re.findall(
        r"^\s*-\s+(.+?)\s*$", environment_text, flags=re.MULTILINE
    )
    assert _exact_pins(environment_specs)["tblite"] == tblite_version

    for filename in ("Dockerfile", "Dockerfile.arm"):
        dockerfile = (_REPO_ROOT / filename).read_text(encoding="utf-8")
        assert f'"tblite=={tblite_version}"' in dockerfile
        assert "python -m pip check" in dockerfile
        assert "-r requirements/mace-polar.txt" in dockerfile
        # conda in the miniconda base image requires ruamel.yaml<0.19; an
        # unbounded ruamel.yaml from monty/pymatgen makes `pip check` fail.
        assert '"ruamel.yaml<0.19"' in dockerfile
        # rdkit's reportlab>=5.1.2 needs pillow>=13; streamlit 1.54 needs pillow<13.
        assert '"reportlab<5.1.2"' in dockerfile


def test_published_dependencies_have_no_direct_urls():
    project = _load_toml(_REPO_ROOT / "pyproject.toml")["project"]
    groups = [project["dependencies"], *project["optional-dependencies"].values()]
    assert all(Requirement(dep).url is None for group in groups for dep in group)


def test_supplemental_dependency_pins():
    expected = {
        "mace-polar.txt": [
            "graph-longrange @ git+https://github.com/WillBaldwin0/graph_electrostatics.git@v0.4.0",
        ],
        "ocsr-models.txt": [
            "glyph @ git+https://github.com/EdisonScientific/glyph@0bf782f863d26b041ace157668928ef07c38b972",
            "MolNexTR @ git+https://github.com/reowszer/MolNexTR@f450b9661557b1f91ae36f59dd1fadfbcb3a0967",
            "MolScribe @ git+https://github.com/reowszer/MolScribe@b03b30fbac9a78434116e626ebef6c7b7bdcdb6e",
        ],
    }
    for filename, pins in expected.items():
        lines = (_REPO_ROOT / "requirements" / filename).read_text().splitlines()
        assert [line for line in lines if line and not line.startswith("#")] == pins


@pytest.mark.parametrize("kind", ["whl", "tar.gz"])
@pytest.mark.parametrize("requirement", [
    "numpy>=2", "engine @ https://example.org/engine.whl",
    'engine @ git+https://example.org/engine.git@v1 ; extra == "optional"',
])
def test_built_metadata_rejects_urls_including_extras(tmp_path, kind, requirement):
    check = runpy.run_path(str(_REPO_ROOT / "scripts/check_distribution_metadata.py"))[
        "check_distribution"
    ]
    path = tmp_path / f"chemgraph-0.6.0.{kind}"
    metadata = f"Metadata-Version: 2.4\nRequires-Dist: {requirement}\n".encode()
    if kind == "whl":
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("chemgraph-0.6.0.dist-info/METADATA", metadata)
            for asset in ("simulation.input", "H2O.def", "force_field.def", "force_field_mixing_rules.def", "pseudo_atoms.def"):
                archive.writestr(f"chemgraph/tools/files/template_graspa_sycl/{asset}", b"fixture")
    else:
        with tarfile.open(path, "w:gz") as archive:
            for name, data in {
                "PKG-INFO": metadata, "requirements/mace-polar.txt": b"",
                "requirements/ocsr-models.txt": b"",
                **{f"src/chemgraph/tools/files/template_graspa_sycl/{asset}": b"fixture"
                   for asset in ("simulation.input", "H2O.def", "force_field.def", "force_field_mixing_rules.def", "pseudo_atoms.def")},
            }.items():
                member = tarfile.TarInfo(f"chemgraph-0.6.0/{name}")
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
    if Requirement(requirement).url:
        with pytest.raises(ValueError, match="direct-URL dependency"):
            check(path)
    else:
        check(path)


def test_distribution_rejects_missing_graspa_assets(tmp_path):
    check = runpy.run_path(str(_REPO_ROOT / "scripts/check_distribution_metadata.py"))["check_distribution"]
    path = tmp_path / "incomplete.whl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("chemgraph.dist-info/METADATA", "Metadata-Version: 2.4\n")
    with pytest.raises(ValueError, match="missing gRASPA asset"):
        check(path)


def test_python_version_classifiers_match_support_matrix():
    """shields.io's pyversions badge reads these; keep them truthful."""
    project = _load_toml(_REPO_ROOT / "pyproject.toml")["project"]
    classifiers = project["classifiers"]
    declared = {
        c.rsplit(" :: ", 1)[1]
        for c in classifiers
        if c.startswith("Programming Language :: Python :: 3.")
    }
    assert declared, "Expected Programming Language :: Python :: 3.X classifiers"
    assert "Programming Language :: Python :: 3 :: Only" in classifiers

    floor = project["requires-python"].removeprefix(">=")
    assert min(declared, key=lambda v: tuple(map(int, v.split(".")))) == floor

    workflow = (_REPO_ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8")
    tested = set(re.findall(r'python-version: \[([^\]]+)\]', workflow)[0].replace('"', "").replace(" ", "").split(","))
    assert declared == tested

    assert project["license"] == "Apache-2.0"
    assert not any(c.startswith("License ::") for c in classifiers), (
        "PEP 639: use the license expression, not License classifiers"
    )
