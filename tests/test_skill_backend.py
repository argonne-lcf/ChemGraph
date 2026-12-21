"""Packaged skill protocol and broken-distribution regressions."""

import asyncio
from importlib import resources

import pytest
from deepagents.backends import FilesystemBackend

from chemgraph.skills.backend import BundledSkillsBackend
from chemgraph.skills.runtime import prepare_skill_backend


def _bundled_files(skill=None, suffix=""):
    """Paths of packaged skill files, so expectations track the bundled tree."""
    root = resources.files("chemgraph.skills")
    found = []

    def walk(node, prefix):
        for child in node.iterdir():
            path = f"{prefix}/{child.name}"
            if child.is_dir():
                walk(child, path)
            elif child.name.endswith(suffix):
                found.append(path)

    for entry in root.iterdir():
        if entry.is_dir() and entry.joinpath("SKILL.md").is_file():
            if skill is None or entry.name == skill:
                walk(entry, f"/{entry.name}")
    return sorted(found)


@pytest.mark.parametrize("pattern,path,expected", [
    ("SKILL.md", "/", [p for p in _bundled_files() if p.count("/") == 2
                       and p.endswith("/SKILL.md")]),
    ("**/SKILL.md", "/chemgraph/", ["/chemgraph/SKILL.md"]),
    ("*.py", "/chemgraph/", ["/chemgraph/assets/calculate.py"]),
    ("**/*.py", "/iri-hpc/", _bundled_files("iri-hpc", ".py")),
    ("{calculate,iri_submit}.py", "/", [
        "/chemgraph/assets/calculate.py", "/iri-hpc/scripts/iri_submit.py",
    ]),
    ("/SKILL.md", "/chemgraph/", ["/chemgraph/SKILL.md"]),
    ("absent*", "/", []),
])
def test_bundled_glob_and_grep_filters(pattern, path, expected):
    backend = BundledSkillsBackend()
    for operation, args, kwargs in (
        ("glob", (pattern, path), {}),
        ("grep", (".", path), {"glob": pattern}),
    ):
        result = getattr(backend, operation)(*args, **kwargs)
        assert not result.error
        assert sorted({entry["path"] for entry in result.matches}) == expected


def test_grep_leading_slash_anchors_filter_to_search_root():
    backend = BundledSkillsBackend()
    result = backend.grep(".", "/", glob="/SKILL.md")
    # Unlike recursive glob(), a slash anchors grep's include filter.
    assert not result.error and result.matches == []


_ROUTED_SKILLS = [
    "/chemgraph-skills/chemgraph/SKILL.md",
    "/chemgraph-skills/globus-transfer/SKILL.md",
    "/chemgraph-skills/iri-hpc/SKILL.md",
    "/chemgraph-skills/pbs-hpc/SKILL.md",
]


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("pattern,path,glob_expected,grep_expected", [
    ("SKILL.md", "/", _ROUTED_SKILLS, _ROUTED_SKILLS),
    ("SKILL.md", "/chemgraph-skills/chemgraph/",
     ["/chemgraph-skills/chemgraph/SKILL.md"], ["/chemgraph-skills/chemgraph/SKILL.md"]),
    ("/SKILL.md", "/", [], []),
    ("/chemgraph-skills/**/SKILL.md", "/", _ROUTED_SKILLS, []),
    ("/SKILL.md", "/chemgraph-skills/", _ROUTED_SKILLS, []),
])
def test_composite_skill_searches(
    tmp_path, asynchronous, pattern, path, glob_expected, grep_expected,
):
    backend, _, _ = prepare_skill_backend(
        FilesystemBackend(root_dir=tmp_path, virtual_mode=True), (),
        discover_skills=False,
    )
    for operation, args, kwargs, expected in (
        ("glob", (pattern, path), {}, glob_expected),
        ("grep", (".", path), {"glob": pattern}, grep_expected),
    ):
        result = (
            asyncio.run(getattr(backend, "a" + operation)(*args, **kwargs))
            if asynchronous else getattr(backend, operation)(*args, **kwargs)
        )
        assert not result.error
        assert sorted({entry["path"] for entry in result.matches}) == expected


@pytest.mark.parametrize("asynchronous", [False, True])
def test_bundled_file_protocol(asynchronous):
    backend = BundledSkillsBackend()

    def call(name, *args, **kwargs):
        if asynchronous:
            return asyncio.run(getattr(backend, "a" + name)(*args, **kwargs))
        return getattr(backend, name)(*args, **kwargs)

    assert {entry["path"] for entry in call("ls", "/").entries} == {
        "/chemgraph/",
        "/gaussian/",
        "/globus-transfer/",
        "/iri-hpc/",
        "/pbs-hpc/",
    }
    assert len(call("glob", "**/SKILL.md").matches) == 5
    assert call("read", "/gaussian/SKILL.md").error is None
    assert call("read", "/gaussian/references/optimization.md").error is None
    assert call("read", "/gaussian/references/troubleshooting.md").error is None
    assert call("read", "/gaussian/assets/optimization.gjf.template").error is None
    assert len(call("glob", "SKILL.md", "/chemgraph/").matches) == 1
    assert "Use ChemGraph" in call("read", "/chemgraph/SKILL.md").file_data["content"]
    assert call("grep", "PBS", "/pbs-hpc/", max_count=1).matches
    downloaded = call(
        "download_files", ["/chemgraph/SKILL.md", "/absent", "/../secret"]
    )
    assert downloaded[0].content.splitlines()[:2] == [b"---", b"name: chemgraph"]
    assert downloaded[1].error == "file_not_found"
    assert downloaded[2].error == "invalid_path"
    assert call("read", "/../secret").error
    assert call("ls", "/missing").error
    original = downloaded[0].content
    assert call("write", "/chemgraph/SKILL.md", "changed").error
    assert call("edit", "/chemgraph/SKILL.md", "chemgraph", "changed").error
    assert call("delete", "/chemgraph/").error
    assert call("upload_files", [("/chemgraph/SKILL.md", b"changed")])[0].error
    assert call("download_files", ["/chemgraph/SKILL.md"])[0].content == original


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_bundled_download_preserves_line_endings(monkeypatch, tmp_path, newline):
    contents = {}
    for name in ("chemgraph", "pbs-hpc"):
        content = (
            f"---\nname: {name}\ndescription: Test skill\n---\n# Instructions\n"
        ).replace("\n", newline).encode("utf-8")
        directory = tmp_path / name
        directory.mkdir()
        (directory / "SKILL.md").write_bytes(content)
        contents[f"/{name}/SKILL.md"] = content
    monkeypatch.setattr("chemgraph.skills.backend.resources.files", lambda _: tmp_path)

    backend = BundledSkillsBackend()
    for path, content in contents.items():
        assert "# Instructions" in backend.read(path).file_data["content"]
        assert backend.download_files([path])[0].content == content


@pytest.mark.parametrize("damage", ["missing", "malformed"])
def test_invalid_bundled_distribution_fails(monkeypatch, tmp_path, damage):
    (tmp_path / "chemgraph").mkdir()
    (tmp_path / "chemgraph/SKILL.md").write_text(
        "---\nname: chemgraph\ndescription: Test skill\n---\nBody\n"
    )
    if damage == "malformed":
        (tmp_path / "pbs-hpc").mkdir()
        (tmp_path / "pbs-hpc/SKILL.md").write_text("no frontmatter")
    monkeypatch.setattr("chemgraph.skills.backend.resources.files", lambda _: tmp_path)
    with pytest.raises(ValueError, match="bundled skill"):
        BundledSkillsBackend()
