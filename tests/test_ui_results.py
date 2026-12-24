"""Offline checks for per-conversation browsing and HTML isolation."""

from html.parser import HTMLParser

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from ui import results


def test_results_tied_to_turn_and_final_answer(tmp_path):
    history = [
        {
            "query": "First",
            "artifacts": ["a/output.xyz", "run.log", "a/output.csv"],
            "log_dir": str(tmp_path),
            "answer": "```python\npass\n```",
        },
        {
            "query": "Second",
            "artifacts": ["b/output.xyz", "b/plot.HTM"],
            "answer": "```HTML\r\n<b>yes</b>\r\n```\n\n```html\n<script>1</script>\n```",
        },
    ]
    items = results.collect_results(history, lambda entry: entry["answer"])
    assert [r.turn for r in items] == [2, 2, 2, 2, 1, 1]
    assert [r.kind for r in items] == [
        "Structure",
        "Web page",
        "Web page",
        "Web page",
        "Structure",
        "Table",
    ]
    assert items[2].read().strip() == b"<b>yes</b>"
    assert items[-1].directory == str(tmp_path)
    assert items[-1].query == "First"


def test_only_regular_files_below_session_root(tmp_path, monkeypatch):
    root = tmp_path / "session"
    root.mkdir()
    outside = tmp_path / "outside.html"
    outside.write_text("private")
    (root / "inside.html").write_text("ok")

    def read(name):
        return results.Result(1, "query", name, str(root)).read()

    assert read("inside.html") == b"ok"
    for name in ("../outside.html", str(outside), ".", "missing.html"):
        with pytest.raises(FileNotFoundError):
            read(name)
    monkeypatch.setattr(results, "MAX_BYTES", 1)
    with pytest.raises(ValueError):
        read("inside.html")
    with pytest.raises(ValueError):
        results.Result(1, "", "inline.html", source="ok").read()


def test_symlink_outside_session(tmp_path):
    root = tmp_path / "session"
    root.mkdir()
    outside = tmp_path / "outside.csv"
    outside.write_text("private")
    try:
        (root / "link.csv").symlink_to(outside)
    except OSError:
        pytest.skip("Symlinks are unavailable")
    with pytest.raises(FileNotFoundError):
        results.Result(1, "", "link.csv", str(root)).read()


def test_page_is_an_escaped_child_document():
    tags = []

    class Parser(HTMLParser):
        def handle_starttag(self, tag, attrs):
            tags.append((tag, dict(attrs)))

    content = '"></iframe><script>document.title="sample"</script>&amp;'
    Parser().feed(results.page_frame(content))
    assert [name for name, _ in tags] == ["style", "iframe"]
    attrs = tags[-1][1]
    assert attrs["sandbox"] == "allow-scripts"
    assert attrs["referrerpolicy"] == "no-referrer"
    doc = attrs["srcdoc"]
    assert doc.endswith(content)
    assert doc.index("default-src 'none'") < doc.index(content)
    assert "base-uri 'none'" in doc and "frame-src 'none'" in doc


def test_compare_and_explicit_preview():
    def demo():
        from ui.results import Result, render_results

        render_results(
            [
                Result(1, "Chart", "a.csv", source="Step,Energy\n1,2\n2,3"),
                Result(1, "Page", "a.html", source="<p>hello</p>"),
            ]
        )

    app = AppTest.from_function(demo, default_timeout=30).run()
    assert not app.exception
    assert len(app.dataframe) == 1
    app.toggle[0].set_value(True).run()
    assert not app.exception
    assert not app.get("iframe")
    app.toggle[1].set_value(True).run()
    assert not app.exception
    assert len(app.get("iframe")) == 1
    app.multiselect[0].select("Table").run()
    assert not app.exception
    assert not app.get("iframe")


def test_trajectory_step_updates_energy(tmp_path, monkeypatch):
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io.trajectory import Trajectory

    with Trajectory(str(tmp_path / "steps.traj"), "w") as trajectory:
        atoms = Atoms("H")
        for energy in [1.0, 2.0]:
            atoms.calc = SinglePointCalculator(atoms, energy=energy)
            trajectory.write(atoms)
    monkeypatch.setattr(results, "display_molecular_structure", lambda *a, **kw: True)

    def demo(directory):
        from ui.results import Result, render_results

        render_results([Result(1, "Trajectory", "steps.traj", directory)])

    app = AppTest.from_function(demo, args=(str(tmp_path),), default_timeout=30).run()
    assert not app.exception
    assert float(app.metric[0].value) == 1.0
    app.slider[0].set_value(2).run()
    assert float(app.metric[0].value) == 2.0


def test_agent_state_files_are_not_results(tmp_path):
    history = [
        {
            "query": "q",
            "artifacts": ["state_thread_1.json", "sub/state_2.json", "output.json"],
            "log_dir": str(tmp_path),
        }
    ]
    items = results.collect_results(history, lambda entry: "")
    assert [r.name for r in items] == ["output.json"]


def test_structure_keeps_every_frame_and_the_cell():
    import io

    from ase.build import bulk
    from ase.io import write

    cell = bulk("Cu", cubic=True)
    buffer = io.StringIO()
    write(buffer, [cell, cell * (2, 1, 1)], format="extxyz")
    frames = results.read_structure(buffer.getvalue().encode())
    assert [len(a) for a in frames] == [4, 8]
    assert frames[0].cell.lengths().tolist() == pytest.approx([3.61] * 3)
    plain = results.read_structure(b"1\nfree = text \"here\nH 0 0 0\n")
    assert len(plain) == 1 and not plain[0].cell.rank


def test_multi_frame_structure_can_be_stepped(tmp_path, monkeypatch):
    (tmp_path / "path.xyz").write_text("1\n\nH 0 0 0\n1\n\nH 0 0 1\n")
    shown = []
    monkeypatch.setattr(
        results,
        "display_molecular_structure",
        lambda numbers, positions, **kw: shown.append(positions[0][2]),
    )

    def demo(directory):
        from ui.results import Result, render_results

        render_results([Result(1, "Path", "path.xyz", directory)])

    app = AppTest.from_function(demo, args=(str(tmp_path),), default_timeout=30).run()
    app.slider[0].set_value(2).run()
    assert not app.exception
    assert shown == [0.0, 1.0]


def test_report_outside_the_session_says_where_it_is(tmp_path):
    (tmp_path / "session").mkdir()
    report = tmp_path / "report.html"
    report.write_text("<p>ok</p>")

    def demo(path, directory):
        from ui._pages.main_interface import _render_html_report

        _render_html_report(1, path, [], {"log_dir": directory})

    app = AppTest.from_function(
        demo, args=(str(report), str(tmp_path / "session")), default_timeout=60
    ).run()
    assert not app.exception
    assert "outside" in app.warning[0].value and str(report) in app.warning[0].value
