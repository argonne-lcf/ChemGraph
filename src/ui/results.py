"""Browse outputs from this conversation without scanning unrelated runs."""

from __future__ import annotations

import hashlib
import html
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import streamlit as st

from ui.message_utils import strip_viewer_from_report_html
from ui.visualization import display_molecular_structure

MAX_BYTES = 8 * 1024 * 1024
KINDS = {
    ".traj": "Trajectory",
    ".html": "Web page",
    ".htm": "Web page",
    ".csv": "Table",
    ".json": "JSON",
    ".xyz": "Structure",
    ".png": "Image",
    ".jpg": "Image",
    ".jpeg": "Image",
    ".webp": "Image",
}
_HTML = re.compile(r"^```html[ \t]*\r?\n(.*?)^```[ \t]*\r?$", re.M | re.S | re.I)
# Agent bookkeeping written into the same log directory every turn.
_INTERNAL = re.compile(r"state_.*\.json|ui_artifacts\.json", re.I)


@dataclass(frozen=True)
class Result:
    turn: int
    query: str
    name: str
    directory: str | None = None
    source: str | None = None

    @property
    def kind(self):
        return KINDS[Path(self.name).suffix.lower()]

    @property
    def label(self):
        return f"Turn {self.turn}  ·  {self.kind}  ·  {self.name}"

    def read(self) -> bytes:
        if self.source is not None:
            data = self.source.encode()
        else:
            if not self.directory:
                raise FileNotFoundError
            root = Path(self.directory).resolve()
            path = (root / self.name).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise FileNotFoundError
            with path.open("rb") as file:
                data = file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ValueError("Preview limited to 8 MiB per result.")
        return data


def collect_results(history, final_answer):
    """Newest turns first. Only explicit HTML fences in the final reply are pages."""
    items = []
    for turn in range(len(history), 0, -1):
        entry = history[turn - 1]
        query = entry.get("query", "")
        for name in entry.get("artifacts") or []:
            if (
                isinstance(name, str)
                and not Path(name).is_absolute()
                and Path(name).suffix.lower() in KINDS
                and not _INTERNAL.fullmatch(Path(name).name)
            ):
                items.append(Result(turn, query, name, entry.get("log_dir")))
        for i, page in enumerate(_HTML.findall(final_answer(entry)), 1):
            items.append(Result(turn, query, f"Response {i}.html", source=page))
    return items


def page_frame(source: str) -> str:
    """Keep agent markup inside an opaque-origin child of Streamlit's component."""
    policy = (
        "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
        "img-src data: blob:; font-src data:; media-src data: blob:; "
        "base-uri 'none'; form-action 'none'; frame-src 'none'; worker-src 'none'"
    )
    document = (
        '<!doctype html><meta charset="utf-8">'
        f'<meta http-equiv="Content-Security-Policy" content="{policy}">'
        '<meta name="referrer" content="no-referrer">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<style>body{overflow-wrap:anywhere}img,video,canvas,svg{max-width:100%}</style>'
        + source
    )
    return (
        '<style>body{margin:0;background:white}</style>'
        '<iframe title="Agent web page" sandbox="allow-scripts" referrerpolicy="no-referrer" '
        'style="display:block;border:0;width:100%;height:100vh" '
        f'srcdoc="{html.escape(document, quote=True)}"></iframe>'
    )


def read_structure(data: bytes):
    """Return every frame of an XYZ file, keeping the cell of extended XYZ."""
    from ase.io import read

    text = data.decode("utf-8-sig")
    try:
        return read(io.StringIO(text), format="extxyz", index=":")
    except Exception:  # Comment lines that only look like extended XYZ.
        return read(io.StringIO(text), format="xyz", index=":")


def _page(data, key):
    source = data.decode("utf-8-sig")
    with st.expander("HTML source"):
        st.code(source, language="html", height=280)
    st.caption(
        "Only run pages you trust. Inline JavaScript runs inside a sandboxed frame."
    )
    if st.toggle("Run interactive page", key=key):
        tall = st.toggle("Tall view", key=f"{key}_tall")
        # Built-in reports use a remote NGL viewer. Chat renders that structure
        # separately, so keep the report controls without the empty viewer.
        if 'const stage = new NGL.Stage("viewer"' in source:
            source = strip_viewer_from_report_html(source)
        st.components.v1.html(page_frame(source), height=840 if tall else 480)


def _table(data, key):
    frame = pd.read_csv(io.BytesIO(data), nrows=10001)
    if len(frame) > 10000:
        st.caption("Showing the first 10,000 rows. Download for the full table.")
        frame = frame.iloc[:10000]
    numeric = frame.select_dtypes(include="number").columns.tolist()
    if numeric:
        x_col, y_col = st.columns(2)
        x = x_col.selectbox(
            "X axis",
            [None, *numeric],
            index=int(len(numeric) > 1),
            format_func=lambda v: v or "Row",
            key=f"{key}_x",
        )
        y = y_col.selectbox(
            "Y axis", numeric, index=int(len(numeric) > 1), key=f"{key}_y"
        )
        # Separate columns also allow plotting a variable against itself.
        plot = pd.DataFrame(
            {"x": frame.index if x is None else frame[x], "y": frame[y]}
        )
        st.scatter_chart(plot, x="x", y="y", x_label=x or "Row", y_label=y, height=250)
    st.dataframe(frame, hide_index=True, height="auto")


def _panel(items, slot, default):
    with st.container(border=True):
        item = st.selectbox(
            "Result" if not slot else "Compare with",
            items,
            index=default,
            format_func=lambda r: r.label,
            key=f"result_{slot}",
        )
        st.text(item.query[:220] + ("…" if len(item.query) > 220 else ""))
        try:
            data = item.read()
            # Never carry permission to run scripts over to a different document.
            digest = hashlib.sha256(data).hexdigest()
            key = f"preview_{slot}_{item.turn}_{item.name}_{digest}"
            st.download_button(
                "Download",
                data,
                file_name=Path(item.name).name,
                key=f"{key}_download",
                on_click="ignore",
                icon=":material/download:",
            )
            if item.kind == "Web page":
                _page(data, key)
            elif item.kind == "Table":
                _table(data, key)
            elif item.kind == "JSON":
                st.json(json.loads(data), expanded=1)
            elif item.kind == "Trajectory":
                from ase.io.trajectory import Trajectory

                with Trajectory(io.BytesIO(data)) as trajectory:
                    if not len(trajectory):
                        raise ValueError("Empty trajectory")
                    step = 0
                    if len(trajectory) > 1:
                        step = st.slider("Frame", 1, len(trajectory), key=key) - 1
                    atoms = trajectory[step]
                    energy = getattr(atoms.calc, "results", {}).get("energy")
                    if energy is not None:
                        st.metric("Energy (eV)", f"{energy:.6f}")
                    display_molecular_structure(
                        atoms.numbers.tolist(),
                        atoms.positions.tolist(),
                        title=f"Frame {step + 1} · Panel {'AB'[slot]}",
                    )
            elif item.kind == "Structure":
                frames = read_structure(data)
                if not frames:
                    raise ValueError("Empty structure")
                step = 0
                if len(frames) > 1:
                    step = st.slider("Frame", 1, len(frames), key=key) - 1
                atoms = frames[step]
                if atoms.cell.rank:
                    lengths = ", ".join(f"{v:.3f}" for v in atoms.cell.lengths())
                    angles = ", ".join(f"{v:.1f}" for v in atoms.cell.angles())
                    st.caption(f"Cell: {lengths} \u00c5; {angles}\u00b0")
                display_molecular_structure(
                    atoms.numbers.tolist(),
                    atoms.positions.tolist(),
                    title=f"Structure {'AB'[slot]} \u00b7 Turn {item.turn}",
                )
            else:
                st.image(data, width="stretch")
        except (OSError, RuntimeError):
            st.warning("This file is unavailable in the session directory.")
        except (
            ValueError,
            IndexError,
            RecursionError,
            StopIteration,
            KeyError,
            TypeError,
        ):
            st.warning(
                "Could not preview this output. Check its format and the 8 MiB limit."
            )


@st.fragment
def render_results(items):
    # Keep this summary on one row even on phones. Only counts enter the markup.
    turns = len({r.turn for r in items})
    pages = sum(r.kind == "Web page" for r in items)
    st.html(f"""
    <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px;
        border-radius:12px;padding:14px 18px;background:linear-gradient(110deg,#123747,#006e69);
        color:white;font-size:14px;line-height:1.35">
        <div><strong style="font-size:24px">{turns}</strong><br>Chat turns</div>
        <div><strong style="font-size:24px">{len(items)}</strong><br>Outputs</div>
        <div><strong style="font-size:24px">{pages}</strong><br>Web pages</div>
    </div>
    """)
    filters, controls = st.columns([3, 1], vertical_alignment="bottom")
    kinds = filters.multiselect(
        "Filter by type",
        sorted({i.kind for i in items}),
        placeholder="All result types",
    )
    choices = [i for i in items if not kinds or i.kind in kinds]
    compare = controls.toggle("Compare", disabled=len(choices) < 2)
    if not choices:
        st.info("Clear the filters to see results.")
    elif compare and len(choices) >= 2:
        left, right = st.columns(2)
        with left:
            _panel(choices, 0, 0)
        with right:
            _panel(choices, 1, 1)
    else:
        _panel(choices, 0, 0)
