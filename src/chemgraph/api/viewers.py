"""Turn result files into data the browser can draw."""

from __future__ import annotations

import csv
import re
from pathlib import Path

MAX_PAGE_BYTES = 32 * 1024 * 1024
MAX_FRAMES = 300
MAX_COORDINATES = 1_500_000
STRUCTURES = {".xyz", ".extxyz", ".pdb", ".cif", ".traj", ".vasp"}
# Shown inline; everything else is downloaded.
INLINE = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
}


def is_structure(name: str) -> bool:
    path = Path(name)
    return path.suffix.lower() in STRUCTURES or path.name.upper() in {
        "POSCAR",
        "CONTCAR",
    }


def _sample(total: int, limit: int) -> list[int]:
    """Evenly spaced indices that keep the first and last frame."""
    if total <= limit:
        return list(range(total))
    step = (total - 1) / (limit - 1)
    return sorted({round(i * step) for i in range(limit)})


def read_atoms(path: Path, limit: int = MAX_FRAMES):
    """Return ``(total, [(index, atoms), ...])`` without loading long runs whole."""
    from ase.io import iread, read
    from ase.io.trajectory import Trajectory

    suffix = path.suffix.lower()
    if suffix == ".traj":
        with Trajectory(str(path)) as trajectory:
            total = len(trajectory)
            return total, [(i, trajectory[i]) for i in _sample(total, limit)]
    if suffix in {".xyz", ".extxyz"}:
        for fmt in ("extxyz", "xyz"):
            try:
                total = sum(1 for _ in iread(str(path), format=fmt, index=":"))
                keep = set(_sample(total, limit))
                return total, [
                    (i, atoms)
                    for i, atoms in enumerate(iread(str(path), format=fmt, index=":"))
                    if i in keep
                ]
            except Exception:
                if fmt == "xyz":
                    raise
    fmt = {".pdb": "proteindatabank", ".cif": "cif"}.get(suffix, "vasp")
    frames = read(str(path), format=fmt, index=":")
    return len(frames), [(i, frames[i]) for i in _sample(len(frames), limit)]


def structure_data(path: Path) -> dict:
    """Frames with the cell, energies and forces that plain XYZ would drop."""
    total, records = read_atoms(path)
    if not records:
        raise ValueError("The file has no structures.")
    first = records[0][1]
    size = max(len(atoms) for _, atoms in records) * 3
    if size > MAX_COORDINATES:
        raise ValueError("The structure is too large to preview.")
    if size * len(records) > MAX_COORDINATES:
        keep = _sample(len(records), max(2, MAX_COORDINATES // size))
        records = [records[i] for i in keep]
    symbols = first.get_chemical_symbols()
    frames = []
    for index, atoms in records:
        results = getattr(atoms.calc, "results", None) or {}
        forces = results.get("forces")
        energy = results.get("energy")
        own = atoms.get_chemical_symbols()
        frames.append(
            {
                "step": index,
                "positions": [[round(float(v), 4) for v in p] for p in atoms.positions],
                "energy": None if energy is None else float(energy),
                "fmax": None
                if forces is None or not len(forces)
                else float((forces**2).sum(axis=1).max() ** 0.5),
                "cell": [[round(float(v), 5) for v in row] for row in atoms.cell]
                if atoms.cell.rank == 3
                else None,
                **({"symbols": own} if own != symbols else {}),
            }
        )
    return {
        "symbols": symbols,
        "frames": frames,
        "total_frames": total,
        "formula": first.get_chemical_formula(),
        "mass": round(float(first.get_masses().sum()), 4),
        "center_of_mass": [round(float(v), 4) for v in first.get_center_of_mass()],
        "periodic": [bool(v) for v in first.pbc],
    }


def _mode(name: str) -> int | None:
    found = re.search(r"_vib\.(\d+)\.traj$", name)
    return int(found[1]) if found else None


def _frequency(text: str) -> tuple[float | None, bool]:
    text = text.strip()
    imaginary = text.endswith(("i", "j"))
    try:
        value = float(text.rstrip("ij"))
    except ValueError:
        return None, False
    return abs(value), imaginary or value < 0


def spectra(files: list[dict], resolve) -> list[dict]:
    """Match one run's peak tables with their normal-mode trajectories.

    *files* are store records and *resolve* maps a record to its path.
    """
    names = {Path(row["name"]).name: row for row in files}
    found = []
    for name, row in names.items():
        match = re.fullmatch(r"frequencies_(.+)\.csv", name)
        if not match:
            continue
        stem = match[1]
        modes: dict[int, dict] = {}
        with resolve(row).open(encoding="utf-8", newline="") as source:
            for order, record in enumerate(csv.reader(source)):
                if len(record) < 2:
                    continue
                frequency, imaginary = _frequency(record[1])
                if frequency is None:
                    continue
                trajectory = Path(record[0].strip()).name
                mode = _mode(trajectory)
                modes[order if mode is None else mode] = {
                    "mode": order if mode is None else mode,
                    "frequency": frequency,
                    "imaginary": imaginary,
                    "intensity": None,
                    "file_id": names[trajectory]["id"] if trajectory in names else None,
                }
        peaks = names.get(f"ir_peaks_{stem}.csv")
        if peaks:
            from ui.plots import load_ir_peaks_csv

            for peak in load_ir_peaks_csv(str(resolve(peaks))) or []:
                if peak["mode"] in modes:
                    modes[peak["mode"]]["intensity"] = peak["intensity"]
        if modes:
            found.append({"name": stem, "modes": [modes[key] for key in sorted(modes)]})
    return found


# --------------------------------------------------------------------------
# Agent-written pages
# --------------------------------------------------------------------------

_LIBRARIES = (
    (re.compile(r"3dmol(?:-min)?(?:\.min)?\.js", re.I), "3Dmol-min.js"),
)
_SCRIPT = re.compile(r"(<script\b[^>]*?\bsrc\s*=\s*)([\"'])(.*?)\2", re.I | re.S)


def page_policy(origin: str, network: bool) -> str:
    """Content policy for a page the agent wrote.

    The sandbox gives the page an opaque origin, so it cannot read the app,
    its cookies or its API. Without *network* it cannot contact any host.
    """
    if network:
        sources = "https: data: blob: 'unsafe-inline' 'unsafe-eval'"
        return (
            f"sandbox allow-scripts; default-src {sources}; "
            f"script-src {sources} {origin}/vendor/; "
            "base-uri 'none'; form-action 'none'; frame-ancestors 'self'"
        )
    return (
        "sandbox allow-scripts; default-src 'none'; "
        f"script-src 'unsafe-inline' 'unsafe-eval' {origin}/vendor/; "
        "style-src 'unsafe-inline'; img-src data: blob:; font-src data:; "
        "media-src data: blob:; worker-src blob:; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'self'"
    )


def page_source(source: str, origin: str) -> tuple[str, bool]:
    """Point known libraries at bundled copies.

    Returns the page and whether it still needs files from the internet.
    """

    def local(match):
        for pattern, bundled in _LIBRARIES:
            if pattern.search(match[3]):
                return f"{match[1]}{match[2]}{origin}/vendor/{bundled}{match[2]}"
        return match[0]

    source = _SCRIPT.sub(local, source)
    remote = any(
        re.match(r"(https?:)?//", match[3].strip(), re.I)
        and not match[3].startswith(origin)
        for match in _SCRIPT.finditer(source)
    ) or bool(re.search(r"<link\b[^>]*\bhref\s*=\s*[\"'](https?:)?//", source, re.I))
    return source, remote
