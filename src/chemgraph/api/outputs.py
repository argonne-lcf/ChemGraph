"""Find the files a run produces, while it is still running."""

from __future__ import annotations

import fnmatch
import os
import re
import threading
from pathlib import Path

# Bookkeeping written next to results by the agent, the classic UI and ASE.
INTERNAL = ("state_*.json", "ui_artifacts.json", "cache.*.json", "*.tmp", ".*")
_FENCE = re.compile(
    r"^(?P<indent>[ \t]*)```html[ \t]*\r?\n(?P<page>.*?)(?:```[ \t]*(?=\r?$)|\Z)",
    re.M | re.S | re.I,
)


def is_internal(relative: str) -> bool:
    return any(
        fnmatch.fnmatch(part, pattern)
        for part in Path(relative).parts
        for pattern in INTERNAL
    )


def snapshot(root: Path) -> dict[str, tuple[int, int]]:
    found = {}
    for directory, folders, names in os.walk(root):
        folders[:] = [name for name in folders if not is_internal(name)]
        for name in names:
            path = Path(directory, name)
            relative = path.relative_to(root).as_posix()
            if is_internal(name) or path.is_symlink():
                continue
            try:
                info = path.stat()
            except OSError:
                continue
            found[relative] = (info.st_mtime_ns, info.st_size)
    return found


class OutputWatcher:
    """Register files created or changed under *root* since the run started."""

    def __init__(self, root: Path, register, limit: int = 2000):
        self.root, self.register, self.limit = root, register, limit
        self.seen = snapshot(root)
        self.added = 0
        self._lock = threading.Lock()

    def scan(self) -> int:
        new = 0
        with self._lock:
            current = snapshot(self.root)
            for relative in sorted(current, key=lambda name: current[name][0]):
                if self.seen.get(relative) == current[relative]:
                    continue
                if not current[relative][1] or self.added >= self.limit:
                    self.seen[relative] = current[relative]
                    continue
                try:
                    self.register(self.root / relative, relative)
                except FileNotFoundError:
                    continue  # Removed or renamed since the listing.
                # Marked only now, so a failed copy is tried again.
                self.seen[relative] = current[relative]
                self.added += 1
                new += 1
        return new


def kind_of(name: str) -> str:
    from ui.artifacts import classify_artifacts

    return next(iter(classify_artifacts([Path(name).name])))


def extract_pages(text: str) -> tuple[str, list[str]]:
    """Take ```html blocks out of a reply; each becomes a page in Results."""
    pages: list[str] = []

    def replace(match):
        page = match["page"]
        if match["indent"]:
            page = re.sub(rf"^{match['indent']}", "", page, flags=re.M)
        if "<" not in page:
            return match[0]
        pages.append(page.strip() + "\n")
        return f"{match['indent']}*Interactive page {len(pages)} is in Results.*"

    return _FENCE.sub(replace, text), pages
