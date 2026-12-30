"""``chemgraph ui --react``: serve the workspace to this computer's browser."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import webbrowser
from pathlib import Path
from typing import Sequence

STATIC = Path(__file__).with_name("static")
DEFAULT_PORT = 8510


class LaunchError(RuntimeError):
    """A problem to report without a traceback."""


def frontend_dir() -> Path | None:
    """Return the frontend sources when running from a repository checkout."""
    path = Path(__file__).resolve().parents[3] / "frontend"
    return path if (path / "package.json").is_file() else None


def needs_build(source: Path | None, static: Path = STATIC) -> bool:
    index = static / "index.html"
    if not index.is_file():
        return True
    if source is None:
        return False
    built = index.stat().st_mtime
    files = [*source.glob("*.*"), *(source / "src").rglob("*")]
    return any(path.is_file() and path.stat().st_mtime > built for path in files)


def ensure_built(static: Path = STATIC) -> None:
    """Build the browser app for a checkout; released packages include it."""
    source = frontend_dir()
    if not needs_build(source, static):
        return
    npm = shutil.which("npm")
    if source is None or npm is None:
        if (static / "index.html").is_file():
            print("The browser app is older than its source; npm is needed to rebuild it.")
            return
        raise LaunchError(
            "The browser app has not been built. Install Node.js 22 or newer "
            "(it provides npm) and run this command again."
        )
    print("Building the browser app. This takes about a minute the first time.")
    lock = source / "package-lock.json"
    installed = source / "node_modules" / ".package-lock.json"
    try:
        if not installed.is_file() or installed.stat().st_mtime < lock.stat().st_mtime:
            subprocess.run([npm, "ci", "--no-audit", "--no-fund"], cwd=source, check=True)
        subprocess.run([npm, "run", "--silent", "build:local", "--", "--logLevel", "warn"], cwd=source, check=True)
    except subprocess.CalledProcessError as exc:
        raise LaunchError("The browser app could not be built. See the npm output above.") from exc


def _check_port(port: int) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if os.name != "nt":
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            raise LaunchError(
                f"Port {port} is in use. If ChemGraph is already running, use its "
                "link; otherwise choose another port with --port."
            ) from None


def launch(
    address: str = "localhost",
    port: int | None = None,
    headless: bool = False,
    enable_deep_agent: bool = False,
    deep_agent_roots: Sequence[str] | None = None,
    data_dir: Path | None = None,
) -> int:
    """Serve the workspace until interrupted.

    Parameters
    ----------
    address : str
        Must name this computer: the workspace can run code and use the
        person's sign-ins, so it never listens on a network address.
    port : int, optional
        Server port (default 8510).
    headless : bool
        Print the link without opening a browser.
    enable_deep_agent, deep_agent_roots
        Same meaning as for the classic UI.
    data_dir : Path, optional
        Where conversations and results are kept (default ``~/.chemgraph/web``).

    Returns
    -------
    int
        Process exit code.
    """
    import uvicorn

    from chemgraph.api.app import create_app
    from chemgraph.api.local import local_settings
    from chemgraph.api.settings import is_loopback
    from ui.streamlit_launcher import deep_agent_environment

    if not is_loopback(address):
        raise LaunchError(
            "The workspace only listens on this computer. To reach it from "
            "another one, forward the port over SSH: "
            f"ssh -L {port or DEFAULT_PORT}:localhost:{port or DEFAULT_PORT} <this computer>"
        )
    port = port or DEFAULT_PORT
    ensure_built()
    _check_port(port)
    os.environ.update(
        deep_agent_environment({}, enable_deep_agent, deep_agent_roots)
    )
    settings = local_settings(port, data_dir)
    link = f"http://localhost:{port}/?token={settings.access_token}"

    class Server(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            if not self.started:
                return
            print(f"\nChemGraph is running. Open this link in your browser:\n\n  {link}\n")
            print("Press Ctrl+C to stop it.", flush=True)
            if not headless:
                webbrowser.open(link)

    server = Server(
        uvicorn.Config(
            create_app(settings),
            host="127.0.0.1",
            port=port,
            # The access log would record the sign-in link.
            access_log=False,
            log_level="warning",
            # Open event streams must not hold up Ctrl+C.
            timeout_graceful_shutdown=3,
        )
    )
    try:
        server.run()
    except KeyboardInterrupt:
        pass
    return 0 if server.started else 1
