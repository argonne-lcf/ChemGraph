"""Local-mode access control, history and the Connections and Jobs APIs."""

from __future__ import annotations

import secrets
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from chemgraph.api.connections import ConnectionProblem, Connections
from chemgraph.api.jobs import JobBoard, SourceError
from chemgraph.api.settings import is_loopback

STATIC = Path(__file__).parent / "static"
_SIGN_IN = """<!doctype html><meta charset="utf-8"><title>ChemGraph</title>
<style>body{font:16px/1.5 system-ui;max-width:32rem;margin:15vh auto;padding:0 1rem}</style>
<h1>Open ChemGraph from its link</h1>
<p>Use the full link that <code>chemgraph ui --react</code> printed in your terminal.
It includes a key that keeps other people on this computer out.</p>"""


def page_headers() -> dict[str, str]:
    return {
        "Content-Security-Policy": (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; "
            # Agent pages come from this server, so their frame cannot be sent
            # to an outside address with data in its URL.
            "frame-src 'self'; worker-src 'self' blob:; "
            "frame-ancestors 'none'; base-uri 'self'; object-src 'none'"
        ),
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "no-referrer",
        "Cache-Control": "no-store",
    }


class LocalAccess:
    """Only this user's browser, on this computer, may use the API."""

    def __init__(self, settings):
        self.token = settings.access_token
        self.cookie = f"chemgraph_{urlsplit(settings.public_origin).port or 80}"

    def host(self, request: Request) -> str | None:
        """Return the Host header when it is a loopback name.

        Any other name means a web page pointed its own domain at this
        computer (DNS rebinding).
        """
        host = request.headers.get("Host", "")
        try:
            return host if is_loopback(urlsplit(f"//{host}").hostname) else None
        except ValueError:
            return None

    def signed_in(self, request: Request) -> bool:
        given = request.cookies.get(self.cookie, "")
        return secrets.compare_digest(given.encode(), self.token.encode())

    def reject(self, request: Request):
        """Return an error response, or None when the request is allowed."""
        host = self.host(request)
        if host is None:
            return _error(403, "Open ChemGraph at localhost.")
        path = request.url.path
        if path == "/" or path.startswith(("/assets/", "/vendor/")):
            return None
        if not self.signed_in(request):
            return _error(401, "Open the link printed by chemgraph ui --react.")
        if request.method not in {"GET", "HEAD", "OPTIONS"} and request.headers.get(
            "Origin"
        ) not in {f"http://{host}"}:
            return _error(403, "Request origin is not allowed.")
        return None


def _error(status: int, message: str):
    return JSONResponse(
        {"error": {"code": status, "message": message}}, status_code=status
    )


class Value(BaseModel):
    value: str = Field(min_length=1, max_length=4000)


class Code(BaseModel):
    code: str = Field(default="", max_length=4000)


class Machine(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    host: str = Field(min_length=1, max_length=200)
    scheduler: str


def add_local_routes(app: FastAPI, store, settings, providers, access: LocalAccess):
    connections = Connections(providers, store.root)
    board = JobBoard(store, connections.sources)
    app.state.connections, app.state.jobs = connections, board

    @app.exception_handler(ConnectionProblem)
    async def connection_problem(request, exc):
        return _error(422, str(exc))

    @app.exception_handler(SourceError)
    async def source_error(request, exc):
        return _error(409, str(exc))

    @app.get("/", include_in_schema=False)
    def index(request: Request, token: str = ""):
        if token and secrets.compare_digest(token.encode(), access.token.encode()):
            # Redirect so the key does not stay in the address bar.
            response = RedirectResponse("/", status_code=303)
            response.set_cookie(
                access.cookie,
                access.token,
                max_age=365 * 86400,
                httponly=True,
                samesite="strict",
            )
            return response
        if not access.signed_in(request):
            return HTMLResponse(_SIGN_IN, status_code=401)
        return HTMLResponse(
            (STATIC / "index.html").read_text(encoding="utf-8"), headers=page_headers()
        )

    for name in ("assets", "vendor"):
        if (STATIC / name).is_dir():
            app.mount(f"/{name}", StaticFiles(directory=STATIC / name), name=name)

    # -- connections ---------------------------------------------------------
    @app.get("/api/v1/connections")
    def list_connections():
        return connections.list(board.status)

    @app.put("/api/v1/connections/{connection_id}")
    def set_connection(connection_id: str, data: Value):
        connections.set_value(connection_id, data.value)
        if connection_id == "alcf-jobs":
            board.refresh(force=True)
        return connections.list(board.status)

    @app.delete("/api/v1/connections/{connection_id}")
    def remove_connection(connection_id: str):
        connections.remove(connection_id)
        board.status.pop(connection_id, None)
        return connections.list(board.status)

    @app.post("/api/v1/connections/{connection_id}/sign-in")
    def start_sign_in(connection_id: str):
        return connections.start(connection_id)

    @app.post("/api/v1/connections/{connection_id}/sign-in/finish")
    def finish_sign_in(connection_id: str, data: Code):
        result = connections.finish(connection_id, data.code)
        if result["done"] and connection_id == "alcf-jobs":
            board.refresh(force=True, wait=5)
        return result

    @app.post("/api/v1/machines", status_code=201)
    def add_machine(data: Machine):
        connections.add_machine(data.name.strip(), data.host.strip(), data.scheduler)
        board.refresh(force=True, wait=10)
        return connections.list(board.status)

    # -- jobs ----------------------------------------------------------------
    def job_list():
        return {"jobs": board.jobs(), "machines": board.machines()}

    @app.get("/api/v1/jobs")
    def list_jobs():
        board.refresh(wait=0.5)
        return job_list()

    @app.post("/api/v1/jobs/refresh")
    def refresh_jobs():
        board.refresh(force=True, wait=15)
        return job_list()

    @app.post("/api/v1/jobs/{job_id:path}/cancel")
    def cancel_job(job_id: str):
        board.cancel(job_id)
        return job_list()

    # -- models --------------------------------------------------------------
    @app.get("/api/v1/models")
    def models():
        return {"groups": providers.catalog(), "default": providers.default_model()}


class History:
    """Conversations the CLI and the classic UI saved in the shared store."""

    def __init__(self, path: str):
        from chemgraph.memory.store import SessionStore

        self.store = SessionStore(path)

    def summaries(self, skip: set[str]) -> list[dict]:
        return [
            {
                "id": item.session_id,
                "title": item.title or "Untitled conversation",
                "model": item.model_name,
                "workflow": item.workflow_type,
                "created": item.created_at.astimezone().isoformat(),
                "updated": item.updated_at.astimezone().isoformat(),
                "shared": True,
            }
            for item in self.store.list_sessions(limit=500)
            if item.session_id not in skip and item.message_count
        ]

    def get(self, session_id: str):
        session = self.store.get_session(session_id)
        # The store also accepts unique prefixes; an API ID must be exact.
        return session if session and session.session_id == session_id else None

    @staticmethod
    def runs(session, limit: int | None = None) -> list[dict]:
        """Group stored messages into the shape of finished runs."""
        runs: list[dict] = []
        for number, message in enumerate(session.messages[:limit]):
            if message.role == "human":
                runs.append(
                    {
                        "id": f"history-{number}",
                        "session_id": session.session_id,
                        "query": message.content,
                        "status": "completed",
                        "final_text": "",
                        "error": None,
                        "error_code": None,
                        "question_id": None,
                        "question": None,
                        "review": None,
                        "created": message.timestamp.astimezone().isoformat(),
                        "artifacts": [],
                        "attachments": [],
                        "responses": [],
                    }
                )
            elif message.role == "ai" and message.content.strip() and runs:
                runs[-1]["final_text"] = message.content
        return runs

    def delete(self, session_id: str) -> None:
        if self.get(session_id):
            self.store.delete_session(session_id)

    def rename(self, session_id: str, title: str) -> None:
        with self.store._connect() as db:
            db.execute(
                "UPDATE sessions SET title=? WHERE session_id=?", (title, session_id)
            )


__all__ = ["History", "LocalAccess", "add_local_routes", "page_headers"]
