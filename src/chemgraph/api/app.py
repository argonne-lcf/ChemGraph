"""Authenticated REST and SSE endpoints for the separately deployed React UI."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PureWindowsPath
import sqlite3
import time
from typing import Literal
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    StreamingResponse,
)
from pydantic import BaseModel, Field

from chemgraph.api import viewers
from chemgraph.api.settings import ConfigurationError, Settings
from chemgraph.api.providers import model_status, provenance, session_status
from chemgraph.api.store import Store, TERMINAL
from chemgraph.api.worker import Supervisor

FILE_FIELDS = ("id", "name", "kind", "size", "run_id", "revision")


class SessionInput(BaseModel):
    model: str = Field(min_length=1, max_length=200)
    workflow: str = "single_agent"


class RunInput(BaseModel):
    query: str = Field(min_length=1, max_length=20000)
    request_id: UUID
    attachments: list[UUID] = Field(default_factory=list, max_length=10)


class Decision(BaseModel):
    type: Literal["approve", "reject"]
    message: str = Field(default="", max_length=20000)


class HumanResponse(BaseModel):
    question_id: UUID
    answer: str = Field(default="", max_length=20000)
    decisions: list[Decision] | None = Field(default=None, max_length=50)


class SessionChange(BaseModel):
    title: str = Field(min_length=1, max_length=200)


def review_answer(review: list[dict], data: HumanResponse) -> tuple[str, str]:
    """Check one decision per action; return the resume value and its summary."""
    decisions = data.decisions or []
    if len(decisions) != len(review):
        raise HTTPException(422, "Approve or reject every action.")
    chosen, summary = [], []
    for action, decision in zip(review, decisions):
        if decision.type not in action["decisions"]:
            raise HTTPException(422, f"This action can't be {decision.type}ed.")
        item = {"type": decision.type}
        if decision.type == "reject" and decision.message.strip():
            item["message"] = decision.message.strip()
        chosen.append(item)
        verb = "Approved" if decision.type == "approve" else "Rejected"
        summary.append(f"{verb}: {action['summary']}")
    return json.dumps({"decisions": chosen}), "\n".join(summary)


def create_app(settings: Settings | None = None, *, start_workers=True) -> FastAPI:
    """Application factory; worker startup can be disabled in hermetic API tests."""
    settings = settings or Settings.from_env()
    if settings.local and not settings.access_token:
        raise ConfigurationError("Local mode needs an access token.")
    model_status(settings)  # Invalid routes fail before creating storage/workers.
    store = Store(settings.data_dir)
    providers = access = history = None
    if settings.local:
        from chemgraph.api import local, local_routes

        providers = local.LocalProviders(store.root)
        access = local_routes.LocalAccess(settings)
        history = local_routes.History(settings.session_db)
    supervisor = Supervisor(
        store, settings, providers.secrets_for if providers else None
    )

    @asynccontextmanager
    async def lifespan(app):
        if start_workers:
            await supervisor.start()
        try:
            yield
        finally:
            if start_workers:
                await supervisor.stop()
            if settings.local:
                app.state.connections.close()
                app.state.jobs.close()

    app = FastAPI(
        title="ChemGraph Web API",
        version="1",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.store = store
    app.state.settings = settings

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        detail = (
            exc.detail
            if isinstance(exc.detail, dict)
            else {"code": exc.status_code, "message": str(exc.detail)}
        )
        return JSONResponse(
            {"error": {**detail, "submission_rejected": True}},
            status_code=exc.status_code,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        return JSONResponse(
            {"error": {"code": 422, "message": "Invalid request fields."}},
            status_code=422,
        )

    @app.middleware("http")
    async def gateway_identity(request: Request, call_next):
        if access is not None and (rejected := access.reject(request)):
            return rejected
        if request.url.path == "/healthz":
            return await call_next(request)
        identity = (
            settings.dev_user
            or request.headers.get(settings.identity_header, "").strip()
        )
        if not identity or len(identity) > 512:
            return JSONResponse(
                {
                    "error": {
                        "code": 401,
                        "message": "Sign in through your institution's gateway.",
                    }
                },
                status_code=401,
            )
        request.state.owner = hashlib.sha256(identity.encode()).hexdigest()
        request.state.identity = identity
        if access is None and request.method not in {"GET", "HEAD", "OPTIONS"}:
            # Browser mutations must be JSON/binary fetches from this origin.
            if request.headers.get("Origin") != settings.public_origin.rstrip("/"):
                return JSONResponse(
                    {
                        "error": {
                            "code": 403,
                            "message": "Request origin is not allowed.",
                        }
                    },
                    status_code=403,
                )
        response = await call_next(request)
        if not request.url.path.startswith(("/assets/", "/vendor/")):
            response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    def owned_session(request, session_id):
        row = store.one(
            "SELECT * FROM sessions WHERE id=? AND owner=?",
            (session_id, request.state.owner),
        )
        if row is None:
            raise HTTPException(404, "Conversation not found.")
        return row

    def readiness_of(session):
        if providers is not None:
            return providers.model_status(session["model"])
        return session_status(settings, session)

    def adopt(request, session_id):
        """Continue a CLI or classic UI conversation here, keeping its ID."""
        saved = history.get(session_id) if history else None
        if saved is None or store.one(
            "SELECT 1 FROM sessions WHERE id=?", (session_id,)
        ):
            return
        workflow = saved.workflow_type
        store.execute(
            "INSERT OR IGNORE INTO sessions(id,owner,model,workflow,title,created,last_activity,imported) VALUES (?,?,?,?,?,?,?,?)",
            (
                session_id,
                request.state.owner,
                saved.model_name,
                workflow if workflow in allowed_workflows() else "single_agent",
                saved.title or "Untitled conversation",
                saved.created_at.astimezone(timezone.utc).isoformat(),
                time.time(),
                len(saved.messages),
            ),
        )

    def allowed_workflows():
        if settings.local:
            from chemgraph.api.local import workflows

            return workflows()
        return ["single_agent", "multi_agent"]

    def owned_run(request, run_id):
        row = store.one(
            "SELECT r.* FROM runs r JOIN sessions s ON s.id=r.session_id WHERE r.id=? AND s.owner=?",
            (run_id, request.state.owner),
        )
        if row is None:
            raise HTTPException(404, "Run not found.")
        return row

    def owned_file(request, file_id):
        row = store.one(
            "SELECT f.* FROM files f JOIN sessions s ON s.id=f.session_id WHERE f.id=? AND s.owner=?",
            (file_id, request.state.owner),
        )
        if row is None:
            raise HTTPException(404, "Artifact not found.")
        try:
            path = store.file_path(row)
        except (ValueError, FileNotFoundError):
            raise HTTPException(404, "Artifact is no longer available.") from None
        return row, path

    def file_view(row):
        return {key: row[key] for key in FILE_FIELDS} | {
            "url": f"/api/v1/artifacts/{row['id']}/content",
            "preview_url": f"/api/v1/artifacts/{row['id']}/structure"
            if viewers.is_structure(row["name"])
            else None,
        }

    def run_view(row):
        data = {
            key: row[key]
            for key in (
                "id",
                "session_id",
                "query",
                "status",
                "final_text",
                "error",
                "error_code",
                "question_id",
                "question",
                "created",
            )
        }
        data["artifacts"] = [
            file_view(f)
            for f in store.rows("SELECT * FROM files WHERE run_id=?", (row["id"],))
        ]
        data["attachments"] = [
            file_view(f)
            for file_id in json.loads(row["attachments"])
            if (f := store.one("SELECT * FROM files WHERE id=?", (file_id,)))
        ]
        data["review"] = json.loads(row["review"]) if row["review"] else None
        data["responses"] = [
            json.loads(e["data"])
            for e in store.rows(
                "SELECT data FROM events WHERE run_id=? AND type='human_response' ORDER BY id",
                (row["id"],),
            )
        ]
        return data

    @app.get("/healthz")
    def health():
        store.one("SELECT 1")
        if start_workers and (supervisor.task is None or supervisor.task.done()):
            raise HTTPException(503, "The run scheduler is unavailable.")
        return {"status": "ok"}

    @app.get("/api/v1/openapi.json")
    def schema():
        return app.openapi()

    @app.get("/api/v1/capabilities")
    def capabilities(request: Request):
        return {
            "user": request.state.identity,
            "models": ["demo"] if settings.demo else list(settings.providers),
            "model_status": model_status(settings),
            "workflows": allowed_workflows(),
            "local": settings.local,
            "calculators": settings.calculators,
            "upload_limit": settings.upload_limit,
            "demo": settings.demo,
        }

    @app.get("/api/v1/sessions")
    def sessions(request: Request):
        rows = store.rows(
            "SELECT s.id,s.model,s.workflow,s.title,s.created,s.last_activity,"
            "(SELECT r.status FROM runs r WHERE r.session_id=s.id ORDER BY r.created DESC LIMIT 1) AS status "
            "FROM sessions s WHERE s.owner=? ORDER BY s.last_activity DESC",
            (request.state.owner,),
        )
        for row in rows:
            row["updated"] = datetime.fromtimestamp(
                row.pop("last_activity"), timezone.utc
            ).isoformat()
        if history:
            rows += history.summaries({row["id"] for row in rows})
            rows.sort(
                key=lambda row: datetime.fromisoformat(row["updated"]), reverse=True
            )
        return rows

    @app.post("/api/v1/sessions", status_code=201)
    def create_session(data: SessionInput, request: Request):
        models = {"demo"} if settings.demo else settings.providers
        if (
            not settings.local and data.model not in models
        ) or data.workflow not in allowed_workflows():
            raise HTTPException(422, "Choose an approved model and workflow.")
        readiness = (
            providers.model_status(data.model)
            if settings.local
            else model_status(settings)[data.model]
        )
        if not readiness["configured"]:
            raise HTTPException(
                503, {"code": readiness["code"], "message": readiness["message"]}
            )
        session_id = str(uuid4())
        store.execute(
            "INSERT INTO sessions(id,owner,model,workflow,title,provenance,last_activity) VALUES (?,?,?,?,?,?,?)",
            (
                session_id,
                request.state.owner,
                data.model,
                data.workflow,
                "New conversation",
                None if settings.local else provenance(settings, data.model),
                time.time(),
            ),
        )
        return {
            "id": session_id,
            "model": data.model,
            "workflow": data.workflow,
            "title": "New conversation",
        }

    @app.get("/api/v1/sessions/{session_id}")
    def session_detail(session_id: str, request: Request):
        # Looking at an older conversation does not copy it.
        if history and not store.one(
            "SELECT 1 FROM sessions WHERE id=?", (session_id,)
        ):
            saved = history.get(session_id)
            if saved is None:
                raise HTTPException(404, "Conversation not found.")
            view = {
                "id": session_id,
                "title": saved.title or "Untitled conversation",
                "model": saved.model_name,
                "workflow": saved.workflow_type,
                "shared": True,
            }
            return {
                **view,
                "model_status": readiness_of(view),
                "runs": history.runs(saved),
            }
        session = owned_session(request, session_id)
        session.pop("owner")
        session["model_status"] = readiness_of(session)
        session.pop("provenance")
        earlier = []
        if history and session["imported"]:
            if saved := history.get(session_id):
                earlier = history.runs(saved, session["imported"])
        session["runs"] = earlier + [
            run_view(r)
            for r in store.rows(
                "SELECT * FROM runs WHERE session_id=? ORDER BY created", (session_id,)
            )
        ]
        return session

    @app.patch("/api/v1/sessions/{session_id}")
    def rename_session(session_id: str, data: SessionChange, request: Request):
        adopt(request, session_id)
        owned_session(request, session_id)
        store.execute(
            "UPDATE sessions SET title=? WHERE id=?", (data.title.strip(), session_id)
        )
        if history:
            history.rename(session_id, data.title.strip())
        return {"id": session_id, "title": data.title.strip()}

    @app.delete("/api/v1/sessions/{session_id}", status_code=204)
    def delete_session(session_id: str, request: Request):
        adopt(request, session_id)
        owned_session(request, session_id)
        with store.transaction() as db:
            if db.execute(
                "SELECT 1 FROM runs WHERE session_id=? AND status IN ('queued','running','waiting_for_input','cancelling')",
                (session_id,),
            ).fetchone():
                raise HTTPException(409, "Stop the current run first.")
            store.delete_session(db, session_id)
        if history:
            history.delete(session_id)

    @app.post("/api/v1/sessions/{session_id}/uploads", status_code=201)
    async def upload(session_id: str, request: Request, filename: str):
        adopt(request, session_id)
        session = owned_session(request, session_id)
        readiness = readiness_of(session)
        if not readiness["configured"]:
            raise HTTPException(
                503, {"code": readiness["code"], "message": readiness["message"]}
            )
        name = Path(PureWindowsPath(filename).name).name
        if not name or len(name) > 200 or any(ord(c) < 32 for c in name):
            raise HTTPException(422, "Invalid filename.")
        # Local users attach anything; hosted tools read only these types.
        if not settings.local and Path(name).suffix.lower() not in {
            ".xyz",
            ".pdb",
            ".cif",
            ".traj",
            ".json",
            ".csv",
            ".txt",
        }:
            raise HTTPException(
                422, "Supported uploads: XYZ, PDB, CIF, TRAJ, JSON, CSV, TXT."
            )
        reservation = str(uuid4())
        try:
            expected = int(request.headers.get("content-length", settings.upload_limit))
        except ValueError:
            raise HTTPException(422, "Invalid content length.") from None
        if expected < 0 or expected > settings.upload_limit:
            raise HTTPException(413, "This file exceeds the upload limit.")
        with store.transaction() as db:
            if db.execute(
                "SELECT 1 FROM runs WHERE session_id=? AND status IN ('queued','running','waiting_for_input','cancelling')",
                (session_id,),
            ).fetchone():
                raise HTTPException(
                    409, "Wait for the current run before attaching more files."
                )
            if (
                not settings.local
                and store.owner_usage(request.state.owner, db) + expected
                > settings.user_storage_limit
            ):
                raise HTTPException(
                    413,
                    {
                        "code": "storage_limit",
                        "message": "Your workspace storage limit has been reached.",
                    },
                )
            db.execute(
                "INSERT INTO upload_reservations VALUES (?,?,?)",
                (reservation, session_id, expected),
            )
        path = store.root / "staging" / reservation
        path.parent.mkdir(parents=True, exist_ok=True)
        size = 0
        try:
            with path.open("xb") as output:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > min(expected, settings.upload_limit):
                        raise HTTPException(413, "This file exceeds the upload limit.")
                    output.write(chunk)
            if not size:
                raise HTTPException(422, "The attachment is empty.")
            target = store.session_dir(session_id) / "uploads" / reservation / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with store.transaction() as db:
                path.replace(target)
                file_id = str(uuid4())
                db.execute(
                    "INSERT INTO files(id,session_id,run_id,name,path,kind,size) VALUES (?,?,?,?,?,?,?)",
                    (
                        file_id,
                        session_id,
                        None,
                        name,
                        str(target.relative_to(store.root)),
                        "upload",
                        size,
                    ),
                )
                db.execute("DELETE FROM upload_reservations WHERE id=?", (reservation,))
                db.execute(
                    "UPDATE sessions SET last_activity=? WHERE id=?",
                    (time.time(), session_id),
                )
        finally:
            path.unlink(missing_ok=True)
            store.execute("DELETE FROM upload_reservations WHERE id=?", (reservation,))
        return file_view(store.one("SELECT * FROM files WHERE id=?", (file_id,)))

    @app.post("/api/v1/sessions/{session_id}/runs", status_code=202)
    def submit(session_id: str, data: RunInput, request: Request):
        adopt(request, session_id)
        session = owned_session(request, session_id)
        if not data.query.strip():
            raise HTTPException(
                422, "Describe what you want to do with the attached files."
            )
        attachments = [str(value) for value in data.attachments]
        for file_id in attachments:
            if not store.one(
                "SELECT id FROM files WHERE id=? AND session_id=? AND kind='upload'",
                (file_id, session_id),
            ):
                raise HTTPException(404, "Attachment not found in this conversation.")
        previous = store.one(
            "SELECT * FROM runs WHERE session_id=? AND request_id=?",
            (session_id, str(data.request_id)),
        )
        if previous:
            if (
                previous["query"] != data.query
                or json.loads(previous["attachments"]) != attachments
            ):
                raise HTTPException(
                    409, "This request ID was already used for a different submission."
                )
            return run_view(previous)
        readiness = readiness_of(session)
        if not readiness["configured"]:
            raise HTTPException(
                503, {"code": readiness["code"], "message": readiness["message"]}
            )
        run_id = str(uuid4())
        try:
            with store.transaction() as db:
                # Recheck inside the transaction for concurrent retries.
                duplicate = db.execute(
                    "SELECT * FROM runs WHERE session_id=? AND request_id=?",
                    (session_id, str(data.request_id)),
                ).fetchone()
                if duplicate:
                    if (
                        duplicate["query"] != data.query
                        or json.loads(duplicate["attachments"]) != attachments
                    ):
                        raise HTTPException(
                            409,
                            "This request ID was already used for a different submission.",
                        )
                    return run_view(dict(duplicate))
                if db.execute(
                    "SELECT 1 FROM upload_reservations WHERE session_id=?",
                    (session_id,),
                ).fetchone():
                    raise HTTPException(
                        409, "Wait for attachments to finish uploading."
                    )
                if db.execute(
                    "SELECT 1 FROM runs WHERE session_id=? AND status IN ('queued','running','waiting_for_input','cancelling')",
                    (session_id,),
                ).fetchone():
                    raise HTTPException(
                        409,
                        "This conversation already has an unfinished run. Refresh its status.",
                    )
                queued = db.execute(
                    "SELECT count(*) FROM runs WHERE status='queued'"
                ).fetchone()[0]
                owner_runs = db.execute(
                    "SELECT count(*) FROM runs r JOIN sessions s ON s.id=r.session_id WHERE s.owner=? AND r.status IN ('queued','running','waiting_for_input','cancelling')",
                    (request.state.owner,),
                ).fetchone()[0]
                if (
                    queued >= settings.max_queued
                    or owner_runs >= settings.max_user_runs
                ):
                    raise HTTPException(
                        429,
                        {
                            "code": "queue_limit",
                            "message": "The run limit has been reached. Wait for an existing run to finish.",
                        },
                    )
                if (
                    not settings.local
                    and store.owner_usage(request.state.owner, db)
                    + len(data.query.encode())
                    > settings.user_storage_limit
                ):
                    raise HTTPException(
                        413,
                        {
                            "code": "storage_limit",
                            "message": "Your workspace storage limit has been reached.",
                        },
                    )
                db.execute(
                    "INSERT INTO runs(id,session_id,query,request_id,attachments) VALUES (?,?,?,?,?)",
                    (
                        run_id,
                        session_id,
                        data.query,
                        str(data.request_id),
                        json.dumps(attachments),
                    ),
                )
                db.execute(
                    "UPDATE sessions SET last_activity=? WHERE id=?",
                    (time.time(), session_id),
                )
                db.execute(
                    "INSERT INTO events(run_id,type,data) VALUES (?,?,?)",
                    (run_id, "status", json.dumps({"status": "queued"})),
                )
                db.execute(
                    "UPDATE sessions SET title=? WHERE id=? AND title='New conversation'",
                    (data.query[:80], session_id),
                )
        except sqlite3.IntegrityError:
            raise HTTPException(
                409,
                "This conversation already has an unfinished run. Refresh its status.",
            ) from None
        return run_view(store.one("SELECT * FROM runs WHERE id=?", (run_id,)))

    @app.post("/api/v1/runs/{run_id}/cancel", status_code=202)
    def cancel(run_id: str, request: Request):
        owned_run(request, run_id)
        with store.transaction() as db:
            row = db.execute("SELECT status FROM runs WHERE id=?", (run_id,)).fetchone()
            if row["status"] not in TERMINAL and row["status"] != "cancelling":
                state = "cancelled" if row["status"] == "queued" else "cancelling"
                db.execute(
                    "UPDATE runs SET status=?,question=NULL,question_id=NULL,error_code='cancelled',error='The run was cancelled.' WHERE id=?",
                    (state, run_id),
                )
                db.execute(
                    "INSERT INTO events(run_id,type,data) VALUES (?,?,?)",
                    (run_id, "status", json.dumps({"status": state})),
                )
                db.execute(
                    "UPDATE sessions SET last_activity=? WHERE id=(SELECT session_id FROM runs WHERE id=?)",
                    (time.time(), run_id),
                )
        return run_view(store.one("SELECT * FROM runs WHERE id=?", (run_id,)))

    @app.get("/api/v1/runs/{run_id}")
    def run_status(run_id: str, request: Request):
        return run_view(owned_run(request, run_id))

    @app.post("/api/v1/runs/{run_id}/response", status_code=202)
    def respond(run_id: str, data: HumanResponse, request: Request):
        review = owned_run(request, run_id)["review"]
        if review:
            answer, summary = review_answer(json.loads(review), data)
        elif data.answer.strip():
            answer = summary = data.answer
        else:
            raise HTTPException(422, "A response must not be blank.")
        with store.transaction() as db:
            row = db.execute(
                "SELECT question FROM runs WHERE id=?", (run_id,)
            ).fetchone()
            changed = db.execute(
                "UPDATE runs SET answer=? WHERE id=? AND question_id=? AND answer IS NULL AND status='waiting_for_input'",
                (answer, run_id, str(data.question_id)),
            ).rowcount
            if not changed:
                raise HTTPException(
                    409,
                    "This question has already been answered or is no longer pending.",
                )
            db.execute(
                "INSERT INTO events(run_id,type,data) VALUES (?,?,?)",
                (
                    run_id,
                    "human_response",
                    json.dumps({"question": row["question"], "answer": summary}),
                ),
            )
            db.execute(
                "UPDATE sessions SET last_activity=? WHERE id=(SELECT session_id FROM runs WHERE id=?)",
                (time.time(), run_id),
            )
        return {"accepted": True}

    @app.get("/api/v1/runs/{run_id}/events")
    async def events(run_id: str, request: Request, after: int = 0):
        owned_run(request, run_id)
        try:
            cursor = max(after, int(request.headers.get("Last-Event-ID", "0")), 0)
        except ValueError:
            raise HTTPException(422, "Invalid event cursor.") from None

        async def stream():
            nonlocal cursor
            idle = 0
            while not await request.is_disconnected():
                rows = store.rows(
                    "SELECT * FROM events WHERE run_id=? AND id>? ORDER BY id LIMIT 200",
                    (run_id, cursor),
                )
                for row in rows:
                    cursor = row["id"]
                    yield f"id: {cursor}\nevent: {row['type']}\ndata: {row['data']}\n\n"
                row = store.one("SELECT status FROM runs WHERE id=?", (run_id,))
                if row["status"] in TERMINAL and len(rows) < 200:
                    yield "event: end\ndata: {}\n\n"
                    return
                idle += 1
                if idle % 30 == 0:
                    yield ": keep-alive\n\n"
                await asyncio.sleep(0.5)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no"},
        )

    @app.get("/api/v1/artifacts/{file_id}/content")
    def download(file_id: str, request: Request, inline: bool = False):
        row, path = owned_file(request, file_id)
        media_type = viewers.INLINE.get(path.suffix.lower())
        if inline and media_type:
            return FileResponse(
                path,
                media_type=media_type,
                headers={"Content-Security-Policy": "sandbox; default-src 'none'"},
            )
        return FileResponse(
            path,
            filename=Path(row["name"]).name,
            media_type="application/octet-stream",
            headers={"Content-Security-Policy": "sandbox"},
        )

    @app.get("/api/v1/artifacts/{file_id}/structure")
    def preview(file_id: str, request: Request):
        from chemgraph.api.chemistry import structure_xyz

        _, path = owned_file(request, file_id)
        if path.stat().st_size > settings.upload_limit:
            raise HTTPException(413, "This artifact is too large to preview.")
        try:
            return PlainTextResponse(structure_xyz(path))
        except Exception:
            raise HTTPException(
                422,
                "Unable to preview this structure. Download the original artifact instead.",
            ) from None

    @app.get("/api/v1/artifacts/{file_id}/frames")
    def frames(file_id: str, request: Request):
        _, path = owned_file(request, file_id)
        if path.stat().st_size > max(settings.upload_limit, 512 * 1024 * 1024):
            raise HTTPException(413, "This file is too large to preview.")
        try:
            return viewers.structure_data(path)
        except Exception:
            raise HTTPException(
                422, "This file could not be read as a structure. Download it instead."
            ) from None

    @app.get("/api/v1/runs/{run_id}/spectra")
    def run_spectra(run_id: str, request: Request):
        owned_run(request, run_id)
        files = store.rows("SELECT * FROM files WHERE run_id=?", (run_id,))
        try:
            return viewers.spectra(files, store.file_path)
        except (OSError, ValueError):
            return []

    def read_page(request, file_id):
        _, path = owned_file(request, file_id)
        if path.suffix.lower() not in {".html", ".htm"}:
            raise HTTPException(422, "This file is not a web page.")
        if path.stat().st_size > viewers.MAX_PAGE_BYTES:
            raise HTTPException(
                413, "This page is too large to show. Download it instead."
            )
        return path.read_bytes()

    @app.get("/api/v1/artifacts/{file_id}/page")
    def page(file_id: str, request: Request, network: str = ""):
        """Serve an agent-written page to a sandboxed frame.

        *network* names the exact version the person allowed to use the
        internet. Any other contents are served without it.
        """
        content = read_page(request, file_id)
        if network and not settings.local:
            raise HTTPException(403, "Pages can't use the internet here.")
        origin = (
            f"http://{request.headers['Host']}"
            if settings.local
            else settings.public_origin
        )
        allowed = bool(network) and network == hashlib.sha256(content).hexdigest()
        source, _ = viewers.page_source(content.decode("utf-8", "replace"), origin)
        return HTMLResponse(
            source,
            headers={
                "Content-Security-Policy": viewers.page_policy(origin, allowed),
                "Referrer-Policy": "no-referrer",
            },
        )

    @app.get("/api/v1/artifacts/{file_id}/page-info")
    def page_info(file_id: str, request: Request):
        content = read_page(request, file_id)
        source = content.decode("utf-8", "replace")
        return {
            "needs_internet": viewers.page_source(source, "http://localhost")[1],
            "revision": hashlib.sha256(content).hexdigest(),
        }

    if settings.local:
        local_routes.add_local_routes(app, store, settings, providers, access)

    return app
