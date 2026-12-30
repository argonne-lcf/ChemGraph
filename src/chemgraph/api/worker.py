"""One bounded run per spawned process; HTTP connections never own execution."""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
import time
from uuid import uuid4

from chemgraph.api.settings import Settings
from chemgraph.api.store import Store
from chemgraph.api.providers import credentials, session_status
from chemgraph.api.errors import public_error, RunStopped, StorageLimit
from chemgraph.api.jobs import job_ids
from chemgraph.api.outputs import OutputWatcher, extract_pages, kind_of

logger = logging.getLogger(__name__)

USAGE_INTERVAL = 10  # Seconds between storage checks; each one walks the files.


def execute_run(
    root: str,
    run_id: str,
    settings_data: dict,
    parent_pid: int | None = None,
    secrets: dict | None = None,
):
    """Spawn entry point. Only primitive values cross the process boundary."""
    if parent_pid is not None and hasattr(os, "setsid"):
        # Own process group, so cancelling also stops calculators and pools.
        os.setsid()
    if parent_pid is not None:
        import threading

        def watch_parent():
            while os.getppid() == parent_pid:
                time.sleep(1)
            # A killed API cannot join its workers. Stop this worker rather than
            # leaving an orphan calculation running after restart recovery.
            Supervisor.kill_group(os.getpid())
            os._exit(1)

        threading.Thread(target=watch_parent, daemon=True).start()
    settings = Settings(**settings_data)
    store = Store(Path(root))
    run = store.one("SELECT * FROM runs WHERE id=?", (run_id,))
    session = store.one("SELECT * FROM sessions WHERE id=?", (run["session_id"],))
    workspace = store.session_dir(session["id"])
    # Local turns share one folder, like the CLI, so "now optimize that" works.
    turn_dir = workspace / ("files" if settings.local else run_id)
    turn_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(turn_dir)
    if settings.local:
        # Agents print their whole transcript. Keep it out of the terminal.
        with open(workspace / "transcript.log", "ab") as log:
            os.dup2(log.fileno(), 1)
    os.environ["CHEMGRAPH_LOG_DIR"] = str(turn_dir)
    os.environ.update(secrets or {})
    if not store.execute(
        "UPDATE runs SET status='running' WHERE id=? AND status IN ('queued','running')",
        (run_id,),
    ):
        return
    store.event(run_id, "status", {"status": "running"})

    usage_checked = 0.0

    def guard():
        nonlocal usage_checked
        row = store.one("SELECT status FROM runs WHERE id=?", (run_id,))
        if row["status"] not in {"running", "waiting_for_input"}:
            raise RunStopped()
        if settings.local or time.monotonic() - usage_checked < USAGE_INTERVAL:
            return
        if store.owner_usage(session["owner"]) > settings.user_storage_limit:
            raise StorageLimit()
        usage_checked = time.monotonic()

    secret_values = [value for value in (secrets or {}).values() if len(value) > 7]
    for provider in settings.providers.values():
        try:
            key = credentials(provider).api_key
            if key and not key.startswith("dummy_"):
                secret_values.append(key)
        except ValueError:
            pass

    def safe_text(value):
        text = str(value).replace(str(workspace) + "/", "")
        for secret in secret_values:
            text = text.replace(secret, "[redacted]")
        return text

    async def ask(question, payload=None):
        import json
        from chemgraph.agent.interrupts import is_tool_review

        question_id = str(uuid4())
        review = None
        if is_tool_review(payload):
            from ui.review_model import action_preview, allowed_decisions

            review = [
                {
                    **action_preview(action),
                    "decisions": allowed_decisions(payload, action.get("name")),
                }
                for action in payload["action_requests"]
            ]
            question = "Approve before this runs?"
        with store.transaction() as db:
            db.execute(
                "UPDATE runs SET status='waiting_for_input', question_id=?, question=?, review=?, answer=NULL,waiting_since=? WHERE id=? AND status='running'",
                (
                    question_id,
                    safe_text(question),
                    safe_text(json.dumps(review)) if review else None,
                    time.time(),
                    run_id,
                ),
            )
        store.event(run_id, "status", {"status": "waiting_for_input"})
        while True:
            guard()
            row = store.one("SELECT answer FROM runs WHERE id=?", (run_id,))
            if row["answer"] is not None:
                store.execute(
                    "UPDATE runs SET status='running', question_id=NULL, question=NULL,review=NULL,waiting_since=NULL WHERE id=? AND status='waiting_for_input'",
                    (run_id,),
                )
                store.event(run_id, "status", {"status": "running"})
                return json.loads(row["answer"]) if review else row["answer"]
            await asyncio.sleep(0.2)

    def event(kind, payload):
        # Keep raw provider responses, exception reprs, tool arguments and paths
        # off the browser event stream. The API exposes registered artifacts.
        if kind in {
            "tool_call_started",
            "tool_call_finished",
            "tool_call_failed",
            "llm_call_started",
            "llm_call_finished",
        }:
            data = {
                "kind": kind,
                "tool": safe_text(payload["tool_name"])
                if payload.get("tool_name")
                else None,
            }
            if settings.local:
                # Reasons and arguments belong to the person at this computer.
                for source, target in (
                    ("reason", "reason"),
                    ("arguments", "arguments"),
                    ("error", "error"),
                    ("call_id", "call"),
                ):
                    if payload.get(source):
                        data[target] = safe_text(payload[source])[:2000]
            store.event(run_id, "progress", data)
            if watcher and kind in {"tool_call_finished", "tool_call_failed"}:
                watcher.scan()
                for native_id in job_ids(str(payload.get("result") or "")[:200000]):
                    store.execute(
                        "INSERT OR IGNORE INTO job_links VALUES (?,?)",
                        (native_id, run_id),
                    )

    async def run_local():
        import json
        from chemgraph.api.local import local_agent
        from chemgraph.api.memory import WebSessionStore

        memory = WebSessionStore(
            settings.session_db, run["query"], settings.context_limit
        )
        with memory._connect() as db:
            previous = db.execute(
                "SELECT 1 FROM sessions WHERE session_id=?", (session["id"],)
            ).fetchone()
        diagnostic_dir = store.root / "diagnostics" / session["id"] / run_id
        diagnostic_dir.mkdir(parents=True, exist_ok=True)
        agent = local_agent(
            session,
            root=store.root,
            memory=memory,
            log_dir=diagnostic_dir,
            ask=ask,
            event=event,
        )
        agent.uuid = session["id"]
        agent._session_created = previous is not None
        query = run["query"]
        if attachments := json.loads(run["attachments"]):
            query += "\n\nAttached files:\n" + "\n".join(
                str(
                    store.file_path(
                        store.one("SELECT * FROM files WHERE id=?", (file_id,))
                    )
                )
                for file_id in attachments
            )
        result = await agent.run(query, resume_from=session["id"] if previous else None)
        return message_text(result)

    async def run_agent():
        import json
        from chemgraph.agent.llm_agent import ChemGraph
        from chemgraph.api.chemistry import web_tools
        from chemgraph.api.memory import WebSessionStore

        provider = settings.providers[session["model"]]
        if not session_status(settings, session)["configured"]:
            raise ValueError("The selected provider is not configured on the server.")
        shared = credentials(provider)
        memory = WebSessionStore(
            str(store.root / "memory" / f"{session['id']}.db"),
            run["query"],
            settings.context_limit,
        )
        with memory._connect() as db:
            previous = db.execute(
                "SELECT 1 FROM sessions WHERE session_id=?", (session["id"],)
            ).fetchone()
        diagnostic_dir = store.root / "diagnostics" / session["id"] / run_id
        diagnostic_dir.mkdir(parents=True, exist_ok=True)
        agent = ChemGraph(
            model_name=provider.model,
            base_url=provider.base_url,
            api_key=shared.api_key,
            argo_user=shared.argo_user,
            model_timeout=settings.provider_timeout,
            workflow_type=session["workflow"],
            return_option="last_message",
            human_supervised=True,
            human_input_handler=ask,
            on_event=event,
            session_store=memory,
            log_dir=str(diagnostic_dir),
            tools=web_tools(
                workspace, settings.calculators, guard=guard, publish=publish
            ),
        )
        agent.uuid = session["id"]
        agent._session_created = previous is not None
        query = run["query"]
        attachment_ids = json.loads(run["attachments"])
        if attachment_ids:
            paths = [
                store.file_path(store.one("SELECT * FROM files WHERE id=?", (file_id,)))
                for file_id in attachment_ids
            ]
            query += (
                "\n\nAttached files (use these exact workspace paths):\n"
                + "\n".join(str(p) for p in paths)
            )
        query += f"\n\nApproved calculators: {', '.join(settings.calculators)}. Write new outputs in {turn_dir}."
        result = await agent.run(query, resume_from=session["id"] if previous else None)
        return message_text(result)

    published = set()

    def register(path, name=None):
        name = name or path.name
        if settings.local:
            path = store.snapshot_file(session["id"], run_id, path, name)
        store.register_file(session["id"], path, kind_of(name), run_id, name=name)
        store.event(run_id, "files", {"name": name})

    watcher = OutputWatcher(turn_dir, register) if settings.local else None

    def publish(path):
        path = Path(path).resolve()
        path.relative_to(turn_dir.resolve())
        if path.is_file() and not path.is_symlink() and path not in published:
            # Registered at once, so a later failure cannot hide the result.
            published.add(path)
            register(path)

    try:
        if settings.demo:
            # Explicit development-only demo: real EMT, no model or network.
            text = asyncio.run(demo_run(turn_dir, run["query"], ask, event))
            for name in ("copper.xyz", "copper_opt.traj"):
                publish(turn_dir / name)
        else:
            text = asyncio.run(run_local() if settings.local else run_agent())
        guard()
        text, pages = extract_pages(text)
        for number, page in enumerate(pages, 1):
            path = turn_dir / f"page_{run_id[:8]}_{number}.html"
            path.write_text(page, encoding="utf-8")
            if watcher is None:
                publish(path)
        if watcher:
            watcher.scan()
        # Display transcript paths as opaque relative names, not host paths.
        store.finish(run_id, "completed", text=safe_text(text))
    except RunStopped:
        pass  # The supervisor finalizes cancellation after joining the process.
    except Exception as exc:
        logger.exception("Web run %s failed", run_id)
        if watcher:
            try:
                watcher.scan()
            except OSError:  # Such as a full disk; report the first problem.
                logger.exception("Could not save the results of run %s", run_id)
        code, message = public_error(exc)
        if settings.local and code == "calculation_failed":
            message = f"{type(exc).__name__}: {safe_text(exc)}"[:2000]
        store.finish(
            run_id,
            "failed",
            error=message,
            error_code=code,
        )


def message_text(result) -> str:
    content = getattr(result, "content", result)
    if isinstance(content, list):
        return "\n".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    return str(content)


async def demo_run(turn_dir, query, ask, event):
    from ase import Atoms
    from ase.calculators.emt import EMT
    from ase.io import write
    from ase.optimize import BFGS

    if "confirm" in query.lower():
        await ask("Optimize this copper dimer with the EMT calculator?")
    event("tool_call_started", {"tool_name": "run_ase"})
    atoms = Atoms("Cu2", positions=[[0, 0, 0], [0, 0, 2.5]])
    atoms.calc = EMT()
    with BFGS(
        atoms, trajectory=str(turn_dir / "copper_opt.traj"), logfile=None
    ) as optimizer:
        optimizer.run(fmax=0.05, steps=10)
    write(str(turn_dir / "copper.xyz"), atoms)
    event("tool_call_finished", {"tool_name": "run_ase"})
    await asyncio.sleep(0.2)
    return f"Demo calculation complete. The copper dimer has a potential energy of **{atoms.get_potential_energy():.4f} eV** using EMT. Inspect the structure and optimization trajectory in Results."


def lock_file(handle):
    """Take a non-blocking exclusive lock, or raise OSError."""
    try:
        import fcntl
    except ImportError:  # Windows
        import msvcrt

        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


class Supervisor:
    """Bounded process scheduler with durable queued work and explicit recovery."""

    def __init__(self, store: Store, settings: Settings, secrets_for=None):
        self.store, self.settings = store, settings
        self.secrets_for = secrets_for or (lambda model: None)
        self.children = {}
        self.usage_checked = {}
        self.task = None

    async def start(self):
        # The service is intentionally single-process. Prevent a second API
        # instance from interrupting live runs or executing queued work twice.
        self.lock = open(self.store.root / "server.lock", "a")
        try:
            lock_file(self.lock)
        except OSError:
            self.lock.close()
            raise RuntimeError(
                "Only one API process may use this data directory."
            ) from None
        self.store.recover()
        self.task = asyncio.create_task(self.loop())

    async def stop(self):
        self.task.cancel()
        try:
            await self.task
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("Web scheduler stopped unexpectedly")
        for run_id, (process, _) in self.children.items():
            await asyncio.to_thread(self.terminate, process)
            self.store.finish(
                run_id,
                "interrupted",
                error="The server stopped. You can retry this request.",
                stopped=True,
            )
        self.lock.close()

    @staticmethod
    def kill_group(pid, force=False):
        """Signal a worker's group. Never signals the API's own group."""
        import signal

        if not hasattr(os, "killpg"):
            return
        try:
            os.killpg(pid, signal.SIGKILL if force else signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass  # Already gone, or stopped before it had its own group.

    @classmethod
    def terminate(cls, process):
        if process.is_alive():
            cls.kill_group(process.pid)
            process.terminate()
        process.join(timeout=2)
        # Calculators may ignore the first signal or outlive their worker.
        cls.kill_group(process.pid, force=True)
        if process.is_alive():
            process.kill()
            process.join()

    async def over_quota(self, run_id, owner):
        if (
            self.settings.local
            or time.monotonic() - self.usage_checked.get(run_id, 0) < USAGE_INTERVAL
        ):
            return False
        self.usage_checked[run_id] = time.monotonic()
        used = await asyncio.to_thread(self.store.owner_usage, owner)
        return used > self.settings.user_storage_limit

    async def loop(self):
        import multiprocessing

        context = multiprocessing.get_context("spawn")
        last_cleanup = 0
        while True:
            if (
                self.settings.retention_days
                and time.monotonic() - last_cleanup > 3600
            ):
                await asyncio.to_thread(
                    self.store.cleanup, self.settings.retention_days
                )
                last_cleanup = time.monotonic()
            for run_id, (process, started) in list(self.children.items()):
                row = self.store.one(
                    "SELECT r.*,s.owner FROM runs r JOIN sessions s ON s.id=r.session_id WHERE r.id=?",
                    (run_id,),
                )
                timed_out = time.monotonic() - started > self.settings.run_timeout
                waiting_expired = (
                    row["waiting_since"] is not None
                    and time.time() - row["waiting_since"]
                    > self.settings.clarification_timeout
                )
                cancelled = row["status"] == "cancelling"
                over_quota = await self.over_quota(run_id, row["owner"])
                if (
                    row["status"] in {"completed", "failed", "interrupted", "cancelled"}
                    or not process.is_alive()
                    or timed_out
                    or waiting_expired
                    or cancelled
                    or over_quota
                ):
                    await asyncio.to_thread(self.terminate, process)
                    self.store.finish(
                        run_id,
                        "cancelled" if cancelled else "interrupted",
                        error="The run was cancelled."
                        if cancelled
                        else "The clarification request expired."
                        if waiting_expired
                        else "Your workspace storage limit was reached."
                        if over_quota
                        else "The worker stopped or exceeded its time limit. You can retry.",
                        error_code="cancelled"
                        if cancelled
                        else "clarification_timeout"
                        if waiting_expired
                        else "storage_limit"
                        if over_quota
                        else "worker_interrupted",
                        stopped=True,
                    )
                    del self.children[run_id]
                    self.usage_checked.pop(run_id, None)
            for row in self.store.rows(
                "SELECT r.id,s.owner,s.model FROM runs r JOIN sessions s ON s.id=r.session_id WHERE r.status='queued' ORDER BY r.created"
            ):
                if len(self.children) >= self.settings.max_workers:
                    break
                if row["id"] in self.children:
                    continue
                with self.store.transaction() as db:
                    # Shared deployments run one conversation per user at a
                    # time, so nobody holds every worker while they wait.
                    limit = self.settings.max_user_runs if self.settings.local else 1
                    busy = db.execute(
                        "SELECT count(*) FROM runs r JOIN sessions s ON s.id=r.session_id WHERE s.owner=? AND r.status IN ('running','waiting_for_input','cancelling')",
                        (row["owner"],),
                    ).fetchone()[0]
                    if busy >= limit:
                        continue
                    # Claim before spawning, so cancellation cannot race dispatch.
                    if not db.execute(
                        "UPDATE runs SET status='running' WHERE id=? AND status='queued'",
                        (row["id"],),
                    ).rowcount:
                        continue
                process = context.Process(
                    target=execute_run,
                    args=(
                        str(self.store.root),
                        row["id"],
                        self.settings.model_dump(),
                        os.getpid(),
                        self.secrets_for(row["model"]),
                    ),
                    # Daemonic processes may not start the pools that local
                    # calculation backends need. stop() ends these instead.
                    daemon=False,
                )
                try:
                    process.start()
                except Exception:
                    logger.exception("Could not start web worker %s", row["id"])
                    self.store.finish(
                        row["id"],
                        "failed",
                        error="The server could not start a calculation worker. Please retry.",
                        stopped=True,
                    )
                    continue
                self.children[row["id"]] = (process, time.monotonic())
            await asyncio.sleep(0.2)
