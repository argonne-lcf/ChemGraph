"""One list of jobs from every machine the user can reach.

Each source is polled only while someone is looking at the Jobs screen. The
last known state is kept in the web database, so an unreachable machine shows
when it was last seen instead of an empty list.
"""

from __future__ import annotations

import json
import logging
import re
import shlex
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

ACTIVE = {"queued", "running"}
REFRESH = 20  # Seconds a successful answer stays fresh.
KEEP_FINISHED = 14 * 86400
ALCF_MACHINES = ("polaris", "aurora", "crux")
_HOST = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._@-]{0,200}")
_JOB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._\[\]-]{0,120}")
_PBS_ID = re.compile(r"(?<![\w.])\d{4,10}(?:\[\d*\])?\.[A-Za-z][\w-]*(?:\.[\w-]+)*")
_BATCH_ID = re.compile(r"batch_id\W{1,6}([0-9a-f]{12})\b")

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, source TEXT NOT NULL, data TEXT NOT NULL,
    state TEXT NOT NULL, seen REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS job_links (
    native_id TEXT PRIMARY KEY, run_id TEXT NOT NULL
);
"""


class SourceError(RuntimeError):
    """A reason a machine could not be read that is safe to show."""

    def __init__(self, message, code="unreachable"):
        super().__init__(message)
        self.code = code


def job_ids(text: str) -> set[str]:
    """Scheduler and batch IDs mentioned in a tool result."""
    return {*_PBS_ID.findall(text), *_BATCH_ID.findall(text)}


def _iso(value) -> str | None:
    """Normalize an epoch or scheduler timestamp to ISO 8601."""
    if value in (None, ""):
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, timezone.utc).isoformat()
    for parse in (
        datetime.fromisoformat,
        lambda text: datetime.strptime(text, "%a %b %d %H:%M:%S %Y"),
    ):
        try:
            return parse(str(value)).astimezone(timezone.utc).isoformat()
        except ValueError:
            continue
    return None


def _seconds(text) -> int | None:
    """Parse ``[days-]HH:MM:SS`` or a number of seconds."""
    if isinstance(text, (int, float)):
        return int(text)
    match = re.fullmatch(r"(?:(\d+)-)?(\d+):(\d+)(?::(\d+))?", str(text or "").strip())
    if not match:
        return None
    days, a, b, c = (int(part or 0) for part in match.groups())
    if match[4] is None:  # Slurm prints MM:SS for short jobs.
        return days * 86400 + a * 60 + b
    return days * 86400 + a * 3600 + b * 60 + c


def job(source, machine, native_id, state, **fields) -> dict:
    return {
        "id": f"{source}:{native_id}",
        "source": source,
        "machine": machine,
        "native_id": native_id,
        "name": fields.pop("name", None) or f"Job {native_id.split('.')[0]}",
        "state": state,
        "detail": "",
        "queue": None,
        "submitted": None,
        "started": None,
        "elapsed": None,
        "walltime": None,
        "progress": None,
        "can_cancel": state in ACTIVE,
        **fields,
    }


class Source:
    """One place jobs run. ``list`` may block; it always runs in a thread."""

    id = ""
    via = ""

    def list(self) -> list[dict]:
        raise NotImplementedError

    def cancel(self, native_id: str) -> None:
        raise SourceError("Jobs here can't be cancelled from ChemGraph.")

    def output(self, native_id: str) -> str:
        return ""


class AlcfSource(Source):
    """Polaris, Aurora or Crux through the ALCF Facility API."""

    via = "ALCF job service"
    STATES = {
        "new": "queued",
        "queued": "queued",
        "held": "queued",
        "active": "running",
        "completed": "done",
        "failed": "failed",
        "canceled": "cancelled",
    }

    def __init__(self, machine: str, owner: str, client=None):
        self.id, self.machine, self.owner = f"alcf-{machine}", machine.title(), owner
        self._name, self._client = machine, client

    @property
    def client(self):
        if self._client is None:
            from chemgraph.tools.alcf_iri_core import IRIClient

            self._client = IRIClient()
        return self._client

    def _call(self, function):
        from chemgraph.tools.alcf_iri_core import (
            IRIAuthenticationRequired,
            IRIRequestError,
        )

        try:
            return function(self.client.resolve_resource(self._name))
        except IRIAuthenticationRequired:
            raise SourceError("Your ALCF sign-in has expired.", "sign_in") from None
        except IRIRequestError as exc:
            if exc.status_code == 401:
                raise SourceError("Your ALCF sign-in has expired.", "sign_in") from None
            if exc.status_code == 403:
                raise SourceError("Your account can't use this machine.") from None
            raise SourceError(
                f"The ALCF job service answered with error {exc.status_code}."
            ) from None
        except Exception:
            logger.warning("ALCF job service failed", exc_info=True)
            raise SourceError("Can't reach the ALCF job service.") from None

    def list(self):
        found = {}
        for historical in (True, False):  # Current state replaces history.
            page = self._call(
                lambda resource: self.client.jobs(
                    resource,
                    historical=historical,
                    limit=50,
                    filters={"owner": self.owner},
                    include_spec=True,
                )
            )
            for item in page if isinstance(page, list) else []:
                native = str(item.get("id") or "")
                if not native:
                    continue
                status = item.get("status") or {}
                spec = item.get("job_spec") or {}
                attributes = spec.get("attributes") or {}
                state = self.STATES.get(str(status.get("state")).lower(), "unknown")
                code = status.get("exit_code")
                if state == "done" and code not in (None, 0):
                    state = "failed"
                found[native] = job(
                    self.id,
                    self.machine,
                    native,
                    state,
                    name=spec.get("name"),
                    detail=str(status.get("message") or "")
                    or (f"Exit code {code}" if state == "failed" and code else ""),
                    queue=attributes.get("queue_name"),
                    walltime=_seconds(attributes.get("duration")),
                )
        return list(found.values())

    def cancel(self, native_id):
        self._call(lambda resource: self.client.cancel(resource, native_id))


class SshSource(Source):
    """A PBS or Slurm cluster, using the user's own SSH configuration."""

    # qstat cannot combine -u with -f, so list this user's recent IDs first.
    QSTAT = (
        "command -v qstat >/dev/null || { echo 'qstat was not found' >&2; exit 3; }; "
        'ids=$(qstat -x -u "$USER" | awk \'/^[0-9]/{split($1,a,"."); print a[1]}\' '
        "| tail -n 60); "
        'if [ -n "$ids" ]; then qstat -x -f -F json $ids; else echo "{}"; fi'
    )
    PBS = {
        "Q": "queued", "H": "queued", "W": "queued", "T": "queued", "M": "queued",
        "R": "running", "E": "running", "B": "running", "S": "queued",
        "F": "done", "X": "done",
    }  # fmt: skip
    SLURM = {
        "PENDING": "queued", "CONFIGURING": "queued", "SUSPENDED": "queued",
        "RUNNING": "running", "COMPLETING": "running", "COMPLETED": "done",
        "CANCELLED": "cancelled", "FAILED": "failed", "TIMEOUT": "failed",
        "OUT_OF_MEMORY": "failed", "NODE_FAIL": "failed",
    }  # fmt: skip

    def __init__(self, name: str, host: str, scheduler: str, run=subprocess.run):
        if not _HOST.fullmatch(host) or scheduler not in {"pbs", "slurm"}:
            raise ValueError("Use an SSH host name and a PBS or Slurm scheduler.")
        self.id, self.machine = f"ssh-{host}", name
        self.host, self.scheduler, self._run = host, scheduler, run
        self.via = "SSH"

    def _ssh(self, command: str) -> str:
        try:
            # BatchMode never prompts: passwords and codes stay in a terminal.
            done = self._run(
                [
                    "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
                    self.host, command,
                ],
                capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL,
            )  # fmt: skip
        except FileNotFoundError:
            raise SourceError("SSH is not installed on this computer.") from None
        except subprocess.TimeoutExpired:
            raise SourceError(f"{self.machine} did not answer in time.") from None
        if done.returncode == 255:
            reason = (done.stderr or "").lower()
            if "permission denied" in reason or "authentication" in reason:
                raise SourceError(
                    f"Open a terminal and run: ssh {self.host}. Then try again.",
                    "sign_in",
                )
            if "host key" in reason:
                raise SourceError(
                    f"Accept the host key first. In a terminal, run: ssh {self.host}"
                )
            raise SourceError(f"Can't reach {self.machine}. Check the VPN.")
        if done.returncode:
            line = (done.stderr or "").strip().splitlines()
            raise SourceError(f"{self.machine}: {line[-1][:200] if line else 'error'}")
        return done.stdout

    def list(self):
        if self.scheduler == "slurm":
            rows = self._ssh("squeue --me -h -o '%i|%T|%M|%l|%P|%V|%r|%j'")
            jobs = []
            for row in rows.splitlines():
                parts = row.split("|", 7)
                if len(parts) < 8:
                    continue
                native, state, used, limit, queue, submitted, reason, name = parts
                jobs.append(
                    job(
                        self.id,
                        self.machine,
                        native,
                        self.SLURM.get(state, "unknown"),
                        name=name,
                        queue=queue,
                        elapsed=_seconds(used),
                        walltime=_seconds(limit),
                        submitted=_iso(submitted),
                        detail="" if reason in {"None", ""} else reason,
                    )
                )
            return jobs
        text = self._ssh(f"bash -lc {shlex.quote(self.QSTAT)}")
        try:
            records = json.loads(text, strict=False).get("Jobs") or {}
        except ValueError:
            raise SourceError(f"{self.machine} gave an unexpected qstat answer.") from None
        jobs = []
        for native, item in records.items():
            state = self.PBS.get(item.get("job_state"), "unknown")
            code = item.get("Exit_status")
            if state == "done" and code not in (None, 0, "0"):
                state = "failed"
            used = item.get("resources_used") or {}
            limits = item.get("Resource_List") or {}
            jobs.append(
                job(
                    self.id,
                    self.machine,
                    native,
                    state,
                    name=str(item.get("Job_Name") or ""),
                    queue=item.get("queue"),
                    submitted=_iso(item.get("qtime") or item.get("ctime")),
                    started=_iso(item.get("stime")),
                    elapsed=_seconds(used.get("walltime")),
                    walltime=_seconds(limits.get("walltime")),
                    detail=str(item.get("comment") or "")[:300],
                )
            )
        return jobs

    def cancel(self, native_id):
        if not _JOB_ID.fullmatch(native_id):
            raise SourceError("Invalid job ID.")
        self._ssh(f"{'qdel' if self.scheduler == 'pbs' else 'scancel'} '{native_id}'")


class TrackerSource(Source):
    """Ensembles started by ChemGraph's HPC tools (Globus Compute, Parsl)."""

    id, via, machine = "ensembles", "Globus Compute", "Globus Compute"
    STATES = {
        "pending": "queued",
        "running": "running",
        "completed": "done",
        "partial": "failed",
        "failed": "failed",
    }

    def __init__(self, directory: Path):
        self.directory = directory

    def _tracker(self, path):
        from chemgraph.execution.job_tracker import JobTracker

        tracker = JobTracker(path)
        # The tool server owns this file. Read it, but never write it back.
        tracker._persist_file = None
        return tracker

    def _files(self):
        return sorted(self.directory.glob("*_jobs.json"))

    def list(self):
        jobs = []
        for path in self._files():
            for batch in self._tracker(path).list_batches():
                if "error" in batch:
                    continue
                total, failed = batch["total_tasks"], batch["failed_tasks"]
                done = batch["completed_tasks"]
                state = self.STATES.get(batch["status"], "unknown")
                jobs.append(
                    job(
                        self.id,
                        self.machine,
                        batch["batch_id"],
                        state,
                        name=batch["tool_name"].replace("_", " "),
                        submitted=_iso(batch["submitted_at"]),
                        # The futures belong to the tool server's process.
                        can_cancel=False,
                        progress={"done": done, "failed": failed, "total": total},
                        detail=f"{failed} of {total} failed" if failed else "",
                    )
                )
        return jobs


class JobBoard:
    """Merge every source with the cached state of earlier polls."""

    def __init__(self, store, sources):
        self.store, self.sources = store, sources
        self.status: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._busy: set[str] = set()
        self._cancelled: set[str] = set()
        self._pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="jobs")
        with store.connect() as db:
            db.executescript(SCHEMA)

    def close(self):
        self._pool.shutdown(wait=False, cancel_futures=True)

    def refresh(self, force=False, wait: float = 0) -> None:
        """Start polling stale sources; optionally wait for quick answers."""
        now, started = time.time(), []
        for source in self.sources():
            with self._lock:
                checked = self.status.get(source.id, {}).get("checked", 0)
                if source.id in self._busy or (not force and now - checked < REFRESH):
                    continue
                self._busy.add(source.id)
            started.append(self._pool.submit(self._poll, source))
        deadline = time.monotonic() + wait
        for future in started:
            try:
                future.result(timeout=max(0, deadline - time.monotonic()))
            except TimeoutError:
                break

    def _poll(self, source: Source) -> None:
        now = time.time()
        previous = self.status.get(source.id, {})
        state = {"checked": now, "seen": previous.get("seen"), "error": None}
        try:
            jobs = source.list()
            self._save(source.id, jobs, now)
            state.update(seen=now, code=None)
        except SourceError as exc:
            state.update(error=str(exc), code=exc.code)
        except Exception:
            logger.exception("Could not list jobs from %s", source.id)
            state.update(error="Could not read this machine's jobs.", code="error")
        finally:
            with self._lock:
                self.status[source.id] = state
                self._busy.discard(source.id)

    def _save(self, source_id: str, jobs: list[dict], now: float) -> None:
        with self.store.transaction() as db:
            for item in jobs:
                db.execute(
                    "INSERT INTO jobs VALUES (?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
                    "data=excluded.data,state=excluded.state,"
                    # A finished job keeps the time it was first seen finished.
                    "seen=CASE WHEN jobs.state=excluded.state AND excluded.state NOT IN "
                    "('queued','running') THEN jobs.seen ELSE excluded.seen END",
                    (item["id"], source_id, json.dumps(item), item["state"], now),
                )
            listed = {item["id"] for item in jobs}
            for row in db.execute(
                "SELECT id,data FROM jobs WHERE source=? AND state IN ('queued','running')",
                (source_id,),
            ).fetchall():
                if row["id"] in listed:
                    continue
                # Schedulers forget finished jobs. Leaving the queue is not
                # proof of success, so say only what is known.
                state, detail = "ended", "No longer in the queue. Check its output."
                if row["id"] in self._cancelled:
                    state, detail = "cancelled", ""
                    self._cancelled.discard(row["id"])
                item = {
                    **json.loads(row["data"]),
                    "state": state,
                    "can_cancel": False,
                    "detail": detail,
                }
                db.execute(
                    "UPDATE jobs SET data=?,state=?,seen=? WHERE id=?",
                    (json.dumps(item), state, now, row["id"]),
                )
            db.execute(
                "DELETE FROM jobs WHERE state NOT IN ('queued','running') AND seen<?",
                (now - KEEP_FINISHED,),
            )

    def machines(self) -> list[dict]:
        return [
            {
                "id": source.id,
                "name": source.machine,
                "via": source.via,
                **{"seen": None, "error": None, "code": None, "checked": None},
                **self.status.get(source.id, {}),
                "busy": source.id in self._busy,
            }
            for source in self.sources()
        ]

    def jobs(self) -> list[dict]:
        known = {source.id: source for source in self.sources()}
        rows = self.store.rows(
            "SELECT j.*,l.run_id,r.session_id,s.title FROM jobs j "
            "LEFT JOIN job_links l ON l.native_id=substr(j.id,length(j.source)+2) "
            "LEFT JOIN runs r ON r.id=l.run_id LEFT JOIN sessions s ON s.id=r.session_id "
            "ORDER BY j.seen DESC"
        )
        found = []
        for row in rows:
            source = known.get(row["source"])
            item = json.loads(row["data"])
            found.append(
                {
                    **item,
                    "via": source.via if source else "",
                    "can_cancel": bool(source) and item["can_cancel"],
                    "seen": row["seen"],
                    "session_id": row["session_id"],
                    "conversation": row["title"],
                }
            )
        order = {"running": 0, "queued": 1}
        return sorted(found, key=lambda item: order.get(item["state"], 2))

    def cancel(self, job_id: str) -> None:
        row = self.store.one("SELECT * FROM jobs WHERE id=?", (job_id,))
        source = next(
            (item for item in self.sources() if row and item.id == row["source"]), None
        )
        if source is None:
            raise SourceError("This job's machine is not connected.")
        source.cancel(json.loads(row["data"])["native_id"])
        self._cancelled.add(job_id)
        self.refresh(force=True, wait=5)
