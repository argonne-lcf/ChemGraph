"""Sign-ins, API keys and machines for the person using local mode."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from chemgraph.api.jobs import (
    ALCF_MACHINES,
    AlcfSource,
    SshSource,
    TrackerSource,
)
from chemgraph.api.local import HOME, LocalProviders, write_private


class ConnectionProblem(ValueError):
    """A problem with a connection that is safe to show."""


def _item(id, group, name, state, detail, **fields):
    # state: ready | action (needs the user) | off (optional, not set up)
    return {"id": id, "group": group, "name": name, "state": state, "detail": detail, **fields}


class Connections:
    def __init__(self, providers: LocalProviders, root: Path):
        self.providers = providers
        self.path = root / "machines.json"
        self._flows: dict = {}
        self._lock = threading.Lock()

    # -- machines ------------------------------------------------------------
    def _settings(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        return {"alcf_user": "", "machines": [], **(data if isinstance(data, dict) else {})}

    def _save(self, **changes) -> None:
        with self._lock:
            write_private(self.path, json.dumps({**self._settings(), **changes}))

    def add_machine(self, name: str, host: str, scheduler: str) -> None:
        try:
            SshSource(name, host, scheduler)
        except ValueError as exc:
            raise ConnectionProblem(str(exc)) from None
        machines = [m for m in self._settings()["machines"] if m["host"] != host]
        self._save(
            machines=[*machines, {"name": name, "host": host, "scheduler": scheduler}]
        )

    def remove_machine(self, host: str) -> None:
        self._save(
            machines=[m for m in self._settings()["machines"] if m["host"] != host]
        )

    def set_alcf_user(self, user: str) -> None:
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", user):
            raise ConnectionProblem("Enter your ALCF username.")
        self._save(alcf_user=user)

    def sources(self) -> list:
        settings, found = self._settings(), []
        if settings["alcf_user"] and self.alcf_state()[0] != "off":
            found += [AlcfSource(m, settings["alcf_user"]) for m in ALCF_MACHINES]
        directory = HOME.expanduser()
        if any(directory.glob("*_jobs.json")):
            found.append(TrackerSource(directory))
        for machine in settings["machines"]:
            try:
                found.append(SshSource(**machine))
            except (TypeError, ValueError):
                continue  # Edited by hand into something unusable.
        return found

    # -- status --------------------------------------------------------------
    @staticmethod
    def alcf_state() -> tuple[str, str]:
        from chemgraph.tools import alcf_iri_core as iri

        record = iri._load_iri_tokens()
        if record.get("refresh_token"):
            return "ready", "Signed in"
        try:
            remaining = float(record.get("expires_at_seconds") or 0) - time.time()
        except (TypeError, ValueError):
            remaining = 0
        if record.get("access_token") and remaining > 60:
            return "ready", f"Signed in for {remaining / 3600:.0f} more hours"
        if os.getenv("ALCF_API_TOKEN"):
            return "ready", "Uses $ALCF_API_TOKEN from your environment"
        if record:
            return "action", "Your sign-in has expired"
        return "off", "Lists and cancels your jobs on Polaris, Aurora and Crux"

    @staticmethod
    def _transfer_state() -> tuple[str, str]:
        from chemgraph.execution import globus_transfer as transfer

        client = transfer._DEFAULT_CLIENT_ID
        if transfer._token_file(client).exists():
            return "ready", "Signed in"
        return "off", f"In a terminal, run: {transfer._login_command(client)}"

    @staticmethod
    def _compute_state() -> tuple[str, str]:
        if importlib.util.find_spec("globus_compute_sdk") is None:
            return "off", "In a terminal, run: pip install 'chemgraph[globus_compute]'"
        store = Path("~/.globus_compute/storage.db").expanduser()
        if store.exists():
            return "ready", "Uses the sign-in saved on this computer"
        return "off", "In a terminal, run: globus-compute-endpoint login"

    def list(self, job_status: dict | None = None) -> dict:
        from ui import providers as catalog

        config = self.providers.config()
        items = []
        for info in catalog.PROVIDERS:
            ready, detail = self.providers.status(info, config)
            section = config.get("api", {}).get(info.config_section or "", {})
            saved = info.auth_kind == "api_key" and self.providers.key(info)[1] == "saved"
            items.append(
                _item(
                    info.id,
                    "models",
                    info.label.replace("Codex (ChatGPT subscription)", "ChatGPT plan"),
                    "ready" if ready else "off",
                    detail,
                    # Nothing to press until its package is installed.
                    kind="terminal" if "not installed" in detail else info.auth_kind,
                    help=info.help_text,
                    env_var=info.env_var,
                    value=self._value(info, section),
                    removable=saved
                    or (ready and info.auth_kind in {"globus", "codex"}),
                )
            )
        settings = self._settings()
        state, detail = self.alcf_state()
        expired = any(
            status.get("code") == "sign_in"
            for source, status in (job_status or {}).items()
            if source.startswith("alcf-")
        )
        if state == "ready" and expired:
            state, detail = "action", "Your sign-in has expired"
        if state == "ready" and not settings["alcf_user"]:
            state, detail = "action", "Add your ALCF username to list your jobs"
        items.append(
            _item(
                "alcf-jobs", "computing", "ALCF job service", state, detail,
                kind="globus", value=settings["alcf_user"], removable=state != "off",
            )
        )  # fmt: skip
        for id, name, status in (
            ("globus-compute", "Globus Compute", self._compute_state()),
            ("globus-transfer", "Globus Transfer", self._transfer_state()),
        ):
            items.append(_item(id, "computing", name, *status, kind="terminal"))
        for machine in settings["machines"]:
            status = (job_status or {}).get(f"ssh-{machine['host']}", {})
            error = status.get("error")
            items.append(
                _item(
                    f"ssh-{machine['host']}", "computing", machine["name"],
                    "action" if error else "ready",
                    error
                    or ("Connected" if status.get("seen") else "Not checked yet"),
                    kind="ssh", value=machine["host"], removable=True,
                )
            )  # fmt: skip
        return {"items": items, "stored_in": self.providers.credentials.location}

    @staticmethod
    def _value(info, section):
        if info.auth_kind == "argo":
            return section.get("argo_user", "")
        if info.auth_kind in {"endpoint", "none"}:
            return section.get("base_url", "")
        return None

    # -- values --------------------------------------------------------------
    def set_value(self, provider_id: str, value: str) -> None:
        from ui.providers import get_provider

        value = value.strip()
        if provider_id == "alcf-jobs":
            return self.set_alcf_user(value)
        info = get_provider(provider_id)
        if info is None:
            raise ConnectionProblem("Unknown connection.")
        if info.auth_kind == "api_key":
            if len(value) < 8 or any(c.isspace() for c in value):
                raise ConnectionProblem("That doesn't look like an API key.")
            self.providers.credentials.set(info.env_var, value)
        elif info.auth_kind == "argo":
            if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", value):
                raise ConnectionProblem("Enter your Argonne username.")
            self.providers.update_config("argo", "argo_user", value)
        elif info.auth_kind in {"endpoint", "none"}:
            parsed = urlsplit(value)
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username
                or parsed.password
            ):
                raise ConnectionProblem("Enter a web address that starts with http.")
            self.providers.update_config(info.config_section, "base_url", value)
        else:
            raise ConnectionProblem("Use the sign-in button for this connection.")

    def remove(self, connection_id: str) -> None:
        from ui.providers import get_provider

        if connection_id.startswith("ssh-"):
            return self.remove_machine(connection_id.removeprefix("ssh-"))
        if connection_id == "alcf-jobs":
            from chemgraph.tools import alcf_iri_core as iri

            Path(iri._TOKENS_PATH).unlink(missing_ok=True)
            os.environ.pop("ALCF_API_TOKEN", None)
            return None
        info = get_provider(connection_id)
        if info is None:
            raise ConnectionProblem("Unknown connection.")
        if info.auth_kind == "api_key":
            self.providers.credentials.delete(info.env_var)
        elif info.auth_kind == "globus":
            from ui import alcf_auth

            alcf_auth.logout()
        elif info.auth_kind == "codex":
            from ui import codex_auth

            ok, message = codex_auth.logout()
            self.providers.codex_status(refresh=True)
            if not ok:
                raise ConnectionProblem(message)
        return None

    # -- sign-in -------------------------------------------------------------
    def start(self, connection_id: str) -> dict:
        """Begin a sign-in. ``code`` is typed at the URL; else one is pasted back."""
        if connection_id == "codex":
            from ui import codex_auth

            if previous := self._flows.pop("codex", None):
                previous.cancel()
            try:
                login = codex_auth.start_device_login()
            except RuntimeError as exc:
                raise ConnectionProblem(str(exc)) from None
            self._flows["codex"] = login
            return {"url": login.url, "code": login.code}
        if connection_id == "alcf":
            from ui import alcf_auth

            self._flows["alcf"], url = alcf_auth.start_login()
            return {"url": url, "code": None}
        if connection_id == "alcf-jobs":
            from chemgraph.tools import alcf_iri_core as iri

            return {"url": iri._start_reauth()["url"], "code": None}
        raise ConnectionProblem("This connection has no sign-in here.")

    def finish(self, connection_id: str, code: str) -> dict:
        """Complete a sign-in, or report whether a device code was accepted."""
        try:
            if connection_id == "codex":
                login = self._flows.get("codex")
                if login is None:
                    raise ConnectionProblem("Start the sign-in again.")
                if not login.finished:
                    return {"done": False}
                self._flows.pop("codex", None)
                if not login.succeeded:
                    raise ConnectionProblem(login.output or "Sign-in was not completed.")
                self.providers.codex_status(refresh=True)
            elif connection_id == "alcf":
                from ui import alcf_auth

                client = self._flows.get("alcf")
                if client is None:
                    raise ConnectionProblem("Start the sign-in again.")
                alcf_auth.complete_login(client, code)
                self._flows.pop("alcf", None)
            elif connection_id == "alcf-jobs":
                from chemgraph.tools import alcf_iri_core as iri

                iri._complete_reauth(code)
            else:
                raise ConnectionProblem("This connection has no sign-in here.")
        except RuntimeError:
            # Globus errors can quote the one-time code; do not repeat them.
            raise ConnectionProblem(
                "Globus did not accept that code. Codes work once and expire "
                "quickly, so start the sign-in again."
            ) from None
        return {"done": True}

    def close(self) -> None:
        if login := self._flows.pop("codex", None):
            login.cancel()
