"""Single-user local mode: providers, credentials and full-tool agents.

``chemgraph ui --react`` runs the web API on the user's own computer. It uses
the CLI's configuration file, session history and tools, so nothing here is
available to a hosted deployment.
"""

from __future__ import annotations

import json
import os
import secrets
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HOME = Path("~/.chemgraph")
WORKFLOWS = ("single_agent", "multi_agent")
_SERVICE = "chemgraph"


def workflows() -> list[str]:
    from ui.deepagent_policy import deep_agent_enabled

    return [*WORKFLOWS, *(("deep_agent",) if deep_agent_enabled() else ())]


def write_private(path: Path, text: str) -> None:
    """Atomically write a file that only its owner can read."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as output:
            output.write(text)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


class Credentials:
    """API keys in the system keychain, or a private file when there is none."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._keyring = self._system_keyring()

    @staticmethod
    def _system_keyring():
        try:
            import keyring
            from keyring.backends import fail

            backend = keyring.get_keyring()
            if isinstance(backend, fail.Keyring) or backend.priority <= 0:
                return None
            return keyring
        except Exception:
            return None

    @property
    def location(self) -> str:
        return "your system keychain" if self._keyring else str(self.path)

    def _file(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def get(self, name: str) -> str | None:
        if self._keyring:
            try:
                if value := self._keyring.get_password(_SERVICE, name):
                    return value
            except Exception:
                pass  # A locked keychain must not hide a key saved in the file.
        return self._file().get(name)

    def set(self, name: str, value: str) -> None:
        with self._lock:
            if self._keyring:
                try:
                    self._keyring.set_password(_SERVICE, name, value)
                    return
                except Exception:
                    self._keyring = None
            write_private(self.path, json.dumps({**self._file(), name: value}))

    def delete(self, name: str) -> None:
        with self._lock:
            if self._keyring:
                try:
                    self._keyring.delete_password(_SERVICE, name)
                except Exception:
                    pass  # Not stored there.
            data = self._file()
            if data.pop(name, None) is not None:
                write_private(self.path, json.dumps(data))


class LocalProviders:
    """Readiness and model lists for every provider the classic UI supports."""

    def __init__(self, root: Path):
        self.credentials = Credentials(root / "credentials.json")
        # Usernames and server addresses entered in Connections. They are kept
        # apart from config.toml, which in a checkout is a tracked file.
        self._overrides = root / "providers.json"
        self._lock = threading.Lock()
        self._codex = (0.0, None)
        self._servers: dict[str, tuple[float, list[str] | None]] = {}

    # -- configuration -------------------------------------------------------
    def _saved(self) -> dict:
        try:
            data = json.loads(self._overrides.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def config(self) -> dict:
        """The CLI's configuration, with what was entered in Connections on top."""
        from ui.config import default_config_path, get_default_config, load_config

        path = default_config_path()
        # Reading the page must not create a configuration file.
        config = load_config(path) if os.path.exists(path) else get_default_config()
        api = config.setdefault("api", {})
        for section, values in self._saved().items():
            api[section] = {**api.get(section, {}), **values}
        return config

    def update_config(self, section: str, key: str, value: str) -> None:
        with self._lock:
            data = self._saved()
            data.setdefault(section, {})[key] = value
            write_private(self._overrides, json.dumps(data))
        self._servers.clear()

    # -- readiness -----------------------------------------------------------
    def key(self, info) -> tuple[str | None, str]:
        """Return a provider key and where it came from; saved keys win."""
        if not info.env_var:
            return None, ""
        if value := self.credentials.get(info.env_var):
            return value, "saved"
        value = os.getenv(info.env_var, "").strip()
        return (value, "environment") if value else (None, "")

    def codex_status(self, *, refresh=False):
        # A lookup starts the Codex runtime, so repeat it only on request.
        from ui import codex_auth

        checked, status = self._codex
        if refresh or status is None or time.monotonic() - checked > 600:
            if refresh:
                codex_auth.invalidate_status_cache()
            status = codex_auth.account_status()
            self._codex = (time.monotonic(), status)
        return status

    def status(self, info, config: dict | None = None) -> tuple[bool, str]:
        from ui import providers

        if info.auth_kind == "api_key":
            _, source = self.key(info)
            if source == "saved":
                return True, "API key saved"
            if source:
                return True, f"Uses ${info.env_var} from your environment"
            return False, "Needs an API key"
        if info.auth_kind == "codex":
            status = self.codex_status()
            return status.ready, status.detail
        config = config or self.config()
        if info.auth_kind == "none":
            url = self._server_url(info, config)
            if self.server_models(url) is None:
                return False, f"Not running at {url}"
            return True, f"Running at {url}"
        ready = providers.provider_status(info, config)
        return ready.ready, ready.detail

    @staticmethod
    def _server_url(info, config: dict) -> str:
        section = config.get("api", {}).get(info.config_section or "", {})
        return str(section.get("base_url") or "").rstrip("/")

    def server_models(self, url: str, key: str | None = None) -> list[str] | None:
        """Ask an OpenAI-compatible server for its models; None if unreachable."""
        checked, models = self._servers.get(url, (0.0, None))
        if checked and time.monotonic() - checked < 30:
            return models
        models = None
        if url.startswith(("http://", "https://")):
            request = urllib.request.Request(f"{url}/models")
            if key:
                request.add_header("Authorization", f"Bearer {key}")
            try:
                with urllib.request.urlopen(request, timeout=2) as response:
                    listed = json.loads(response.read(1_000_000)).get("data") or []
                models = [str(item["id"]) for item in listed if item.get("id")][:200]
            except urllib.error.HTTPError:
                models = []  # It answered, but does not list models.
            except (OSError, ValueError, AttributeError, TypeError):
                models = None
        self._servers[url] = (time.monotonic(), models)
        return models

    def catalog(self) -> list[dict]:
        """Selectable models grouped by provider, usable providers first."""
        from ui import providers

        config = self.config()
        groups = []
        for info in providers.PROVIDERS:
            ready, detail = self.status(info, config)
            models = list(providers.provider_models(info)) if ready else []
            if ready and info.auth_kind == "endpoint":
                listed = self.server_models(
                    self._server_url(info, config), self.key(info)[0]
                )
                models += [
                    name
                    for name in listed or []
                    if name not in models
                    and providers.provider_for_model(name) == info
                ]
            default = providers.default_model_for(info)
            groups.append(
                {
                    "id": info.id,
                    "label": info.label,
                    "ready": ready,
                    "detail": detail,
                    "models": models,
                    "default": default if default in models else None,
                }
            )
        return sorted(groups, key=lambda group: not group["ready"])

    def default_model(self) -> str:
        return str(self.config().get("general", {}).get("model") or "gpt-4o-mini")

    def model_status(self, model: str) -> dict:
        from ui.providers import provider_for_model

        info = provider_for_model(model)
        if info is None:
            return {
                "configured": False,
                "code": "unknown_model",
                "message": "Choose a model.",
            }
        ready, detail = self.status(info)
        return {
            "configured": ready,
            "code": "configured" if ready else "missing_credentials",
            "message": detail
            if ready
            else f"{info.label} is not connected. Open Connections to set it up.",
        }

    def secrets_for(self, model: str) -> dict:
        """Credentials handed to one worker: only those of its own provider."""
        from ui.providers import provider_for_model

        info = provider_for_model(model)
        value, _ = self.key(info) if info else (None, "")
        return {info.env_var: value} if value and info.auth_kind != "argo" else {}


def local_agent(session: dict, *, root: Path, memory, log_dir, ask, event):
    """Build the same agent the CLI and Streamlit would, for one web run."""
    from chemgraph.agent.llm_agent import ChemGraph
    from chemgraph.utils.config_utils import (
        get_argo_user_from_nested_config,
        get_base_url_for_model_from_nested_config,
    )
    from ui.deepagent_policy import build_deepagent_options

    config = LocalProviders(root).config()
    general = config.get("general", {})
    model, workflow = session["model"], session["workflow"]
    if model.startswith("alcf:"):
        from ui.alcf_auth import ensure_access_token

        ensure_access_token()
    return ChemGraph(
        model_name=model,
        workflow_type=workflow,
        base_url=get_base_url_for_model_from_nested_config(model, config),
        argo_user=get_argo_user_from_nested_config(config) or os.getenv("ARGO_USER"),
        generate_report=bool(general.get("report")),
        recursion_limit=int(general.get("recursion_limit") or 200),
        return_option="last_message",
        human_supervised=workflow != "deep_agent",
        human_input_handler=ask,
        on_event=event,
        session_store=memory,
        log_dir=str(log_dir),
        **build_deepagent_options(
            workflow,
            general.get("deepagent_workspace") or None,
            general.get("deepagent_skills") or None,
            general.get("deepagent_discover_skills", True),
            general.get("tools"),
        ),
    )


def access_token(data_dir: Path) -> str:
    """Reuse one token per computer so bookmarks and open tabs keep working."""
    path = data_dir / "access_token"
    try:
        token = path.read_text(encoding="utf-8").strip()
    except OSError:
        token = ""
    if len(token) < 32:
        token = secrets.token_urlsafe(32)
        write_private(path, token)
    return token


def local_settings(port: int, data_dir: Path | None = None, **overrides):
    import getpass

    from chemgraph.api.settings import Settings

    root = (data_dir or HOME / "web").expanduser()
    values = dict(
        local=True,
        data_dir=root,
        public_origin=f"http://localhost:{port}",
        dev_user=getpass.getuser(),
        access_token=access_token(root),
        session_db=str(HOME.expanduser() / "sessions.db"),
        max_workers=8,
        max_user_runs=8,
        # Long local calculations and unanswered approvals are normal here.
        run_timeout=30 * 86400,
        clarification_timeout=30 * 86400,
        user_storage_limit=1 << 50,
        upload_limit=512 * 1024 * 1024,
        retention_days=0,
    )
    return Settings(**{**values, **overrides})
