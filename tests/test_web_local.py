"""Local mode: access, history, connections, jobs, results and approvals."""

import json
import os
import subprocess
from types import SimpleNamespace
from uuid import uuid4

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from chemgraph.api import connections, jobs, launcher, local, outputs, viewers
from chemgraph.api.app import create_app
from chemgraph.api.settings import Settings
from chemgraph.memory.schemas import SessionMessage
from chemgraph.memory.store import SessionStore

ORIGIN = "http://localhost:8510"
TOKEN = "test-access-token"


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Keep every test away from the developer's own keys and sign-ins."""
    from chemgraph.tools import alcf_iri_core

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(local, "HOME", tmp_path / ".chemgraph")
    monkeypatch.setattr(connections, "HOME", tmp_path / ".chemgraph")
    monkeypatch.setattr(alcf_iri_core, "_TOKENS_PATH", str(tmp_path / "iri.json"))
    monkeypatch.setattr(local.Credentials, "_system_keyring", staticmethod(lambda: None))
    monkeypatch.setattr(
        local.LocalProviders,
        "codex_status",
        lambda self, refresh=False: SimpleNamespace(ready=False, detail="Not signed in"),
    )
    monkeypatch.setattr(
        local.LocalProviders,
        "server_models",
        lambda self, url, key=None: ["lab-model"] if "9999" in url else None,
    )
    monkeypatch.setattr(
        "ui.config.default_config_path", lambda: str(tmp_path / "config.toml")
    )
    for name in list(os.environ):
        if name.endswith(("_API_KEY", "_API_TOKEN")) or name == "ARGO_USER":
            monkeypatch.delenv(name)
    return tmp_path


def make_client(home, **options):
    settings = Settings(
        local=True,
        data_dir=home / "web",
        public_origin=ORIGIN,
        dev_user="murat",
        access_token=TOKEN,
        session_db=str(home / "sessions.db"),
        retention_days=0,
        max_user_runs=4,
    )
    return TestClient(
        create_app(settings, start_workers=False), base_url=ORIGIN, **options
    )


@pytest.fixture
def client(home, monkeypatch):
    static = home / "static"
    static.mkdir()
    (static / "index.html").write_text("<div id=root></div>")
    monkeypatch.setattr("chemgraph.api.local_routes.STATIC", static)
    with make_client(home, headers={"Origin": ORIGIN}) as client:
        assert client.get(f"/?token={TOKEN}").status_code == 200
        yield client


def connect_model(client):
    response = client.put(
        "/api/v1/connections/vllm", json={"value": "http://127.0.0.1:9999/v1"}
    )
    assert response.status_code == 200, response.text


def start(client, **fields):
    connect_model(client)
    session = client.post("/api/v1/sessions", json={"model": "lab-model"}).json()["id"]
    run = client.post(
        f"/api/v1/sessions/{session}/runs",
        json={"query": "Optimize", "request_id": str(uuid4()), **fields},
    )
    assert run.status_code == 202, run.text
    return session, run.json()["id"]


def add_file(client, session, run, name, content):
    """Register a result file the way a worker does."""
    store = client.app.state.store
    path = store.session_dir(session) / "files" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    elif isinstance(content, str):
        path.write_text(content)
    else:
        content(path)
    return store.register_file(session, path, "file", run, name)


# -- access ------------------------------------------------------------------


def test_only_the_printed_link_opens_the_workspace(home, client):
    with make_client(home) as stranger:
        assert stranger.get("/").status_code == 401
        assert stranger.get("/?token=wrong").status_code == 401
        assert stranger.get("/api/v1/sessions").status_code == 401
        opened = stranger.get(f"/?token={TOKEN}", follow_redirects=False)
        # The key leaves the address bar, and scripts cannot read the cookie.
        assert opened.headers["location"] == "/"
        cookie = opened.headers["set-cookie"].lower()
        assert "httponly" in cookie and "samesite=strict" in cookie
        assert stranger.get("/api/v1/sessions").status_code == 200


def test_other_websites_cannot_reach_the_workspace(client):
    # A site can point its own name at 127.0.0.1 (DNS rebinding).
    assert (
        client.get("/api/v1/sessions", headers={"Host": "evil.example"}).status_code
        == 403
    )
    for origin in ("https://evil.example", "null", ""):
        response = client.post(
            "/api/v1/sessions", json={"model": "m"}, headers={"Origin": origin}
        )
        assert response.status_code == 403


def test_local_mode_needs_loopback_and_a_token(tmp_path):
    fields = dict(data_dir=tmp_path, local=True, dev_user="murat")
    with pytest.raises(ValueError):
        Settings(public_origin="https://chem.example", access_token="t", **fields)
    settings = Settings(public_origin=ORIGIN, **fields)
    with pytest.raises(ValueError):
        create_app(settings, start_workers=False)
    # Worker processes run agent code, so they do not receive the key.
    settings = Settings(public_origin=ORIGIN, access_token=TOKEN, **fields)
    assert TOKEN not in json.dumps(settings.model_dump(), default=str)


def test_local_mode_cannot_be_enabled_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEMGRAPH_WEB_LOCAL", "true")
    monkeypatch.setenv("CHEMGRAPH_WEB_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CHEMGRAPH_WEB_DEMO", "true")
    monkeypatch.setenv("CHEMGRAPH_WEB_DEV_USER", "murat")
    assert Settings.from_env().local is False


def test_launcher_refuses_network_addresses():
    with pytest.raises(launcher.LaunchError, match="ssh -L"):
        launcher.launch(address="0.0.0.0", headless=True)


def test_launcher_rebuilds_only_when_sources_change(tmp_path):
    source, static = tmp_path / "frontend", tmp_path / "static"
    (source / "src").mkdir(parents=True)
    static.mkdir()
    code = source / "src" / "App.tsx"
    code.write_text("")
    assert launcher.needs_build(source, static)
    index = static / "index.html"
    index.write_text("")
    os.utime(code, (1, 1))
    assert not launcher.needs_build(source, static)
    assert not launcher.needs_build(None, static)
    os.utime(index, (0, 0))
    assert launcher.needs_build(source, static)


# -- conversations -----------------------------------------------------------


@pytest.fixture
def cli_history(home):
    store = SessionStore(str(home / "sessions.db"))
    store.create_session("cli-1", "lab-model", "single_agent", title="Methane")
    store.save_messages(
        "cli-1",
        [
            SessionMessage(role="human", content="Energy of methane?"),
            SessionMessage(role="ai", content="-40.5 Ha"),
        ],
    )
    return store


def test_cli_conversations_are_listed_and_can_be_continued(home, cli_history, client):
    [listed] = client.get("/api/v1/sessions").json()
    assert (listed["title"], listed["shared"]) == ("Methane", True)
    [run] = client.get("/api/v1/sessions/cli-1").json()["runs"]
    assert (run["query"], run["final_text"]) == ("Energy of methane?", "-40.5 Ha")

    connect_model(client)
    response = client.post(
        "/api/v1/sessions/cli-1/runs",
        json={"query": "And ethane?", "request_id": str(uuid4())},
    )
    assert response.status_code == 202, response.text
    [listed] = client.get("/api/v1/sessions").json()
    assert not listed.get("shared")
    queries = [r["query"] for r in client.get("/api/v1/sessions/cli-1").json()["runs"]]
    assert queries == ["Energy of methane?", "And ethane?"]


def test_conversations_can_be_renamed_and_deleted(home, cli_history, client):
    assert (
        client.patch("/api/v1/sessions/cli-1", json={"title": "Fuel"}).status_code
        == 200
    )
    assert cli_history.get_session("cli-1").title == "Fuel"
    assert client.delete("/api/v1/sessions/cli-1").status_code == 204
    assert client.get("/api/v1/sessions").json() == []
    assert cli_history.get_session("cli-1") is None


# -- connections -------------------------------------------------------------


def test_api_keys_are_private_and_never_returned(home, client):
    key = "sk-test-0123456789"
    response = client.put("/api/v1/connections/openai", json={"value": key})
    assert response.status_code == 200 and key not in response.text
    item = next(i for i in response.json()["items"] if i["id"] == "openai")
    assert item["state"] == "ready" and item["removable"]
    path = home / "web" / "credentials.json"
    if os.name != "nt":
        assert path.stat().st_mode & 0o077 == 0
    providers = client.app.state.connections.providers
    assert providers.secrets_for("gpt-4o-mini") == {"OPENAI_API_KEY": key}
    # A run only gets the key of the provider it uses.
    assert key not in str(providers.secrets_for("claude-opus-4-6"))
    client.delete("/api/v1/connections/openai")
    assert providers.secrets_for("gpt-4o-mini") == {}


@pytest.mark.parametrize(
    "name,value",
    [
        ("openai", "short"),
        ("openai", "has spaces in the key"),
        ("vllm", "file:///etc/passwd"),
        ("vllm", "http://user:secret@host/v1"),
        ("alcf-jobs", "me; rm -rf /"),
        ("nope", "whatever-value"),
    ],
)
def test_bad_connection_values_are_refused(client, name, value):
    response = client.put(f"/api/v1/connections/{name}", json={"value": value})
    assert response.status_code == 422
    assert value not in response.text


def test_models_come_from_connected_providers(client):
    ready = lambda: {  # noqa: E731
        g["id"]: g["models"]
        for g in client.get("/api/v1/models").json()["groups"]
        if g["ready"]
    }
    assert ready() == {}
    connect_model(client)
    assert ready() == {"vllm": ["lab-model"]}


def test_connections_layer_over_the_shared_configuration(home, client):
    config = home / "config.toml"
    config.write_text('# mine\n[api.argo]\nargo_user = "cli-user"\n')
    providers = client.app.state.connections.providers
    assert providers.config()["api"]["argo"]["argo_user"] == "cli-user"
    client.put("/api/v1/connections/argo", json={"value": "keceli"})
    assert providers.config()["api"]["argo"]["argo_user"] == "keceli"
    # In a checkout this file is tracked, so it must not change.
    assert config.read_text().startswith("# mine") and "cli-user" in config.read_text()


def test_globus_errors_do_not_repeat_the_code(client, monkeypatch):
    from chemgraph.tools import alcf_iri_core

    def refuse(code):
        raise RuntimeError(f"bad code {code}")

    monkeypatch.setattr(alcf_iri_core, "_complete_reauth", refuse)
    response = client.post(
        "/api/v1/connections/alcf-jobs/sign-in/finish", json={"code": "one-time-secret"}
    )
    assert response.status_code == 422 and "one-time-secret" not in response.text


# -- jobs --------------------------------------------------------------------


def ssh(stdout="", code=0, stderr="", calls=None):
    def run(command, **_):
        if calls is not None:
            calls.append(command)
        return subprocess.CompletedProcess(command, code, stdout, stderr)

    return run


def test_slurm_jobs_and_cancel():
    calls = []
    source = jobs.SshSource(
        "Improv",
        "improv",
        "slurm",
        run=ssh(
            "41|RUNNING|1:02:03|4:00:00|gpu|2026-12-24T03:10:00|None|a|b\n"
            "42|PENDING|0:00|1-00:00:00|gpu|2026-12-24T03:10:00|Priority|c\n",
            calls=calls,
        ),
    )
    first, second = source.list()
    assert (first["state"], first["elapsed"], first["name"]) == ("running", 3723, "a|b")
    assert (second["state"], second["walltime"], second["detail"]) == (
        "queued",
        86400,
        "Priority",
    )
    source.cancel("41")
    assert calls[-1][-2:] == ["improv", "scancel '41'"]
    with pytest.raises(jobs.SourceError):
        source.cancel("41'; rm -rf ~; '")
    assert len(calls) == 2


def test_pbs_exit_status_decides_success():
    records = {
        "Jobs": {
            "7.pbs": {"job_state": "F", "Exit_status": 0, "Job_Name": "good"},
            "8.pbs": {"job_state": "F", "Exit_status": 271, "Job_Name": "bad"},
        }
    }
    source = jobs.SshSource("Bebop", "bebop", "pbs", run=ssh(json.dumps(records)))
    assert {j["name"]: j["state"] for j in source.list()} == {
        "good": "done",
        "bad": "failed",
    }


@pytest.mark.parametrize("host", ["-oProxyCommand=sh", "a b", "host;id", ""])
def test_ssh_hosts_cannot_carry_options_or_commands(host):
    with pytest.raises(ValueError):
        jobs.SshSource("x", host, "pbs")


def test_expired_ssh_login_asks_for_a_terminal():
    source = jobs.SshSource(
        "Bebop", "bebop", "pbs", run=ssh(code=255, stderr="Permission denied (otp).")
    )
    with pytest.raises(jobs.SourceError, match="ssh bebop") as problem:
        source.list()
    assert problem.value.code == "sign_in"


class FakeSource(jobs.Source):
    id, machine, via = "fake", "Fake", "Test"

    def __init__(self):
        self.now, self.cancelled = ["1", "2"], []

    def list(self):
        return [jobs.job(self.id, self.machine, n, "running", name=n) for n in self.now]

    def cancel(self, native_id):
        self.cancelled.append(native_id)
        self.now.remove(native_id)


def test_job_board_tracks_links_and_disappearing_jobs(client):
    source = FakeSource()
    board = client.app.state.jobs
    board.sources = lambda: [source]
    session, run = start(client)
    client.app.state.store.execute("INSERT INTO job_links VALUES (?,?)", ("1", run))
    client.post("/api/v1/jobs/refresh")
    listed = {j["native_id"]: j for j in client.get("/api/v1/jobs").json()["jobs"]}
    assert listed["1"]["session_id"] == session
    assert listed["2"]["session_id"] is None

    response = client.post(f"/api/v1/jobs/{listed['1']['id']}/cancel")
    assert response.status_code == 200 and source.cancelled == ["1"]
    source.now.clear()
    client.post("/api/v1/jobs/refresh")
    states = {
        j["native_id"]: j["state"] for j in client.get("/api/v1/jobs").json()["jobs"]
    }
    # Leaving the queue is not proof of success.
    assert states == {"1": "cancelled", "2": "ended"}


def test_ensembles_are_read_without_changing_their_file(tmp_path):
    path = tmp_path / "ase_jobs.json"
    task = {"task_id": "t0", "meta": {}, "globus_task_id": None, "result": None}
    path.write_text(
        json.dumps(
            {
                "batch-1": {
                    "tool_name": "run_ase_ensemble",
                    "submitted_at": "2026-12-24T03:00:00+00:00",
                    "tasks": [{**task, "result": {"status": "success"}}, task],
                }
            }
        )
    )
    before = path.read_text()
    [batch] = jobs.TrackerSource(tmp_path).list()
    assert batch["name"] == "run ase ensemble"
    assert batch["progress"]["total"] == 2 and batch["progress"]["done"] == 1
    # Another process owns the futures, so nothing here can cancel them.
    assert batch["can_cancel"] is False
    assert path.read_text() == before


# -- results -----------------------------------------------------------------


def test_frames_keep_energies_forces_and_cell(client):
    from ase.build import bulk
    from ase.calculators.emt import EMT
    from ase.io import write

    def trajectory(path):
        frames = []
        for scale in (1.0, 1.02):
            atoms = bulk("Cu", cubic=True)
            atoms.set_cell(atoms.cell * scale, scale_atoms=True)
            atoms.calc = EMT()
            atoms.get_forces()
            frames.append(atoms)
        write(path, frames)

    session, run = start(client)
    file = add_file(client, session, run, "cu.traj", trajectory)
    data = client.get(f"/api/v1/artifacts/{file}/frames").json()
    assert data["formula"] == "Cu4" and data["total_frames"] == 2
    first, second = data["frames"]
    assert first["energy"] != second["energy"]
    assert first["fmax"] is not None and len(first["cell"]) == 3
    bad = add_file(client, session, run, "bad.xyz", "nonsense")
    assert client.get(f"/api/v1/artifacts/{bad}/frames").status_code == 422


def test_spectra_pair_peaks_with_motions(client):
    session, run = start(client)
    motion = add_file(client, session, run, "h2o_vib.6.traj", b"x")
    add_file(
        client, session, run, "frequencies_h2o.csv",
        "h2o_vib.0.traj,12.5i\nh2o_vib.6.traj,1539.2\n",
    )  # fmt: skip
    [spectrum] = client.get(f"/api/v1/runs/{run}/spectra").json()
    assert spectrum["name"] == "h2o"
    low, bend = spectrum["modes"]
    assert low["imaginary"] and low["file_id"] is None
    assert (bend["mode"], bend["frequency"], bend["file_id"]) == (6, 1539.2, motion)


def test_agent_pages_are_isolated(client):
    session, run = start(client)
    page = add_file(
        client, session, run, "view.html",
        '<script src="https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.0.4/3Dmol-min.js">'
        "</script><p>hi",
    )  # fmt: skip
    response = client.get(f"/api/v1/artifacts/{page}/page")
    policy = response.headers["content-security-policy"]
    assert policy.startswith("sandbox allow-scripts;")
    assert "allow-same-origin" not in policy and "default-src 'none'" in policy
    assert "https:" not in policy
    # Bundled libraries work without the internet.
    assert f"{ORIGIN}/vendor/3Dmol-min.js" in response.text
    assert client.get(f"/api/v1/artifacts/{page}/page-info").json()[
        "needs_internet"
    ] is False
    allowed = client.get(f"/api/v1/artifacts/{page}/page-info").json()["revision"]
    address = f"/api/v1/artifacts/{page}/page?network={allowed}"
    open_page = client.get(address)
    policy = open_page.headers["content-security-policy"]
    assert "sandbox allow-scripts;" in policy and "allow-same-origin" not in policy
    assert "default-src https:" in policy
    # Downloads never render as pages in the app's own origin.
    download = client.get(f"/api/v1/artifacts/{page}/content?inline=true")
    assert "attachment" in download.headers["content-disposition"]
    # The app itself may only frame pages from this server.
    app_policy = client.get("/").headers["content-security-policy"]
    assert "frame-src 'self'" in app_policy and "script-src 'self';" in app_policy


def test_internet_permission_covers_one_version_of_a_page(client):
    session, run = start(client)
    first = add_file(client, session, run, "a.html", "<p>one")
    other = add_file(client, session, run, "b.html", "<p>two")
    allowed = client.get(f"/api/v1/artifacts/{first}/page-info").json()["revision"]

    def online(page, network):
        response = client.get(f"/api/v1/artifacts/{page}/page?network={network}")
        return "https:" in response.headers["content-security-policy"]

    assert online(first, allowed)
    assert not online(other, allowed)
    assert not online(first, "true")
    # Same length, so only the contents reveal the change.
    assert add_file(client, session, run, "a.html", "<p>ONE") == first
    assert not online(first, allowed)


def test_page_limits_apply_to_both_page_routes(client, monkeypatch):
    session, run = start(client)
    large = add_file(client, session, run, "large.html", "<p>" + "x" * 100)
    text = add_file(client, session, run, "notes.txt", "hello")
    monkeypatch.setattr(viewers, "MAX_PAGE_BYTES", 50)
    for route in ("page", "page-info"):
        response = client.get(f"/api/v1/artifacts/{large}/{route}")
        assert response.status_code == 413, route
        assert client.get(f"/api/v1/artifacts/{text}/{route}").status_code == 422


def test_later_runs_do_not_change_earlier_results(client, monkeypatch):
    from types import SimpleNamespace

    from chemgraph.api import worker

    store = client.app.state.store
    session, first = start(client)

    class Agent:
        def __init__(self, event):
            self.event = event

        async def run(self, query, resume_from=None):
            # The second turn finds the first one's file, then replaces it.
            path = os.path.abspath("water.xyz")
            before = open(path).read() if os.path.exists(path) else ""
            with open(path, "w") as output:
                output.write(f"1\n{query}\nO 0 0 0\n")
            self.event("tool_call_finished", {"tool_name": "run_ase"})
            return SimpleNamespace(content=f"before: {before!r}")

    monkeypatch.setattr(local, "local_agent", lambda s, event, **_: Agent(event))
    monkeypatch.setattr(worker.os, "dup2", lambda *_: None)
    folder, environment = os.getcwd(), dict(os.environ)
    settings = client.app.state.settings.model_dump()
    try:
        worker.execute_run(str(store.root), first, settings)
        [artifact] = run_files(client, session, first)
        assert client.get(artifact["url"]).text == "1\nOptimize\nO 0 0 0\n"
        second = client.post(
            f"/api/v1/sessions/{session}/runs",
            json={"query": "Optimise", "request_id": str(uuid4())},
        ).json()["id"]
        worker.execute_run(str(store.root), second, settings)
    finally:
        os.chdir(folder)
        os.environ.clear()
        os.environ.update(environment)
    [old], [new] = (run_files(client, session, run) for run in (first, second))
    assert client.get(old["url"]).text == "1\nOptimize\nO 0 0 0\n"
    assert client.get(new["url"]).text == "1\nOptimise\nO 0 0 0\n"
    assert old["name"] == new["name"] and old["size"] == new["size"]
    assert old["revision"] == artifact["revision"] != new["revision"]
    # Follow-up turns still work on the files of earlier ones.
    row = store.one("SELECT final_text FROM runs WHERE id=?", (second,))
    assert "Optimize" in row["final_text"]


def run_files(client, session, run):
    runs = client.get(f"/api/v1/sessions/{session}").json()["runs"]
    return next(item["artifacts"] for item in runs if item["id"] == run)


def test_failed_copies_are_tried_again(tmp_path):
    problems = [OSError("disk full")]

    def register(path, name):
        if problems:
            raise problems.pop()
        found.append(name)

    found = []
    watcher = outputs.OutputWatcher(tmp_path, register)
    (tmp_path / "a.xyz").write_text("1")
    with pytest.raises(OSError):
        watcher.scan()
    watcher.scan()
    assert found == ["a.xyz"]


def test_page_source_reports_other_downloads():
    page = '<script src="https://cdn.plot.ly/plotly.js"></script>'
    assert viewers.page_source(page, ORIGIN) == (page, True)
    assert viewers.page_source("<script>1</script>", ORIGIN)[1] is False


def test_html_blocks_become_pages():
    text, pages = outputs.extract_pages("Before\n```html\n<b>x</b>\n```\nAfter")
    assert pages == ["<b>x</b>\n"]
    assert "<b>" not in text and "Before" in text and "After" in text
    assert outputs.extract_pages("```python\n1\n```") == ("```python\n1\n```", [])


def test_output_watcher_registers_new_and_changed_files(tmp_path):
    (tmp_path / "old.xyz").write_text("old")
    found = []
    watcher = outputs.OutputWatcher(tmp_path, lambda path, name: found.append(name))
    (tmp_path / "new.xyz").write_text("new")
    (tmp_path / "state_abc.json").write_text("{}")
    watcher.scan()
    watcher.scan()
    assert found == ["new.xyz"]
    (tmp_path / "old.xyz").write_text("changed")
    watcher.scan()
    assert found == ["new.xyz", "old.xyz"]


# -- approvals ---------------------------------------------------------------


def test_every_action_needs_an_allowed_decision(client):
    _, run = start(client)
    question = str(uuid4())
    review = [
        {"summary": "Tool: execute", "decisions": ["approve", "reject"]},
        {"summary": "Tool: submit_job", "decisions": ["reject"]},
    ]
    client.app.state.store.execute(
        "UPDATE runs SET status='waiting_for_input',question_id=?,question='?',review=? "
        "WHERE id=?",
        (question, json.dumps(review), run),
    )

    def decide(*decisions):
        return client.post(
            f"/api/v1/runs/{run}/response",
            json={"question_id": question, "decisions": list(decisions)},
        )

    approve, reject = {"type": "approve"}, {"type": "reject", "message": "Too big"}
    assert decide(approve).status_code == 422
    assert decide(approve, approve).status_code == 422
    # Free text must not count as an approval.
    text = client.post(
        f"/api/v1/runs/{run}/response", json={"question_id": question, "answer": "yes"}
    )
    assert text.status_code == 422
    assert decide(approve, reject).status_code == 202
    row = client.app.state.store.one("SELECT answer FROM runs WHERE id=?", (run,))
    assert json.loads(row["answer"]) == {"decisions": [approve, reject]}
