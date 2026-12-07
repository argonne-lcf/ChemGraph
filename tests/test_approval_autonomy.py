"""Approval policy, unattended execution, and durable launch authorization."""

import json
import os
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from chemgraph.agent.approvals import normalize_approval_mode
from chemgraph.agent.llm_agent import ChemGraph
from chemgraph.agent.main_session import MainAgentSession
from chemgraph.cli import commands
from chemgraph.cli.headless import run_headless_main_agent
from chemgraph.memory.store import SessionStore
from chemgraph.registry.tools import ToolRegistry, ToolSpec
from chemgraph.graphs.workspace import create_cli_workspace_backend
from tests.test_main_agent_configuration import api as api
from tests.test_main_agent_execution_context import model_loader as model_loader, call
from tests.test_main_agent_cli import cli_main, _run_args
from tests.conftest import cli_file_path
from tests.test_deep_agent import _message_content_text, _shell_command
from tests.test_main_agent import _ScriptedChatModel


@pytest.fixture(autouse=True)
def artifacts(monkeypatch, tmp_path):
    monkeypatch.setenv("CHEMGRAPH_LOG_DIR", str(tmp_path / "artifacts"))


@pytest.mark.parametrize("workflow,mode,legacy", [
    ("main_agent", "invalid", False), ("single_agent", "bypass", False),
    ("main_agent", None, True), ("deep_agent", "review", True),
])
def test_invalid_modes_fail_before_loading_model(monkeypatch, workflow, mode, legacy):
    monkeypatch.setattr("chemgraph.agent.llm_agent.load_chat_model_prepared",
                        lambda **kwargs: pytest.fail("model must not be loaded"))
    with pytest.raises(ValueError):
        ChemGraph(workflow_type=workflow, approval_mode=mode, deepagent_auto_approve=legacy)


def test_mode_round_trip_and_reviewed_identity(api, monkeypatch):
    from chemgraph.agent import configuration
    from chemgraph.memory.graph_config import fingerprint

    create, captured = api
    identities = []
    monkeypatch.setattr(configuration, "fingerprint", lambda payload: identities.append(payload) or fingerprint(payload))
    reviewed = create().runtime_config.saved
    bypass = create(approval_mode="bypass").runtime_config.saved
    assert captured["interrupt_on"] is None
    assert configuration.restoration_arguments(bypass)["approval_mode"] == "bypass"
    assert reviewed.topology_fingerprint != bypass.topology_fingerprint
    # Old metadata and old fingerprint inputs must reconstruct the reviewed graph.
    legacy = reviewed.model_dump(exclude={"approval_mode"})
    restored = type(reviewed).model_validate(legacy)
    assert restored.approval_mode == "review"
    assert "approval_mode" not in identities[0]
    assert create(approval_mode=restored.approval_mode).runtime_config.saved.topology_fingerprint == reviewed.topology_fingerprint
    assert normalize_approval_mode("deep_agent", deepagent_auto_approve=True) == "bypass"


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["direct", "catalog", "worker", "strict_worker"])
@pytest.mark.parametrize("mode", ["review", "bypass"])
async def test_native_calculations_follow_shared_policy(model_loader, route, mode):
    responses, _ = model_loader
    executions = []

    @tool
    def run_ase() -> str:
        """Hermetic calculation stub."""
        executions.append("calculated")
        return "energy=1 eV"

    options = {"subagent_names": [], "tool_registry": ToolRegistry([])}
    if route == "direct":
        options["tools"] = [run_ase]
    elif route == "catalog":
        options["tool_registry"].register(run_ase)
        responses.append(call("load_tools", names=["run_ase"]))
    else:
        options.update(subagent_names=["single_agent"], subagent_options={"single_agent": {"tools": [run_ase]}})
        if route == "strict_worker":
            options["subagent_options"]["single_agent"]["interrupt_on"] = {"run_ase": True}
        responses.extend([call("load_agents", names=["single_agent"]),
                          call("task", subagent_type="single_agent", description="calculate")])
    responses.extend([call("run_ase"), AIMessage(content="done"), AIMessage(content="main done")])
    agent = ChemGraph(workflow_type="main_agent", approval_mode=mode, discover_skills=False, **options)
    result = await MainAgentSession(agent.workflow, session_metadata=agent.main_agent_metadata).run("calculate")
    executed = mode == "bypass" and route != "strict_worker"
    assert result.status == ("completed" if executed else "waiting_for_user")
    assert executions == (["calculated"] if executed else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["main_agent", "worker", "legacy", "deep_agent"])
async def test_workspace_bypass_reaches_shell_and_file_tools(tmp_path, model_loader, monkeypatch, route):
    responses, _ = model_loader
    backend = create_cli_workspace_backend(tmp_path)
    root = tmp_path
    options = {"backend": backend, "subagent_names": [], "tool_registry": ToolRegistry([])}
    options["discover_skills"] = False
    if route in {"worker", "legacy"}:
        if route == "worker":
            options["subagent_names"] = ["deep_agent"]
            responses.append(call("load_agents", names=["deep_agent"]))
        else:
            # The legacy worker gets its own workspace, distinct from the supervisor's.
            root = tmp_path / "worker"
            root.mkdir()
            options.update(subagent_names=None, enable_deepagent=True,
                           deepagent_backend=create_cli_workspace_backend(root),
                           deepagent_discover_skills=False)
        responses.append(call("task", subagent_type="deep_agent", description="write the file"))
    elif route == "deep_agent":
        options = {"deepagent_backend": backend, "deepagent_discover_skills": False,
                   "deepagent_tool_registry": ToolRegistry([])}
    write = len(responses)
    read = _shell_command(sys.executable, "-c", "print(open('result.txt').read())")
    responses.extend([call("write_file", file_path=cli_file_path(root, "result.txt"), content="autonomous"),
                      call("execute", command=read), AIMessage(content="done"), AIMessage(content="main done")])
    seen = []
    generate = _ScriptedChatModel._generate
    def record(self, messages, *args, **kwargs):
        seen.append(messages)
        return generate(self, messages, *args, **kwargs)
    monkeypatch.setattr(_ScriptedChatModel, "_generate", record)
    agent = ChemGraph(workflow_type="deep_agent" if route == "deep_agent" else "main_agent",
                      approval_mode="bypass", **options)
    result = await MainAgentSession(agent.workflow).run("write")
    assert result.status == "completed"
    assert (root / "result.txt").read_text() == "autonomous"
    # The shell sees the file the file tool wrote: one namespace.
    output = str(seen[write + 2][-1].content)
    assert "autonomous" in output and "exit code 0" in output
    if os.name != "nt":
        system = _message_content_text(seen[write][0])
        assert f"The workspace is `{root.resolve().as_posix()}`, the shell's starting directory" in system
        assert "a relative file-tool path resolves from `/`" in system


@pytest.fixture
def headless(monkeypatch, tmp_path, model_loader):
    def forbidden(*args, **kwargs):
        pytest.fail("headless execution must not prompt")
    monkeypatch.setattr(commands.Prompt, "ask", forbidden)
    monkeypatch.setattr(commands.Confirm, "ask", forbidden)
    options = dict(model_name="test", structured_output=False, return_option="state", generate_report=False,
                   recursion_limit=200, approval_mode="bypass", discover_skills=False,
                   subagent_names=[], tool_registry=ToolRegistry([]),
                   checkpoint_db=str(tmp_path / "checkpoints.db"))
    def run(**changes):
        return run_headless_main_agent(**{**options, **changes})
    return run, model_loader[0], model_loader[1]


def test_headless_restart_does_not_replay_completed_tools(headless, tmp_path, capsys, monkeypatch):
    run, responses, requests = headless
    reports = []
    monkeypatch.setattr(commands, "show_startup_report", lambda: reports.append(True))
    responses[:] = [call("write_file", file_path=cli_file_path(tmp_path, "result.txt"), content="first"), AIMessage(content="done")]
    assert run(query="write", workspace=str(tmp_path)) == 0
    assert reports == [True]
    reports.clear()
    saved = SessionStore().list_sessions()[0]
    (tmp_path / "result.txt").write_text("user edit")
    responses[:] = [AIMessage(content="next turn")]
    assert run(resume_session=saved.session_id, preflight=False) == 0
    assert not reports
    assert (tmp_path / "result.txt").read_text() == "user edit"
    assert run(resume_session=saved.session_id, query="continue") == 0
    count = len(requests)
    assert run(resume_session=saved.session_id, approval_mode="review") == 2
    assert len(requests) == count
    captured = capsys.readouterr()
    assert "Query not run:" not in captured.out + captured.err


def test_headless_clarification_survives_restart_and_interactive_answer(headless, monkeypatch):
    run, responses, requests = headless
    responses[:] = [call("load_tools", names=["ask_human"]), call("ask_human", question="Which calculator?"), AIMessage(content="done")]
    registry = ToolRegistry([ToolRegistry().get_spec("ask_human")])
    assert run(query="calculate", human_supervised=True, tool_registry=registry) == 3
    saved = SessionStore().list_sessions()[0]
    assert saved.status == "waiting_for_user"
    responses[:] = [AIMessage(content="done")]
    assert run(resume_session=saved.session_id, query="do not replace the question") == 3
    assert SessionStore().get_session(saved.session_id).status == "waiting_for_user"
    count = len(requests)
    assert commands.interactive_mode(workflow="main_agent", resume_session=saved.session_id) == 2
    assert len(requests) == count
    replies = iter(["EMT", "/quit"])
    monkeypatch.setattr(commands.Prompt, "ask", lambda *a, **k: next(replies))
    commands.interactive_mode(workflow="main_agent", resume_session=saved.session_id, approval_mode="bypass")
    assert SessionStore().get_session(saved.session_id).status == "completed"


def test_headless_failure_is_not_retried(headless):
    run, responses, _ = headless
    responses[:] = [RuntimeError("model unavailable")]
    assert run(query="calculate") == 1
    saved = SessionStore().list_sessions()[0]
    assert saved.status == "failed"
    responses[:] = [AIMessage(content="must not run")]
    assert run(resume_session=saved.session_id, query="must not run") == 1
    assert SessionStore().get_session(saved.session_id).status == "failed"


@pytest.mark.parametrize("waiting", [False, True])
@pytest.mark.parametrize("query", [None, "must not run"])
def test_headless_resume_reports_skipped_query(headless, monkeypatch, capsys, waiting, query):
    run, responses, _ = headless
    registry = ToolRegistry([ToolRegistry().get_spec("ask_human")]) if waiting else ToolRegistry([])
    responses[:] = [AIMessage(content="first answer")]
    assert run(query="hello", human_supervised=waiting, tool_registry=registry) == 0
    session_id = SessionStore().list_sessions()[0].session_id
    responses[:] = ([call("load_tools", names=["ask_human"]), call("ask_human", question="Which calculator?")]
                    if waiting else [RuntimeError("model unavailable")])
    code = 3 if waiting else 1
    assert run(resume_session=session_id, query="calculate") == code
    captured = capsys.readouterr()
    assert "Query not run:" not in captured.out + captured.err
    before = SessionStore().get_session(session_id)

    def forbidden(*args, **kwargs):
        pytest.fail("a blocked session must not execute a query or retry")
    monkeypatch.setattr(commands, "run_main_agent_query", forbidden)
    monkeypatch.setattr(MainAgentSession, "retry", forbidden)
    assert run(resume_session=session_id, query=query) == code
    captured = capsys.readouterr()
    warnings = [line for line in captured.err.splitlines() if line.startswith("Query not run:")]
    assert warnings == ([f"Query not run: session is {before.status}."] if query else [])
    assert "Query not run:" not in captured.out
    after = SessionStore().get_session(session_id)
    assert after.status == before.status
    assert after.query_count == before.query_count
    assert [(message.role, message.content) for message in after.messages] == [
        (message.role, message.content) for message in before.messages
    ]


@pytest.mark.parametrize("changes", [
    {"query": " "}, {"subagent_names": ["missing-worker"]},
    {"recursion_limit": 0}, {"workspace": ""},
])
def test_headless_configuration_errors_exit_two(headless, changes):
    run, _, _ = headless
    assert run(**{"query": "calculate", **changes}) == 2


@pytest.mark.parametrize("interactive", [False, True])
def test_cli_forwards_bypass_and_catalog(monkeypatch, interactive):
    received = {}
    monkeypatch.setattr(cli_main, "interactive_mode" if interactive else "run_headless_main_agent",
                        lambda **kwargs: received.update(kwargs))
    cli_main._handle_run(_run_args(interactive=interactive, dangerously_skip_approvals=True,
                                  query="calculate", local_tool_names=["calculator"]))
    assert received["approval_mode"] == "bypass"
    assert received["tool_registry"].names() == ("calculator",)


def test_cli_does_not_enable_bypass_from_toml(monkeypatch):
    monkeypatch.setattr(cli_main, "load_config", lambda _: {"dangerously_skip_approvals": True, "approval_mode": "bypass"})
    with pytest.raises(SystemExit) as exc:
        cli_main._handle_run(_run_args(config="unused", query="calculate", dangerously_skip_approvals=False))
    assert exc.value.code == 2


@pytest.mark.parametrize("code", [1, 2, 3, 130])
def test_cli_propagates_headless_exit_status(monkeypatch, code):
    monkeypatch.setattr(cli_main, "run_headless_main_agent", lambda **kwargs: code)
    with pytest.raises(SystemExit) as exc:
        cli_main._handle_run(_run_args(query="calculate", dangerously_skip_approvals=True))
    assert exc.value.code == code


def test_interactive_bypass_keeps_mode_across_model_changes(monkeypatch, tmp_path, model_loader):
    responses, _ = model_loader
    responses[:] = [AIMessage(content="done")]
    replies = iter(["/model test-two", "/workflow single_agent", "/config", "hello", "/quit"])
    monkeypatch.setattr(commands.Prompt, "ask", lambda *a, **k: next(replies))
    monkeypatch.setattr(commands.Confirm, "ask", lambda *a, **k: pytest.fail("bypass must not confirm"))
    with commands.console.capture() as output:
        commands.interactive_mode(model="test", workflow="main_agent", approval_mode="bypass",
                                  checkpoint_db=str(tmp_path / "checkpoints.db"), workspace=str(tmp_path))
    assert "Approval mode: bypass" in output.get()
    assert "Approval bypass requires" in output.get()
    saved = SessionStore().list_sessions()[0]
    assert SessionStore().get_session_metadata(saved.session_id)[1].graph_config.approval_mode == "bypass"


def test_legacy_flag_retains_headless_standalone_restriction(monkeypatch):
    monkeypatch.setattr(cli_main, "initialize_agent", lambda *a, **k: SimpleNamespace())
    with pytest.raises(SystemExit) as exc:
        cli_main._handle_run(_run_args(interactive=True, workflow="deep_agent", deepagent_dangerously_skip_approvals=True))
    assert exc.value.code == 2


def test_cli_parser_executes_and_restores_headless_thread(headless):
    _, responses, requests = headless
    responses[:] = [AIMessage(content="done")]
    parser = cli_main.create_argument_parser()
    options = ["run", "-w", "main_agent", "--dangerously-skip-approvals", "--no-discover-skills"]
    # Use the fixture's temporary database rather than the CLI default.
    checkpoint_db = str(SessionStore().db_path) + ".checkpoints"
    options += ["--checkpoint-db", checkpoint_db]
    cli_main._handle_run(parser.parse_args([*options, "-q", "calculate"]))
    saved = SessionStore().list_sessions()[0]
    assert saved.status == "completed"
    cli_main._handle_run(parser.parse_args([*options, "--resume", saved.session_id]))
    count = len(requests)
    with pytest.raises(SystemExit) as exc:
        cli_main._handle_run(parser.parse_args(["run", "--interactive", "-w", "main_agent", "--resume", saved.session_id]))
    assert exc.value.code == 2
    assert len(requests) == count


def test_headless_refuses_to_upgrade_reviewed_session(headless):
    from chemgraph.cli.checkpoint_runtime import CheckpointRuntime

    run, responses, requests = headless
    responses[:] = [AIMessage(content="done")]
    checkpoint_db = str(SessionStore().db_path) + ".reviewed"
    with CheckpointRuntime() as runtime:
        agent = ChemGraph(workflow_type="main_agent", discover_skills=False,
                          checkpointer=runtime.open_sqlite(checkpoint_db))
        session = commands.create_main_agent_session(agent, checkpoint_db=checkpoint_db)
        assert runtime.run(lambda: session.run("hello")).status == "completed"
    count = len(requests)
    assert run(resume_session=session.thread_id) == 2
    assert len(requests) == count


def test_headless_cancellation_closes_checkpoint_runtime(headless, monkeypatch):
    from chemgraph.cli import headless as driver

    run, _, _ = headless
    runtimes = []
    original = driver.CheckpointRuntime
    def create_runtime():
        runtime = original()
        runtimes.append(runtime)
        return runtime
    def cancel(*args, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr(driver, "CheckpointRuntime", create_runtime)
    monkeypatch.setattr(commands, "run_main_agent_query", cancel)
    assert run(query="calculate") == 130
    assert len(runtimes) == 1 and runtimes[0]._closed


@pytest.mark.parametrize("source", ["flag", "toml"])
@pytest.mark.parametrize("transport", ["url", "command"])
def test_headless_rejects_mcp_before_connecting(headless, monkeypatch, tmp_path, source, transport):
    def forbidden(*args, **kwargs):
        pytest.fail("MCP rejection must happen before connection or initialization")
    monkeypatch.setattr("chemgraph.cli.mcp_utils.load_mcp_tools_from_config", forbidden)
    monkeypatch.setattr(cli_main, "run_headless_main_agent", forbidden)
    value = "https://example.test/mcp" if transport == "url" else "python -m example_mcp"
    options = {}
    if source == "toml":
        config = tmp_path / "config.toml"
        config.write_text(f'[mcp]\n{transport} = "{value}"\n', encoding="utf-8")
        options["config"] = str(config)
    else:
        options[f"mcp_{transport}"] = value
    with pytest.raises(SystemExit) as exc:
        cli_main._handle_run(_run_args(query="calculate", dangerously_skip_approvals=True, **options))
    assert exc.value.code == 2
    assert not SessionStore().list_sessions()
    assert not headless[2]


@pytest.mark.parametrize("interactive", [False, True])
def test_mcp_remains_interactive_and_resume_uses_saved_config(monkeypatch, interactive):
    tools = [object()]
    connections, received = [], {}
    monkeypatch.setattr("chemgraph.cli.mcp_utils.load_mcp_tools_from_config",
                        lambda **kwargs: connections.append(kwargs) or tools)
    monkeypatch.setattr(cli_main, "interactive_mode" if interactive else "run_headless_main_agent",
                        lambda **kwargs: received.update(kwargs))
    cli_main._handle_run(_run_args(query="calculate", dangerously_skip_approvals=True,
                                  interactive=interactive, resume=None if interactive else "saved",
                                  mcp_url="https://example.test/mcp"))
    assert bool(connections) is interactive
    assert received["tools"] == (tools if interactive else None)


@pytest.mark.parametrize("kind", ["attached", "opaque", "importable", "modified_builtin"])
def test_headless_rejects_nonrestorable_tools_before_initialization(headless, monkeypatch, tmp_path, capsys, kind):
    run, _, requests = headless

    @tool
    def custom_tool() -> str:
        """An opaque caller-owned tool."""
        pytest.fail("non-restorable tools must not execute")

    def forbidden(*args, **kwargs):
        pytest.fail("non-restorable configuration must fail before initialization")
    monkeypatch.setattr("chemgraph.cli.headless.CheckpointRuntime", forbidden)
    monkeypatch.setattr(commands, "initialize_agent", forbidden)
    monkeypatch.setattr(commands, "_create_experimental_deepagent_backend", forbidden)
    monkeypatch.setattr(commands, "create_main_agent_session", forbidden)
    if kind == "attached":
        options = {"tools": [custom_tool]}
    else:
        entry = custom_tool
        if kind == "importable":
            monkeypatch.setattr(f"{__name__}.custom_tool", custom_tool, raising=False)
            entry = ToolSpec(custom_tool.name, custom_tool.description, f"{__name__}:custom_tool")
        elif kind == "modified_builtin":
            entry = replace(ToolRegistry().get_spec("calculator"), description="Caller-modified metadata")
        options = {"tool_registry": ToolRegistry([entry])}
    assert run(query="calculate", workspace=str(tmp_path), **options) == 2
    assert not (tmp_path / "checkpoints.db").exists()
    assert not SessionStore().list_sessions()
    assert not requests
    if kind != "attached":
        assert "requires a CLI-restorable configuration" in capsys.readouterr().out


@pytest.mark.parametrize("catalog", ["default", "empty", "subset"])
def test_headless_accepts_restorable_registries_and_ignores_resume_overrides(headless, catalog):
    run, responses, _ = headless
    registry = {"default": None, "empty": ToolRegistry([]),
                "subset": ToolRegistry([ToolRegistry().get_spec("calculator")])}[catalog]
    responses[:] = [AIMessage(content="done")]
    assert run(query="hello", tool_registry=registry) == 0
    saved = SessionStore().list_sessions()[0]
    config = SessionStore().get_session_metadata(saved.session_id)[1].graph_config
    assert config.cli_restorable
    custom = ToolRegistry([replace(ToolRegistry().get_spec("calculator"), description="Caller-modified metadata")])
    responses[:] = [AIMessage(content="continued")]
    assert run(resume_session=saved.session_id, query="continue", tool_registry=custom) == 0
    assert SessionStore().get_session_metadata(saved.session_id)[1].graph_config == config


@pytest.mark.parametrize("answer", ["ΔE = −1.0 eV", ""])
@pytest.mark.parametrize("mode", ["state", "last_message"])
def test_headless_exports_selected_output_on_run_and_restore(headless, tmp_path, mode, answer):
    run, responses, _ = headless
    responses[:] = [AIMessage(content=answer)]
    output = tmp_path / "answer.txt"
    assert run(query="hello", return_option=mode, output_file=str(output)) == 0
    saved = SessionStore().list_sessions()[0]
    for selected in (mode, "last_message" if mode == "state" else "state"):
        if selected != mode:
            responses[:] = [RuntimeError("restoration must not invoke the model")]
            assert run(resume_session=saved.session_id, return_option=selected, output_file=str(output)) == 0
        content = output.read_text(encoding="utf-8")
        if selected == "last_message":
            assert content == answer
        else:
            state = json.loads(content)
            assert [message["content"] for message in state["messages"]] == ["hello", answer]
            assert "assistant_response" not in state and "thread_id" not in state


@pytest.mark.parametrize("failure", ["missing_directory", "permission", "serialization"])
@pytest.mark.parametrize("waiting", [False, True])
def test_export_failure_preserves_checkpoint_for_export_retry(headless, monkeypatch, tmp_path, failure, waiting):
    run, responses, _ = headless
    responses[:] = [call("write_file", file_path=cli_file_path(tmp_path, "result.txt"), content="first")]
    if waiting:
        responses.extend([call("load_tools", names=["ask_human"]), call("ask_human", question="Which calculator?")])
    else:
        responses.append(AIMessage(content="ΔE = −1.0 eV"))
    output = tmp_path / "missing" / "answer.txt" if failure == "missing_directory" else tmp_path / "answer.txt"
    registry = ToolRegistry([ToolRegistry().get_spec("ask_human")]) if waiting else ToolRegistry([])
    with monkeypatch.context() as fault:
        if failure == "permission":
            def denied(*args, **kwargs):
                raise PermissionError("output is read-only")
            fault.setattr(commands, "open", denied, raising=False)
        elif failure == "serialization":
            original = commands.run_main_agent_query
            def invalid_export(*args, **kwargs):
                result = original(*args, **kwargs)
                return replace(result, state={**result.state, "nonfinite": float("nan")})
            fault.setattr(commands, "run_main_agent_query", invalid_export)
        assert run(query="write", workspace=str(tmp_path), output_file=str(output),
                   human_supervised=waiting, tool_registry=registry) == 1
    assert not output.exists()
    saved = SessionStore().list_sessions()[0]
    assert saved.status == ("waiting_for_user" if waiting else "completed")
    (tmp_path / "result.txt").write_text("user edit", encoding="utf-8")
    responses[:] = [RuntimeError("export retry must not replay tools")]
    output = tmp_path / "recovered.txt"
    assert run(resume_session=saved.session_id, return_option="last_message", output_file=str(output)) == (3 if waiting else 0)
    assert output.read_text(encoding="utf-8") == ("" if waiting else "ΔE = −1.0 eV")
    assert (tmp_path / "result.txt").read_text() == "user edit"
    assert SessionStore().get_session(saved.session_id).status == saved.status


@pytest.mark.parametrize("outcome", ["success", "waiting", "failure", "export_failure", "restore", "cancelled", "init_failure"])
def test_headless_reports_usage_once_to_stderr(headless, monkeypatch, tmp_path, capsys, outcome):
    from chemgraph.agent.main_session import MainAgentTurnResult
    from chemgraph.cli.checkpoint_runtime import CheckpointRuntime

    run, responses, _ = headless
    usage = {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}
    answer = AIMessage(content="done", usage_metadata=usage)
    options = {"query": "calculate"}
    responses[:] = [answer]
    if outcome == "failure":
        responses[:] = [call("write_todos", todos=[]).model_copy(update={"usage_metadata": usage}),
                        RuntimeError("model unavailable")]
    elif outcome == "waiting":
        responses[:] = [call("load_tools", names=["ask_human"]).model_copy(update={"usage_metadata": usage}),
                        call("ask_human", question="Which calculator?")]
        options.update(human_supervised=True, tool_registry=ToolRegistry([ToolRegistry().get_spec("ask_human")]))
    elif outcome == "export_failure":
        options["output_file"] = str(tmp_path / "missing" / "answer.txt")
    elif outcome == "restore":
        assert run(**options) == 0
        options = {"resume_session": SessionStore().list_sessions()[0].session_id}
        responses[:] = [RuntimeError("restore must not invoke the model")]
        capsys.readouterr()
    elif outcome == "cancelled":
        original = CheckpointRuntime.run
        def cancel_after_execution(self, operation):
            result = original(self, operation)
            if isinstance(result, MainAgentTurnResult):
                raise KeyboardInterrupt
            return result
        monkeypatch.setattr(CheckpointRuntime, "run", cancel_after_execution)
    elif outcome == "init_failure":
        options["query"] = " "
    assert run(**options) == {"waiting": 3, "failure": 1, "export_failure": 1,
                              "cancelled": 130, "init_failure": 2}.get(outcome, 0)
    captured = capsys.readouterr()
    assert "Query not run:" not in captured.out + captured.err
    assert "Tokens" not in captured.out
    lines = [line for line in captured.err.splitlines() if line.startswith("Tokens")]
    assert len(lines) == (0 if outcome == "init_failure" else 1)
    if lines:
        assert "12 total" in lines[0]


@pytest.mark.skipif(os.name == "nt", reason="Windows keeps the virtual /workspace mount.")
def test_real_path_reads_outside_workspace_need_review(tmp_path):
    from chemgraph.graphs.workspace import host_read_review_policy

    workspace = tmp_path / "ws"
    (workspace / "sub").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (workspace / "escape").symlink_to(outside)
    policy = host_read_review_policy(create_cli_workspace_backend(workspace))
    assert set(policy) == {"read_file", "ls", "glob", "grep"}

    def reviewed(name, **args):
        return policy[name]["when"](SimpleNamespace(tool_call={"name": name, "args": args}))

    root = workspace.resolve().as_posix()
    assert not reviewed("read_file", file_path=f"{root}/sub/a.xyz")
    assert not reviewed("ls", path=root)
    assert not reviewed("grep", pattern="x")  # Root-like searches cover the workspace.
    assert not reviewed("glob", pattern="**/*.py", path="/")
    assert not reviewed("read_file", file_path="/chemgraph-skills/chemgraph/SKILL.md")
    assert not reviewed("read_file", file_path="/large_tool_results/abc")
    assert reviewed("read_file", file_path="/proc/self/environ")
    assert reviewed("read_file", file_path=f"{root}/../outside/secret.txt")
    assert reviewed("read_file", file_path=f"{root}/escape/secret.txt")  # Symlink resolved.
    assert reviewed("grep", pattern="API_KEY", path=str(outside))
    assert reviewed("glob", pattern="../**/*")
    assert reviewed("glob", pattern="/etc/*")
    assert reviewed("ls", path="/workspace")  # Not a mount in real-path mode.
    assert reviewed("read_file")  # Fail closed on missing arguments.
    assert host_read_review_policy(object()) == {}


@pytest.mark.asyncio
@pytest.mark.skipif(os.name == "nt", reason="Windows keeps the virtual /workspace mount.")
@pytest.mark.parametrize("mode", ["review", "bypass"])
async def test_host_read_outside_workspace_pauses_only_when_reviewed(tmp_path, model_loader, mode):
    responses, _ = model_loader
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "inside.txt").write_text("inside")
    secret = tmp_path / "secret.txt"
    secret.write_text("TOPSECRET")
    root = workspace.resolve().as_posix()
    responses.extend([call("read_file", file_path=f"{root}/inside.txt"),
                      call("read_file", file_path=str(secret.resolve())),
                      AIMessage(content="done")])
    agent = ChemGraph(workflow_type="deep_agent", approval_mode=mode,
                      deepagent_backend=create_cli_workspace_backend(workspace),
                      deepagent_discover_skills=False, deepagent_tool_registry=ToolRegistry([]))
    result = await MainAgentSession(agent.workflow).run("read")
    assert result.status == ("waiting_for_user" if mode == "review" else "completed")
    if mode == "review":
        names = [a["name"] for i in result.interrupts for a in i.payload["action_requests"]]
        assert names == ["read_file"]
        assert str(secret.resolve()) in json.dumps(result.interrupts[0].payload)
