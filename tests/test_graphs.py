from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from chemgraph.agent import llm_agent
from chemgraph.agent.llm_agent import ChemGraph, PromptConfig
from chemgraph.graphs.single_agent import _is_repeated_tool_cycle, route_tools
from chemgraph.models.endpoints import PreparedModel


@pytest.mark.parametrize("new_turn", [False, True])
def test_repeated_tool_cycle_is_scoped_to_current_turn(new_turn):
    messages = [
        HumanMessage(content="calculate"),
        AIMessage(content="", tool_calls=[{
            "name": "calculator", "args": {"expression": "2 + 2"}, "id": "first",
        }]),
        ToolMessage(content="4", name="calculator", tool_call_id="first"),
    ]
    if new_turn:
        messages.append(HumanMessage(content="calculate again"))
    messages.append(AIMessage(content="", tool_calls=[{
        "name": "calculator", "args": {"expression": "2 + 2"}, "id": "second",
    }]))

    assert _is_repeated_tool_cycle(messages) is (not new_turn)
    assert route_tools({"messages": messages}) == ("tools" if new_turn else "done")


def _fake_prepared(**_kwargs):
    """Mock ``load_chat_model_prepared``: return ``(client, PreparedModel)``."""
    return (
        "FAKE_LLM",
        PreparedModel(
            endpoint_name="test",
            protocol="openai_compatible",
            client_kwargs={},
        ),
    )


class _DummyTool:
    def __init__(self, name):
        self.name = name


class _FakeWorkflow:
    def __init__(self):
        self.astream_calls = []
        self.last_state = {"messages": [AIMessage(content="done")]}

    async def astream(self, inputs, *, stream_mode, config):
        self.astream_calls.append(
            {"inputs": inputs, "stream_mode": stream_mode, "config": config},
        )
        for callback in config.get("callbacks", []):
            callback.on_chat_model_start({"name": "FakeChatModel"}, [["hello"]], run_id="test-call")
            callback.on_llm_end(SimpleNamespace(generations=[]), run_id="test-call")
        yield self.last_state

    def get_state(self, config):
        return SimpleNamespace(values=self.last_state)

    async def aget_state(self, config):
        return self.get_state(config)


@pytest.mark.parametrize(
    ("workflow_type", "constructor_attr", "kwargs"),
    [
        ("single_agent", "construct_single_agent_graph", {}),
        ("main_agent", "construct_main_agent_graph", {}),
        ("deep_agent", "construct_deep_agent_graph", {}),
        ("multi_agent", "construct_multi_agent_graph", {}),
        ("graspa", "construct_graspa_graph", {}),
        ("mock_agent", "construct_mock_agent_graph", {}),
        (
            "graspa_mcp",
            "construct_graspa_mcp_graph",
            {"tools": [_DummyTool("executor")], "data_tools": [_DummyTool("analysis")]},
        ),
        ("rag_agent", "construct_rag_agent_graph", {}),
        ("single_agent_xanes", "construct_single_agent_xanes_graph", {}),
        ("molecular_docking", "construct_molecular_docking_graph", {}),
    ],
)
def test_graph_constructor_is_called(
    monkeypatch,
    tmp_path,
    workflow_type,
    constructor_attr,
    kwargs,
):
    called = {}
    workflow = _FakeWorkflow()

    def fake_constructor(*args, **constructor_kwargs):
        called["args"] = args
        called["kwargs"] = constructor_kwargs
        return workflow

    monkeypatch.setattr(f"chemgraph.agent.llm_agent.{constructor_attr}", fake_constructor)
    monkeypatch.setattr(
        "chemgraph.agent.llm_agent.load_chat_model_prepared",
        _fake_prepared,
    )

    cg = ChemGraph(
        model_name="gpt-4o-mini",
        workflow_type=workflow_type,
        enable_memory=False,
        log_dir=str(tmp_path / "logs"),
        **kwargs,
    )

    assert cg.workflow is workflow
    args = called.get("args", ())
    constructor_kwargs = called.get("kwargs", {})
    assert (args and args[0] == "FAKE_LLM") or constructor_kwargs.get("llm") == "FAKE_LLM"


@pytest.mark.parametrize("workflow_type", ["python_relp", "python_repl"])
def test_removed_repl_workflows_are_rejected(monkeypatch, tmp_path, workflow_type):
    monkeypatch.setattr(
        llm_agent,
        "load_chat_model_prepared",
        lambda **_kwargs: pytest.fail("removed workflow reached model initialization"),
    )
    with pytest.raises(ValueError, match="has been removed") as exc_info:
        ChemGraph(
            workflow_type=workflow_type,
            enable_memory=False,
            log_dir=str(tmp_path / "logs"),
        )
    assert workflow_type in str(exc_info.value)
    assert "deep_agent" in str(exc_info.value)
    assert "workflows/#migrating-from-python-repl" in str(exc_info.value)
    assert not (tmp_path / "logs").exists()


@pytest.mark.asyncio
async def test_graph_backed_run_uses_astream_and_emits_events(monkeypatch, tmp_path):
    workflow = _FakeWorkflow()
    events = []

    monkeypatch.setattr(
        "chemgraph.agent.llm_agent.construct_single_agent_graph",
        lambda *_args, **_kwargs: workflow,
    )
    monkeypatch.setattr(
        "chemgraph.agent.llm_agent.load_chat_model_prepared",
        _fake_prepared,
    )

    cg = ChemGraph(
        model_name="gpt-4o-mini",
        workflow_type="single_agent",
        enable_memory=False,
        log_dir=str(tmp_path / "logs"),
        return_option="last_message",
        on_event=lambda event, payload: events.append((event, payload)),
    )
    response = await cg.run("hello", config={"thread_id": "test-thread"})

    assert response.content == "done"
    assert workflow.astream_calls[0]["inputs"] == {"messages": "hello"}
    assert workflow.astream_calls[0]["stream_mode"] == "values"
    assert workflow.astream_calls[0]["config"]["configurable"]["thread_id"] == "test-thread"
    assert [event for event, _payload in events] == [
        "workflow_started",
        "llm_call_started",
        "llm_call_finished",
        "workflow_finished",
    ]


def test_single_agent_initialization_injects_calculator_availability(monkeypatch, tmp_path):
    called = {}

    def fake_constructor(*args, **kwargs):
        called["args"] = (args, kwargs)
        return _FakeWorkflow()

    monkeypatch.setattr(
        "chemgraph.agent.llm_agent.construct_single_agent_graph",
        fake_constructor,
    )
    monkeypatch.setattr(
        "chemgraph.agent.llm_agent.load_chat_model_prepared",
        _fake_prepared,
    )

    cg = ChemGraph(
        model_name="gpt-4o-mini",
        workflow_type="single_agent",
        enable_memory=False,
        log_dir=str(tmp_path / "logs"),
    )

    args_tuple, _ = called["args"]
    system_prompt = args_tuple[1]
    assert "Calculator availability detected during ChemGraph initialization" in system_prompt
    assert cg.default_calculator in system_prompt
    assert cg.default_calculator in cg.available_calculators


def test_main_agent_forwards_supervisor_and_worker_configuration(monkeypatch, tmp_path):
    captured = {}
    workflow = _FakeWorkflow()
    from langchain_core.tools import tool

    @tool
    def inspect_result() -> str:
        """Inspect a calculation result."""
        return "result"

    main_tool = inspect_result
    deepagent_backend = object()

    def fake_constructor(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return workflow

    monkeypatch.setattr(
        "chemgraph.agent.llm_agent.construct_main_agent_graph",
        fake_constructor,
    )
    monkeypatch.setattr(
        "chemgraph.agent.llm_agent.load_chat_model_prepared",
        _fake_prepared,
    )

    cg = ChemGraph(
        model_name="gpt-4o-mini",
        workflow_type="main_agent",
        enable_memory=False,
        log_dir=str(tmp_path / "logs"),
        tools=[main_tool],
        prompts=PromptConfig(
            formatter="custom formatter",
            report="custom report",
            deepagent="custom workspace prompt",
        ),
        structured_output=True,
        generate_report=True,
        max_retries=4,
        human_supervised=True,
        terminal_tool_names=("save_result",),
        enable_deepagent=True,
        deepagent_backend=deepagent_backend,
    )

    assert cg.workflow is workflow
    assert captured["args"] == ("FAKE_LLM",)
    assert captured["kwargs"]["main_tools"] == [main_tool]
    assert "Calculator availability detected" in captured["kwargs"][
        "subagent_system_prompt"
    ]
    assert captured["kwargs"]["subagent_formatter_prompt"] == cg.formatter_prompt
    assert captured["kwargs"]["subagent_report_prompt"] == cg.report_prompt
    assert captured["kwargs"]["subagent_structured_output"] is True
    assert captured["kwargs"]["subagent_generate_report"] is True
    assert captured["kwargs"]["subagent_max_retries"] == cg.max_retries
    assert captured["kwargs"]["subagent_human_supervised"] is True
    assert captured["kwargs"]["subagent_terminal_tool_names"] == ("save_result",)
    assert captured["kwargs"]["enable_deepagent"] is True
    assert captured["kwargs"]["deepagent_backend"] is deepagent_backend
    assert captured["kwargs"]["deepagent_recursion_limit"] == cg.recursion_limit
    assert captured["kwargs"]["deepagent_system_prompt"] == "custom workspace prompt"


@pytest.mark.asyncio
async def test_main_agent_rejects_one_shot_run(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "chemgraph.agent.llm_agent.construct_main_agent_graph",
        lambda *_args, **_kwargs: _FakeWorkflow(),
    )
    monkeypatch.setattr(
        "chemgraph.agent.llm_agent.load_chat_model_prepared",
        _fake_prepared,
    )
    cg = ChemGraph(
        model_name="gpt-4o-mini",
        workflow_type="main_agent",
        enable_memory=False,
        log_dir=str(tmp_path / "logs"),
    )

    with pytest.raises(RuntimeError, match="MainAgentSession"):
        await cg.run("hello")


def test_rag_and_xanes_default_prompts_are_preserved(monkeypatch, tmp_path):
    captured = {}

    def fake_constructor(*args, **kwargs):
        captured[kwargs.get("system_prompt")] = True
        return _FakeWorkflow()

    monkeypatch.setattr("chemgraph.agent.llm_agent.construct_rag_agent_graph", fake_constructor)
    monkeypatch.setattr("chemgraph.agent.llm_agent.construct_single_agent_xanes_graph", fake_constructor)
    monkeypatch.setattr(
        "chemgraph.agent.llm_agent.load_chat_model_prepared",
        _fake_prepared,
    )

    ChemGraph(
        model_name="gpt-4o-mini",
        workflow_type="rag_agent",
        enable_memory=False,
        log_dir=str(tmp_path / "rag-logs"),
    )
    ChemGraph(
        model_name="gpt-4o-mini",
        workflow_type="single_agent_xanes",
        enable_memory=False,
        log_dir=str(tmp_path / "xanes-logs"),
    )

    assert llm_agent.rag_agent_prompt in captured
    assert llm_agent.default_xanes_single_agent_prompt in captured


def test_single_agent_can_read_back_a_saved_file(tmp_path, monkeypatch):
    """A read-back must reopen the file the writer saved, not echo it (#312).

    A same-named file in the working directory must not shadow it, which is
    why the agent is told to read the exact ``path`` the writer returned.
    """
    import json

    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    from chemgraph.graphs.single_agent import construct_single_agent_graph

    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    (cwd / "water.xyz").write_text("1\nnot water\nHe 0 0 0\n")
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("CHEMGRAPH_LOG_DIR", str(log_dir))
    saved_path = str(log_dir / "water.xyz")

    class ToolCallingFake(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    replies = iter([
        AIMessage(content="", tool_calls=[{
            "name": "smiles_to_coordinate_file",
            "args": {"smiles": "O", "output_file": "water.xyz"},
            "id": "write",
        }]),
        AIMessage(content="", tool_calls=[{
            "name": "file_to_atomsdata", "args": {"fname": saved_path}, "id": "read",
        }]),
        AIMessage(content="The saved file has 3 atoms."),
    ])
    graph = construct_single_agent_graph(
        ToolCallingFake(messages=replies), human_supervised=False
    )
    out = graph.invoke(
        {"messages": [HumanMessage("Write water.xyz and read it back.")]},
        config={"configurable": {"thread_id": "read-back"}},
    )

    tool_results = {
        m.name: m for m in out["messages"] if isinstance(m, ToolMessage)
    }
    written = json.loads(tool_results["smiles_to_coordinate_file"].content)
    assert written["path"] == saved_path
    read_back = tool_results["file_to_atomsdata"]
    assert read_back.status != "error", read_back.content
    assert "numbers=[8, 1, 1]" in read_back.content


def test_read_back_prompts_use_the_returned_path_and_no_tool_name():
    """Shared prompts also serve agents without file_to_atomsdata (web)."""
    from chemgraph.prompt.multi_agent_prompt import executor_prompt
    from chemgraph.prompt.single_agent_prompt import single_agent_prompt

    for prompt in (single_agent_prompt, executor_prompt):
        assert "exact `path` the writing tool returned" in prompt
        assert "file_to_atomsdata" not in prompt


def test_core_agents_ship_a_file_reader():
    from chemgraph.registry.agents import BUILTIN_AGENT_SPECS

    specs = {spec.name: spec for spec in BUILTIN_AGENT_SPECS}
    for name in ("single_agent", "multi_agent", "single_agent_xanes"):
        assert "smiles_to_coordinate_file" in specs[name].default_tool_names
        assert "file_to_atomsdata" in specs[name].default_tool_names
