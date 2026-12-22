"""Tests for multi-agent executor failure detection."""

import asyncio

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from chemgraph.graphs.multi_agent import (
    _detect_executor_failure,
    construct_executor_subgraph,
    format_executor_output,
)


def _call(name, args, call_id):
    return {"name": name, "args": args, "id": call_id}


def _tool_round(calls):
    return AIMessage(content="", tool_calls=calls)


def test_error_followed_by_successful_retry_is_not_a_failure():
    messages = [
        HumanMessage(content="Get the SMILES of water."),
        _tool_round([_call("molecule_name_to_smiles", {"name": "watr"}, "c1")]),
        ToolMessage(content="Error: not found", name="molecule_name_to_smiles",
                    tool_call_id="c1", status="error"),
        _tool_round([_call("molecule_name_to_smiles", {"name": "water"}, "c2")]),
        ToolMessage(content="O", name="molecule_name_to_smiles", tool_call_id="c2"),
        AIMessage(content="The SMILES for water is O."),
    ]
    assert _detect_executor_failure(messages) == (False, None)


def test_unretried_error_is_a_failure():
    messages = [
        HumanMessage(content="Get the SMILES of water."),
        _tool_round([_call("molecule_name_to_smiles", {"name": "watr"}, "c1")]),
        ToolMessage(content="Error: not found", name="molecule_name_to_smiles",
                    tool_call_id="c1", status="error"),
        AIMessage(content="I could not find that molecule."),
    ]
    assert _detect_executor_failure(messages) == (True, "Error: not found")


def test_parallel_success_does_not_hide_error_in_same_round():
    messages = [
        HumanMessage(content="Optimize water and CO2."),
        _tool_round([
            _call("run_ase", {"input_structure_file": "h2o.xyz"}, "c1"),
            _call("run_ase", {"input_structure_file": "co2.xyz"}, "c2"),
        ]),
        ToolMessage(content="Error: bad input", name="run_ase",
                    tool_call_id="c1", status="error"),
        ToolMessage(content="done", name="run_ase", tool_call_id="c2"),
        AIMessage(content="Done."),
    ]
    assert _detect_executor_failure(messages) == (True, "Error: bad input")


def test_success_from_other_tool_does_not_hide_error():
    messages = [
        HumanMessage(content="Optimize water."),
        _tool_round([_call("run_ase", {"input_structure_file": "h2o.xyz"}, "c1")]),
        ToolMessage(content="Error: bad input", name="run_ase",
                    tool_call_id="c1", status="error"),
        _tool_round([_call("molecule_name_to_smiles", {"name": "water"}, "c2")]),
        ToolMessage(content="O", name="molecule_name_to_smiles", tool_call_id="c2"),
        AIMessage(content="Done."),
    ]
    assert _detect_executor_failure(messages) == (True, "Error: bad input")


@tool
def molecule_name_to_smiles(name: str) -> str:
    """Return the SMILES for a molecule name."""
    if name != "water":
        raise ValueError(f"No PubChem compound found for name: {name!r}")
    return "O"


class _FakeToolLLM(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def test_executor_subgraph_reports_result_after_recovered_tool_error():
    llm = _FakeToolLLM(responses=[
        _tool_round([_call("molecule_name_to_smiles", {"name": "watr"}, "c1")]),
        _tool_round([_call("molecule_name_to_smiles", {"name": "water"}, "c2")]),
        AIMessage(content="The SMILES for water is O."),
    ])
    graph = construct_executor_subgraph(llm, [molecule_name_to_smiles], "system")
    state = asyncio.run(graph.ainvoke({
        "executor_id": "worker_1",
        "task_index": 1,
        "retry_count": 0,
        "messages": ["Get the SMILES of water."],
    }))

    output = format_executor_output(state)

    assert output["failed_tasks"] == []
    assert output["executor_results"] == [
        "[worker_1] Result (task_index=1): The SMILES for water is O."
    ]
