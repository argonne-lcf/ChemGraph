"""Tests for multi-agent executor failure detection."""

import asyncio

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from chemgraph.graphs.multi_agent import (
    _detect_executor_failure,
    construct_executor_subgraph,
)


def _call(name, args, call_id):
    return {"name": name, "args": args, "id": call_id}


def _tool_round(calls):
    return AIMessage(content="", tool_calls=calls)


def test_error_followed_by_successful_retry_is_not_a_failure():
    messages = [
        HumanMessage(content="Get the SMILES of water."),
        _tool_round([_call("molecule_name_to_smiles", {"name": "water"}, "c1")]),
        ToolMessage(content="Error: PubChem timed out", name="molecule_name_to_smiles",
                    tool_call_id="c1", status="error"),
        _tool_round([_call("molecule_name_to_smiles", {"name": "water"}, "c2")]),
        ToolMessage(content="O", name="molecule_name_to_smiles", tool_call_id="c2"),
        AIMessage(content="The SMILES for water is O."),
    ]
    assert _detect_executor_failure(messages) == (False, None)


def test_retry_with_corrected_arguments_is_not_a_failure():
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


def _run_ase_call(structure, call_id):
    return _call("run_ase", {"params": {"input_structure_file": structure,
                                        "driver": "opt"}}, call_id)


def test_retry_clears_only_the_failure_it_resolves():
    messages = [
        HumanMessage(content="Optimize water and CO2."),
        _tool_round([_run_ase_call("water.xyz", "c1"), _run_ase_call("co2.xyz", "c2")]),
        ToolMessage(content="Error: water failed", name="run_ase",
                    tool_call_id="c1", status="error"),
        ToolMessage(content="Error: CO2 failed", name="run_ase",
                    tool_call_id="c2", status="error"),
        _tool_round([_run_ase_call("water.xyz", "c3")]),
        ToolMessage(content="done", name="run_ase", tool_call_id="c3"),
        AIMessage(content="Water optimized."),
    ]
    is_failed, summary = _detect_executor_failure(messages)
    assert is_failed
    assert summary == "Error: CO2 failed"


def test_identical_retry_is_paired_before_earlier_errors():
    messages = [
        HumanMessage(content="Optimize water and CO2."),
        _tool_round([_run_ase_call("water.xyz", "c1"), _run_ase_call("co2.xyz", "c2")]),
        ToolMessage(content="Error: water failed", name="run_ase",
                    tool_call_id="c1", status="error"),
        ToolMessage(content="Error: CO2 failed", name="run_ase",
                    tool_call_id="c2", status="error"),
        _tool_round([_run_ase_call("co2.xyz", "c3")]),
        ToolMessage(content="done", name="run_ase", tool_call_id="c3"),
        AIMessage(content="CO2 optimized."),
    ]
    assert _detect_executor_failure(messages) == (True, "Error: water failed")


def test_one_corrected_retry_resolves_only_one_error():
    messages = [
        HumanMessage(content="Optimize water and CO2."),
        _tool_round([_run_ase_call("watr.xyz", "c1"), _run_ase_call("co2.xyz", "c2")]),
        ToolMessage(content="Error: watr.xyz not found", name="run_ase",
                    tool_call_id="c1", status="error"),
        ToolMessage(content="Error: CO2 failed", name="run_ase",
                    tool_call_id="c2", status="error"),
        _tool_round([_run_ase_call("water.xyz", "c3")]),
        ToolMessage(content="done", name="run_ase", tool_call_id="c3"),
        AIMessage(content="Water optimized."),
    ]
    assert _detect_executor_failure(messages) == (True, "Error: CO2 failed")


def test_retrying_every_failure_clears_them_all():
    messages = [
        HumanMessage(content="Optimize water and CO2."),
        _tool_round([_run_ase_call("water.xyz", "c1"), _run_ase_call("co2.xyz", "c2")]),
        ToolMessage(content="Error: water failed", name="run_ase",
                    tool_call_id="c1", status="error"),
        ToolMessage(content="Error: CO2 failed", name="run_ase",
                    tool_call_id="c2", status="error"),
        _tool_round([_run_ase_call("water.xyz", "c3"), _run_ase_call("co2.xyz", "c4")]),
        ToolMessage(content="done", name="run_ase", tool_call_id="c3"),
        ToolMessage(content="done", name="run_ase", tool_call_id="c4"),
        AIMessage(content="Both optimized."),
    ]
    assert _detect_executor_failure(messages) == (False, None)


def test_error_without_a_matching_tool_call_is_kept():
    messages = [
        HumanMessage(content="Optimize water."),
        ToolMessage(content="Error: bad input", name="run_ase",
                    tool_call_id="unknown", status="error"),
        _tool_round([_run_ase_call("water.xyz", "c2")]),
        ToolMessage(content="done", name="run_ase", tool_call_id="c2"),
        AIMessage(content="Done."),
    ]
    assert _detect_executor_failure(messages) == (True, "Error: bad input")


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


_lookups = []


@tool
def molecule_name_to_smiles(name: str) -> str:
    """Return the SMILES for a molecule name."""
    _lookups.append(name)
    if name != "water":
        raise ValueError(f"No PubChem compound found for name: {name!r}")
    return "O"


class _FakeToolLLM(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def test_executor_subgraph_reports_result_after_recovered_tool_error():
    _lookups.clear()
    llm = _FakeToolLLM(responses=[
        _tool_round([_call("molecule_name_to_smiles", {"name": "watr"}, "c1")]),
        _tool_round([_call("molecule_name_to_smiles", {"name": "water"}, "c2")]),
        AIMessage(content="The SMILES for water is O."),
    ])
    graph = construct_executor_subgraph(llm, [molecule_name_to_smiles], "system")
    output = asyncio.run(graph.ainvoke({
        "executor_id": "worker_1",
        "task_index": 1,
        "retry_count": 0,
        "messages": ["Get the SMILES of water."],
    }))

    assert _lookups == ["watr", "water"]
    assert output["failed_tasks"] == []
    assert output["executor_results"] == [
        "[worker_1] Result (task_index=1): The SMILES for water is O."
    ]
