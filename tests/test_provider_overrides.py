"""Custom URLs and request timeouts must reach the final provider clients."""

import pytest

from chemgraph.models.loader import load_chat_model_prepared
from chemgraph.models.settings import LLMSettings
from chemgraph.models.supported_models import (
    supported_anthropic_models,
    supported_gemini_models,
    supported_ollama_models,
)

CLIENTS = [
    (supported_ollama_models[0], "chemgraph.models.local_model.ChatOllama"),
    (
        supported_anthropic_models[0],
        "chemgraph.models.protocols.anthropic_native.UsageAwareChatAnthropic",
    ),
    (
        supported_gemini_models[0],
        "chemgraph.models.protocols.google_native.ChatGoogleGenerativeAI",
    ),
]


def _timeout(kwargs):
    return kwargs.get("client_kwargs", kwargs).get("timeout")


@pytest.fixture
def capture(monkeypatch):
    calls = []

    def install(target):
        monkeypatch.setattr(target, lambda **kwargs: calls.append(kwargs) or object())
        return calls

    return install


@pytest.mark.parametrize("model,client", CLIENTS)
def test_custom_url_and_timeout_reach_the_client(model, client, capture):
    calls = capture(client)
    load_chat_model_prepared(
        model, api_key="test", base_url="https://provider.example", timeout_s=17
    )
    assert calls[0]["base_url"] == "https://provider.example"
    assert _timeout(calls[0]) == 17


@pytest.mark.parametrize("model,client", CLIENTS)
def test_defaults_are_left_to_the_client(model, client, capture):
    calls = capture(client)
    load_chat_model_prepared(model, api_key="test")
    assert "base_url" not in calls[0]
    assert _timeout(calls[0]) is None


def test_explicit_timeout_wins_over_settings(capture, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    model, client = CLIENTS[1]
    calls = capture(client)
    settings = LLMSettings(model=model, timeout_s=30)
    load_chat_model_prepared(model, settings=settings)
    load_chat_model_prepared(model, settings=settings, timeout_s=5)
    assert [_timeout(call) for call in calls] == [30, 5]


@pytest.mark.parametrize("via_settings", [False, True])
def test_codex_ignores_the_timeout_it_cannot_apply(via_settings, monkeypatch, caplog):
    from chemgraph.models.codex import CodexChatModel

    monkeypatch.setattr(CodexChatModel, "validate_authentication", lambda self: None)
    model = "codex:gpt-5.4"
    options = (
        {"settings": LLMSettings(model=model, timeout_s=30)}
        if via_settings
        else {"timeout_s": 30}
    )
    client, _ = load_chat_model_prepared(model, **options)
    assert isinstance(client, CodexChatModel)
    assert "Codex models do not support" in caplog.text


def test_executor_results_reach_the_planner():
    """The executor output schema must declare what its nodes return."""
    from chemgraph.graphs.multi_agent import construct_executor_subgraph
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    class Model(FakeListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    graph = construct_executor_subgraph(Model(responses=["done"]), [], "prompt")
    assert {"executor_results", "failed_tasks"} <= set(graph.output_channels)
