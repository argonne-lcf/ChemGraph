"""Transport contracts and authentication without service credentials."""

import json
import os
import threading
from collections.abc import MutableMapping
from pathlib import Path
from unittest.mock import Mock

import globus_sdk
import httpx
import pytest

from chemgraph.execution import globus_transfer as transfer_module
from chemgraph.execution.globus_transfer import (
    GlobusTransferManager,
    TransferAuthenticationRequired,
)
from chemgraph.tools.alcf_iri_core import (
    IRIAuthenticationRequired,
    IRIClient,
    IRIRequestError,
)


def test_missing_transfer_auth_never_prompts(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(
        "builtins.input", Mock(side_effect=AssertionError("must not prompt"))
    )
    manager = GlobusTransferManager("source", "dest", "/remote")
    with pytest.raises(TransferAuthenticationRequired):
        manager._get_transfer_client()


@pytest.mark.parametrize("client_id", [None, "custom-client"])
def test_refresh_authorizer_updates_cache_and_survives_session(monkeypatch, tmp_path, client_id):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    expected_client = client_id or transfer_module._DEFAULT_CLIENT_ID
    cache = transfer_module._token_file(expected_client)
    tokens = {"access_token": "old", "refresh_token": "refresh", "expires_at_seconds": 1}
    if client_id:
        tokens["client_id"] = client_id
    else:
        assert cache == tmp_path / ".globus/chemgraph_transfer_tokens.json"
    GlobusTransferManager._save_tokens(cache, tokens)
    auth = Mock()
    auth.oauth2_refresh_token.return_value = Mock(
        by_resource_server={
            "transfer.api.globus.org": {
                "access_token": "new",
                "expires_at_seconds": 9999999999,
            },
        }
    )
    factory = Mock(return_value=auth)
    monkeypatch.setattr(globus_sdk, "NativeAppAuthClient", factory)
    manager = GlobusTransferManager("source", "dest", "/remote", client_id=client_id)
    client = manager._get_transfer_client()
    assert isinstance(client.authorizer, globus_sdk.RefreshTokenAuthorizer)
    assert client.authorizer.get_authorization_header() == "Bearer new"
    assert auth.oauth2_refresh_token.call_args.args == ("refresh",)
    assert json.loads(cache.read_text())["refresh_token"] == "refresh"
    assert json.loads(cache.read_text())["client_id"] == expected_client
    factory.assert_called_once_with(expected_client)
    if os.name == "posix":
        assert cache.stat().st_mode & 0o777 == 0o600
    client.authorizer.expires_at = 1
    client.authorizer.get_authorization_header()
    assert auth.oauth2_refresh_token.call_count == 2


@pytest.mark.parametrize("client_id", [None, "custom-client"])
def test_terminal_login_and_refresh_use_same_client_and_cache(monkeypatch, tmp_path, client_id):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("builtins.input", lambda _: "authorization-code")
    expected_client = client_id or transfer_module._DEFAULT_CLIENT_ID
    other_client = "other-client" if client_id is None else transfer_module._DEFAULT_CLIENT_ID
    other_cache = transfer_module._token_file(other_client)
    GlobusTransferManager._save_tokens(other_cache, {"refresh_token": "untouched"})
    original = other_cache.read_bytes()
    auth = Mock()
    auth.oauth2_get_authorize_url.return_value = "https://example.invalid/login"
    auth.oauth2_exchange_code_for_tokens.return_value = Mock(by_resource_server={
        "transfer.api.globus.org": {
            "access_token": "login-token", "refresh_token": "refresh", "expires_at_seconds": 1,
        },
    })
    auth.oauth2_refresh_token.return_value = Mock(by_resource_server={
        "transfer.api.globus.org": {"access_token": "new", "expires_at_seconds": 9999999999},
    })
    factory = Mock(return_value=auth)
    monkeypatch.setattr(globus_sdk, "NativeAppAuthClient", factory)
    args = ["--collection", "first-collection", "--collection", "second-collection"]
    if client_id:
        args += ["--client-id", client_id]
    transfer_module.main(args)
    scope = auth.oauth2_start_flow.call_args.kwargs["requested_scopes"]
    for collection in ("first-collection", "second-collection"):
        assert f"https://auth.globus.org/scopes/{collection}/data_access" in scope
    assert auth.oauth2_start_flow.call_args.kwargs["refresh_tokens"]
    auth.oauth2_exchange_code_for_tokens.assert_called_once_with("authorization-code")
    cache = transfer_module._token_file(expected_client)
    assert json.loads(cache.read_text())["client_id"] == expected_client
    manager = GlobusTransferManager("source", "dest", "/remote", client_id=client_id)
    assert manager._get_transfer_client().authorizer.get_authorization_header() == "Bearer new"
    assert [call.args for call in factory.call_args_list] == [(expected_client,), (expected_client,)]
    assert json.loads(cache.read_text())["refresh_token"] == "refresh"
    assert json.loads(cache.read_text())["client_id"] == expected_client
    if os.name == "posix":
        assert cache.stat().st_mode & 0o777 == 0o600
    assert other_cache.read_bytes() == original


@pytest.mark.parametrize("client_id, metadata", [
    (None, {"client_id": "other-client"}),
    (None, {"client_id": None}),
    ("custom-client", {"client_id": "other-client"}),
    ("custom-client", {}),
])
def test_mismatched_or_untagged_custom_cache_requires_login(monkeypatch, tmp_path, client_id, metadata):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    cache = transfer_module._token_file(client_id or transfer_module._DEFAULT_CLIENT_ID)
    GlobusTransferManager._save_tokens(cache, {"refresh_token": "private-token", **metadata})
    original = cache.read_bytes()
    authorizer = Mock()
    monkeypatch.setattr(globus_sdk, "RefreshTokenAuthorizer", authorizer)
    manager = GlobusTransferManager("source", "dest", "/remote", client_id=client_id)
    with pytest.raises(TransferAuthenticationRequired) as error:
        manager._get_transfer_client()
    assert "python -m chemgraph.execution.globus_transfer" in str(error.value)
    if client_id:
        assert "--client-id custom-client" in str(error.value)
    assert "private-token" not in str(error.value)
    authorizer.assert_not_called()
    assert cache.read_bytes() == original


def test_custom_client_never_falls_back_to_legacy_shared_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    cache = tmp_path / ".globus/chemgraph_transfer_tokens.json"
    GlobusTransferManager._save_tokens(cache, {"refresh_token": "legacy-token"})
    manager = GlobusTransferManager("source", "dest", "/remote", client_id="custom-client")
    with pytest.raises(TransferAuthenticationRequired, match="--client-id custom-client"):
        manager._get_transfer_client()
    assert json.loads(cache.read_text()) == {"refresh_token": "legacy-token"}


def test_explicit_mapping_and_legacy_layout(monkeypatch, tmp_path):
    manager = GlobusTransferManager("source", "dest", "/remote")
    manager._transfer_client = Mock()
    manager._transfer_client.get_submission_id.return_value = {"value": "submission"}
    manager._transfer_client.submit_transfer.return_value = {"task_id": "transfer"}
    paths = [str(tmp_path / "a/in.xyz"), str(tmp_path / "b/in.xyz")]
    result = manager.transfer_files(paths, remote_subdir="run")
    assert list(result.file_mapping.values()) == [
        "/remote/run/in.xyz",
        "/remote/run/in_1.xyz",
    ]
    client = manager._transfer_client
    payload = client.submit_transfer.call_args.args[0]
    assert isinstance(payload, globus_sdk.TransferData)
    assert [item["destination_path"] for item in payload["DATA"]] == list(result.file_mapping.values())
    mapping = {"/collection/a/in.xyz": "/remote/run/a/in.xyz"}
    prepared = manager.prepare_mapping(mapping)
    assert client.submit_transfer.call_count == 1
    mapping.clear()
    assert manager.submit_prepared(prepared) == "transfer"
    payload = client.submit_transfer.call_args.args[0]
    assert isinstance(payload, globus_sdk.TransferData)
    assert [(item["source_path"], item["destination_path"]) for item in payload["DATA"]] == [
        ("/collection/a/in.xyz", "/remote/run/a/in.xyz")
    ]
    assert payload["verify_checksum"] is True
    assert payload["sync_level"] == 3
    assert payload["label"] == "ChemGraph HPC staging"
    manager.transfer_mapping({"/remote/out": "/collection/out"}, reverse=True)
    payload = client.submit_transfer.call_args.args[0]
    assert (payload["source_endpoint"], payload["destination_endpoint"]) == ("dest", "source")
    assert "client" not in repr(prepared) and "payload" not in repr(prepared)


def test_iri_contracts_filters_history_and_cancel():
    calls = []

    def respond(request):
        calls.append(request)
        if request.method == "DELETE":
            return httpx.Response(204)
        return httpx.Response(200, json=[])

    client = IRIClient(transport=httpx.MockTransport(respond), headers=lambda: {})
    client.jobs(
        "compute", historical=True, limit=10, offset=20, filters={"owner": "user"}
    )
    assert calls[-1].method == "POST"
    assert calls[-1].url.params["offset"] == "20"
    assert calls[-1].url.params["include_spec"] == "false"
    assert json.loads(calls[-1].content) == {"owner": "user"}
    client.jobs("compute", include_spec=True)
    assert calls[-1].url.params["include_spec"] == "true"
    assert client.cancel("compute", "123.host") == {"ok": True}
    client.status("compute", "123.host", historical=True)
    assert calls[-1].url.params["historical"] == "true"
    client.inspect("storage", "/run/result.json", offset=5, size=10)
    assert calls[-1].url.path == "/api/v1/filesystem/view/storage"
    assert calls[-1].url.params["size"] == "10"
    client.inspect("storage", "/run", operation_id="operation")
    assert calls[-1].url.path == "/api/v1/task/operation"


def test_iri_reads_retry_but_submission_does_not():
    calls = []

    def fail(request):
        calls.append(request)
        return httpx.Response(503, text="secret response must not escape")

    client = IRIClient(
        transport=httpx.MockTransport(fail), headers=lambda: {}, sleep=lambda _: None
    )
    with pytest.raises(IRIRequestError) as error:
        client.status("compute", "job")
    assert len(calls) == 3 and "secret" not in str(error.value)
    with pytest.raises(IRIRequestError):
        client.submit("compute", {})
    assert len(calls) == 4


def test_prepared_submission_freezes_payload_and_credentials():
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(200, json={"id": "job"})

    headers = Mock(side_effect=[{"Authorization": "Bearer prepared-token"}])
    client = IRIClient(transport=httpx.MockTransport(respond), headers=headers)
    spec = {"arguments": ["original"]}
    request = client.prepare_submission("compute", spec)
    assert not calls
    spec["arguments"].append("changed")
    assert client.submit_prepared(request) == {"id": "job"}
    assert calls[0].url.path == "/api/v1/compute/job/compute"
    assert calls[0].headers["Authorization"] == "Bearer prepared-token"
    assert json.loads(calls[0].content) == {"arguments": ["original"]}
    headers.assert_called_once()


def test_prepared_submission_response_remains_bounded():
    client = IRIClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=b"a" * 1048577)),
        headers=lambda: {},
    )
    with pytest.raises(ValueError, match="limit"):
        client.submit("compute", {})


@pytest.mark.parametrize("content", [b"a" * 500, b"\xff" * 500])
def test_iri_response_is_bounded(content):
    client = IRIClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=content)),
        headers=lambda: {},
    )
    response = client.request(
        "GET", "/file", read=True, max_bytes=32, allow_truncation=True
    )
    assert response["truncated"]
    assert len(response.get("text", response.get("base64"))) <= 44
    with pytest.raises(ValueError, match="limit"):
        client.request("GET", "/file", read=True, max_bytes=32)


def test_legacy_writes_remain_gated(monkeypatch):
    from chemgraph.tools.alcf_iri_core import dispatch

    monkeypatch.delenv("ALCF_IRI_ALLOW_UNSAFE", raising=False)
    with pytest.raises(RuntimeError, match="Refusing"):
        dispatch("compute", "submit_job", {"machine": "polaris", "jobspec": {}})


def test_dispatch_uses_bounded_redacted_transport_and_retries_reads(monkeypatch):
    import chemgraph.tools.alcf_iri_core as core

    monkeypatch.setattr(core, "_RESOURCE_CACHE", {})
    monkeypatch.setattr(core.time, "sleep", lambda _: None)
    monkeypatch.setenv("ALCF_API_TOKEN", "valid-token")
    monkeypatch.setenv("ALCF_IRI_ALLOW_UNSAFE", "1")
    real_client = httpx.Client
    calls = []
    responses = []

    def respond(request):
        calls.append(request)
        return responses.pop(0)

    monkeypatch.setattr(
        core.httpx,
        "Client",
        lambda **kw: real_client(**{**kw, "transport": httpx.MockTransport(respond)}),
    )

    # Resource lookup and GET share the bounded transport and retry transient errors.
    responses.extend([
        httpx.Response(503, text="secret resource failure"),
        httpx.Response(200, json=[{"name": "Polaris", "id": "polaris-id"}]),
        httpx.Response(200, json={"id": "polaris-id", "current_status": "up"}),
    ])
    result = core.dispatch("status", "get_resource", {"name": "polaris"})
    assert result == {"id": "polaris-id", "current_status": "up"}
    assert [req.headers["Accept-Encoding"] for req in calls] == ["identity"] * 3

    # Read-only POST (list_jobs) retries transient errors; write POST (submit_job) does not.
    calls.clear()
    responses.extend([
        httpx.Response(503, text="secret read failure"),
        httpx.Response(200, json={"jobs": []}),
    ])
    assert core.dispatch("compute", "list_jobs", {"machine": "polaris"}) == {"jobs": []}
    assert len(calls) == 2

    calls.clear()
    responses.append(httpx.Response(503, text="secret backend detail"))
    with pytest.raises(IRIRequestError) as error:
        core.dispatch("compute", "submit_job", {"machine": "polaris", "jobspec": {}})
    assert error.value.status_code == 503
    assert len(calls) == 1 and "secret" not in str(error.value)

    # Oversized and compressed responses are rejected.
    responses.append(httpx.Response(200, content=b"a" * 1048577))
    with pytest.raises(ValueError, match="limit"):
        core.dispatch("facility", "get", {})

    responses.append(
        httpx.Response(200, headers={"Content-Encoding": "gzip"}, stream=httpx.ByteStream(b"compressed"))
    )
    with pytest.raises(RuntimeError, match="content encoding"):
        core.dispatch("facility", "get", {})


def test_dispatch_discards_rejected_token_and_refreshes_once(monkeypatch):
    import chemgraph.tools.alcf_iri_core as core

    monkeypatch.setenv("ALCF_API_TOKEN", "expired")
    real_client = httpx.Client
    calls = []

    def respond(request):
        calls.append(request)
        if request.headers["Authorization"] == "Bearer fresh":
            return httpx.Response(200, json=[{"id": "proj-1"}])
        return httpx.Response(401, json={"detail": "secret auth detail"})

    monkeypatch.setattr(
        core.httpx,
        "Client",
        lambda **kw: real_client(**{**kw, "transport": httpx.MockTransport(respond)}),
    )

    def refresh_success():
        os.environ["ALCF_API_TOKEN"] = "fresh"
        return True

    monkeypatch.setattr(core, "_try_refresh_token", refresh_success)
    assert core.dispatch("account", "list_projects", {}) == [{"id": "proj-1"}]
    assert [req.headers["Authorization"] for req in calls] == [
        "Bearer expired",
        "Bearer fresh",
    ]

    calls.clear()
    monkeypatch.setenv("ALCF_API_TOKEN", "expired")
    monkeypatch.setattr(core, "_try_refresh_token", lambda: False)
    with pytest.raises(IRIRequestError) as error:
        core.dispatch("account", "list_projects", {})
    assert error.value.status_code == 401
    assert "secret" not in str(error.value)
    assert "ALCF_API_TOKEN" not in os.environ
    assert len(calls) == 1


def test_dispatch_errors_point_agent_at_in_chat_recovery(monkeypatch):
    import chemgraph.tools.alcf_iri_core as core

    monkeypatch.setenv("ALCF_API_TOKEN", "expired")
    monkeypatch.setenv("ALCF_IRI_ALLOW_UNSAFE", "1")
    monkeypatch.setattr(core, "_RESOURCE_CACHE", {"polaris": "polaris-id", "eagle": "eagle-id"})
    monkeypatch.setattr(core, "_try_refresh_token", lambda: False)
    real_client = httpx.Client
    responses = []
    monkeypatch.setattr(
        core.httpx,
        "Client",
        lambda **kw: real_client(**{**kw, "transport": httpx.MockTransport(
            lambda request: responses.pop(0))}),
    )

    # The alcf_auth tool is only used for a 401 that names the expired token.
    responses.append(httpx.Response(401, json={"detail": "secret auth detail"}))
    with pytest.raises(IRIRequestError) as error:
        core.dispatch("account", "list_projects", {})
    assert error.value.status_code == 401
    assert "token expired" in str(error.value) and "start_reauth" in str(error.value)
    assert "secret" not in str(error.value)

    # Writes are not retried automatically, so the agent is told it may retry.
    monkeypatch.setenv("ALCF_API_TOKEN", "valid")
    responses.append(httpx.Response(409, json={"detail": "secret conflict"}))
    with pytest.raises(IRIRequestError) as error:
        core.dispatch("compute", "submit_job", {"machine": "polaris", "jobspec": {}})
    assert error.value.status_code == 409
    assert "TRANSIENT" in str(error.value) and "secret" not in str(error.value)

    # Other statuses keep the plain redacted message.
    responses.append(httpx.Response(422, json={"detail": "secret validation"}))
    with pytest.raises(IRIRequestError) as error:
        core.dispatch("compute", "submit_job", {"machine": "polaris", "jobspec": {}})
    assert str(error.value) == "IRI request failed (HTTP 422)."

    # Large file reads are truncated instead of failing.
    responses.append(httpx.Response(200, content=b"a" * 1048577))
    result = core.dispatch("filesystem", "cat", {"machine": "eagle", "path": "/eagle/x"})
    assert result["truncated"] is True and len(result["text"]) == 1048576


def test_iri_authentication_refresh_never_resends_submission(monkeypatch):
    import chemgraph.tools.alcf_iri_core as core

    calls = []
    refresh = Mock(return_value=True)
    monkeypatch.setattr(core, "_try_refresh_token", refresh)

    def response(request):
        calls.append(request)
        return httpx.Response(401 if len(calls) == 1 else 200, json={"id": "job"})

    client = IRIClient(transport=httpx.MockTransport(response), headers=lambda: {})
    assert client.status("compute", "job")["id"] == "job"
    refresh.assert_called_once()
    # A 401 cancellation was not executed, so it is resent once after refresh.
    calls.clear()
    refresh.reset_mock()
    assert client.cancel("compute", "job") == {"id": "job"}
    assert len(calls) == 2
    refresh.assert_called_once()
    calls.clear()
    refresh.reset_mock()
    with pytest.raises(IRIRequestError):
        client.submit("compute", {})
    assert len(calls) == 1
    refresh.assert_not_called()


def test_rejected_iri_token_is_replaced_by_terminal_login(monkeypatch):
    import chemgraph.tools.alcf_iri_core as core

    monkeypatch.setenv("ALCF_API_TOKEN", "expired")
    calls = []

    def respond(request):
        calls.append(request)
        if request.headers["Authorization"] == "Bearer expired":
            return httpx.Response(401)
        return httpx.Response(200, json={"id": "job"})

    def terminal_login():
        os.environ["ALCF_API_TOKEN"] = "fresh"
        return True

    client = IRIClient(transport=httpx.MockTransport(respond))
    with pytest.raises(IRIRequestError) as error:
        client.submit("compute", {})
    assert error.value.status_code == 401 and len(calls) == 1
    # The rejected token is not reused once the token cache has a login.
    assert "ALCF_API_TOKEN" not in os.environ
    monkeypatch.setattr(core, "_try_refresh_token", terminal_login)
    assert client.submit("compute", {}) == {"id": "job"}
    assert calls[-1].headers["Authorization"] == "Bearer fresh"


def test_iri_resource_resolution_is_bounded_and_public(monkeypatch):
    import chemgraph.tools.alcf_iri_core as core

    monkeypatch.setattr(core, "_RESOURCE_CACHE", {})
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(200, json=[{"name": "Polaris", "id": "polaris-id"}])

    headers = Mock(side_effect=AssertionError("public endpoint"))
    client = IRIClient(transport=httpx.MockTransport(respond), headers=headers)
    assert client.resolve_resource("polaris") == "polaris-id"
    assert client.resolve_resource("POLARIS") == "polaris-id"
    assert len(calls) == 1 and calls[0].url.path == "/api/v1/status/resources"
    assert "Authorization" not in calls[0].headers
    headers.assert_not_called()
    oversized = IRIClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=b"a" * 1048577)),
        headers=headers,
    )
    with pytest.raises(ValueError, match="limit"):
        oversized.resolve_resource("aurora")


def test_iri_async_filesystem_contract():
    responses = iter(
        [
            {"task_id": "task", "task_uri": "/api/v1/task/task"},
            {"id": "task", "status": "active", "result": None},
            {"id": "task", "status": "completed", "result": {"content": "hello"}},
        ]
    )
    client = IRIClient(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, json=next(responses))
        ),
        headers=lambda: {},
    )
    assert client.inspect("eagle", "/run/out")["task_id"] == "task"
    assert (
        client.inspect("eagle", "/run/out", operation_id="task")["status"] == "active"
    )
    assert client.inspect("eagle", "/run/out", operation_id="task")["result"] == {
        "content": "hello"
    }


def test_iri_refresh_after_transient_failures_gets_another_request(monkeypatch):
    import chemgraph.tools.alcf_iri_core as core

    statuses = iter([503, 503, 401, 200])
    calls = []
    monkeypatch.setattr(core, "_try_refresh_token", Mock(return_value=True))

    def respond(request):
        calls.append(request)
        return httpx.Response(next(statuses), json={"id": "job"})

    client = IRIClient(transport=httpx.MockTransport(respond), headers=lambda: {}, sleep=lambda _: None)
    assert client.status("compute", "job") == {"id": "job"}
    assert len(calls) == 4


def test_missing_iri_credentials_require_terminal_login():
    calls = []
    client = IRIClient(
        transport=httpx.MockTransport(lambda request: calls.append(request)),
        headers=Mock(side_effect=RuntimeError("secret provider detail")),
    )
    for operation in (
        lambda: client.status("compute", "job"),
        lambda: client.cancel("compute", "job"),
        lambda: client.prepare_submission("compute", {}),
    ):
        with pytest.raises(IRIAuthenticationRequired) as error:
            operation()
        assert "python -m chemgraph.tools.alcf_iri_core login" in str(error.value)
        assert "secret" not in str(error.value)
    assert not calls


def test_iri_terminal_login_saves_token_cache(monkeypatch, tmp_path):
    import chemgraph.tools.alcf_iri_core as core

    cache = tmp_path / "tokens.json"
    monkeypatch.setattr(core, "_TOKENS_PATH", str(cache))
    monkeypatch.delenv("ALCF_API_TOKEN", raising=False)
    auth = Mock()
    auth.oauth2_get_authorize_url.return_value = "https://auth.example/authorize"
    auth.oauth2_exchange_code_for_tokens.return_value.by_resource_server = {
        core._GLOBUS_SCOPE_CLIENT_ID: {"access_token": "access", "refresh_token": "refresh"},
    }
    monkeypatch.setattr(globus_sdk, "NativeAppAuthClient", Mock(return_value=auth))
    output = []
    monkeypatch.setattr("builtins.input", lambda prompt: " code ")
    monkeypatch.setattr("builtins.print", lambda *args: output.append(" ".join(map(str, args))))
    core.main(["login"])
    auth.oauth2_exchange_code_for_tokens.assert_called_once_with("code")
    auth.oauth2_get_authorize_url.assert_called_once_with(
        session_required_policies=[core._GLOBUS_SESSION_POLICY]
    )
    assert json.loads(cache.read_text())["refresh_token"] == "refresh"
    if os.name == "posix":
        assert cache.stat().st_mode & 0o777 == 0o600
    assert [path.name for path in tmp_path.iterdir()] == ["tokens.json"]
    assert "https://auth.example/authorize" in output
    assert os.environ.pop("ALCF_API_TOKEN") == "access"


def _token_response(response_class, status=200, **fields):
    import requests

    raw = requests.Response()
    raw.status_code = status
    raw.url = "https://auth.globus.org/v2/oauth2/token"
    raw.request = requests.Request("POST", raw.url).prepare()
    raw.headers["Content-Type"] = "application/json"
    raw._content = json.dumps(fields).encode()
    if issubclass(response_class, globus_sdk.GlobusAPIError):
        return response_class(raw)
    return response_class(raw, client=Mock())


def _refresh_response(access_token="new", **fields):
    # Real responses report an omitted refresh token as None, not a missing key.
    return _token_response(
        globus_sdk.OAuthRefreshTokenResponse, access_token=access_token,
        expires_in=3600, resource_server="transfer.api.globus.org",
        scope=transfer_module.TRANSFER_SCOPE, token_type="Bearer", other_tokens=[],
        **fields,
    )


@pytest.mark.parametrize("cached", [
    {"access_token": "old", "refresh_token": "refresh", "expires_at_seconds": 1},
    {"refresh_token": "refresh"},
])
def test_refresh_without_replacement_token_keeps_refresh_token(monkeypatch, tmp_path, cached):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    cache = transfer_module._token_file(transfer_module._DEFAULT_CLIENT_ID)
    GlobusTransferManager._save_tokens(cache, cached)
    auth = Mock()
    auth.oauth2_refresh_token.side_effect = lambda _: _refresh_response()
    monkeypatch.setattr(globus_sdk, "NativeAppAuthClient", Mock(return_value=auth))
    manager = GlobusTransferManager("source", "dest", "/remote")
    authorizer = manager._get_transfer_client().authorizer
    assert authorizer.get_authorization_header() == "Bearer new"
    authorizer.expires_at = 1
    authorizer.get_authorization_header()
    assert [call.args for call in auth.oauth2_refresh_token.call_args_list] == [
        ("refresh",), ("refresh",)
    ]
    assert authorizer.refresh_token == "refresh"
    assert json.loads(cache.read_text())["refresh_token"] == "refresh"


def test_terminal_login_replaces_running_manager_credentials(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("builtins.input", lambda _: "authorization-code")
    cache = transfer_module._token_file(transfer_module._DEFAULT_CLIENT_ID)
    GlobusTransferManager._save_tokens(cache, {
        "access_token": "stale", "refresh_token": "old-refresh", "expires_at_seconds": 1,
    })
    auth = Mock()
    auth.oauth2_refresh_token.side_effect = lambda _: _refresh_response()
    auth.oauth2_exchange_code_for_tokens.return_value = Mock(by_resource_server={
        "transfer.api.globus.org": {
            "access_token": "login-token", "refresh_token": "new-refresh",
            "expires_at_seconds": 9999999999,
        },
    })
    monkeypatch.setattr(globus_sdk, "NativeAppAuthClient", Mock(return_value=auth))
    manager = GlobusTransferManager("source", "dest", "/remote")
    stale_client = manager._get_transfer_client()
    transfer_module.authenticate()
    stale_client.authorizer.get_authorization_header()
    assert json.loads(cache.read_text())["refresh_token"] == "new-refresh"
    assert json.loads(cache.read_text())["access_token"] == "login-token"
    client = manager._get_transfer_client()
    assert client is not stale_client
    assert client.authorizer.refresh_token == "new-refresh"
    assert client.authorizer.get_authorization_header() == "Bearer login-token"
    assert manager._get_transfer_client() is client


def test_own_refresh_does_not_rebuild_client(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    cache = transfer_module._token_file(transfer_module._DEFAULT_CLIENT_ID)
    GlobusTransferManager._save_tokens(cache, {
        "access_token": "old", "refresh_token": "refresh", "expires_at_seconds": 1,
    })
    auth = Mock()
    auth.oauth2_refresh_token.side_effect = lambda _: _refresh_response()
    monkeypatch.setattr(globus_sdk, "NativeAppAuthClient", Mock(return_value=auth))
    manager = GlobusTransferManager("source", "dest", "/remote")
    client = manager._get_transfer_client()
    client.authorizer.get_authorization_header()
    assert json.loads(cache.read_text())["access_token"] == "new"
    assert manager._get_transfer_client() is client


def test_refresh_errors_distinguish_login_from_network(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    cache = transfer_module._token_file(transfer_module._DEFAULT_CLIENT_ID)
    GlobusTransferManager._save_tokens(cache, {
        "access_token": "old", "refresh_token": "refresh", "expires_at_seconds": 1,
    })
    auth = Mock()
    monkeypatch.setattr(globus_sdk, "NativeAppAuthClient", Mock(return_value=auth))
    manager = GlobusTransferManager("source", "dest", "/remote")
    auth.oauth2_refresh_token.side_effect = globus_sdk.GlobusConnectionError(
        "unreachable", Exception()
    )
    with pytest.raises(globus_sdk.GlobusConnectionError):
        manager.prepare_mapping({"/a": "/b"})
    auth.oauth2_refresh_token.side_effect = _token_response(
        globus_sdk.AuthAPIError, status=400, error="invalid_grant"
    )
    with pytest.raises(TransferAuthenticationRequired):
        manager.prepare_mapping({"/a": "/b"})


def test_unreadable_cache_requires_login(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    cache = transfer_module._token_file(transfer_module._DEFAULT_CLIENT_ID)
    cache.parent.mkdir()
    cache.write_bytes(b"\xff\xfe")
    with pytest.raises(TransferAuthenticationRequired):
        GlobusTransferManager("source", "dest", "/remote")._get_transfer_client()


@pytest.mark.parametrize("names, expected", [
    (["a/in.xyz", "b/in.xyz", "c/in_1.xyz"], ["in.xyz", "in_1.xyz", "in_1_1.xyz"]),
    (["c/in_1.xyz", "a/in.xyz", "b/in.xyz"], ["in_1.xyz", "in.xyz", "in_2.xyz"]),
    (["a/in.xyz", "a/in.xyz", "b/in"], ["in.xyz", "in"]),
])
def test_legacy_layout_allocates_unique_destinations(tmp_path, names, expected):
    manager = GlobusTransferManager("source", "dest", "/remote")
    manager._transfer_client = Mock()
    manager._transfer_client.submit_transfer.return_value = {"task_id": "transfer"}
    result = manager.transfer_files([str(tmp_path / name) for name in names], remote_subdir="run")
    destinations = [f"/remote/run/{name}" for name in expected]
    assert list(result.file_mapping.values()) == destinations
    payload = manager._transfer_client.submit_transfer.call_args.args[0]
    assert [item["destination_path"] for item in payload["DATA"]] == destinations


def test_terminal_login_can_require_identity_domain(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("builtins.input", lambda _: "authorization-code")
    auth = Mock()
    auth.oauth2_exchange_code_for_tokens.return_value = Mock(by_resource_server={
        "transfer.api.globus.org": {"access_token": "a", "refresh_token": "r"},
    })
    monkeypatch.setattr(globus_sdk, "NativeAppAuthClient", Mock(return_value=auth))
    transfer_module.main([])
    assert auth.oauth2_get_authorize_url.call_args.kwargs == {}
    transfer_module.main(["--domain", "alcf.anl.gov"])
    assert auth.oauth2_get_authorize_url.call_args.kwargs == {
        "session_required_single_domain": ["alcf.anl.gov"], "prompt": "login",
    }


def test_transfer_error_details_reports_required_domain():
    error = _token_response(
        globus_sdk.TransferAPIError, status=502,
        code="ExternalError.DirListingFailed.LoginFailed", request_id="kRpKmsfOL",
        message="Login Failed: secret server detail",
        authorization_parameters={"session_required_single_domain": ["alcf.anl.gov", "bad domain"]},
    )
    details = transfer_module.transfer_error_details(error)
    assert details == {
        "http_status": 502, "code": "ExternalError.DirListingFailed.LoginFailed",
        "request_id": "kRpKmsfOL", "required_domains": ["alcf.anl.gov"],
    }


class _InterleavedEnv(MutableMapping):
    """Environment whose removals run a hook first, to force a thread interleaving."""

    def __init__(self, data, on_delete):
        self.data = dict(data)
        self.on_delete = on_delete

    def __getitem__(self, key):
        return self.data[key]

    def __setitem__(self, key, value):
        self.data[key] = value

    def __delitem__(self, key):
        self.on_delete()
        del self.data[key]

    def __iter__(self):
        return iter(self.data)

    def __len__(self):
        return len(self.data)


def test_second_401_lets_next_submission_load_terminal_login(monkeypatch):
    import chemgraph.tools.alcf_iri_core as core

    cached_token = ["rejected-refresh"]
    monkeypatch.setenv("ALCF_API_TOKEN", "expired")

    def refresh():
        os.environ["ALCF_API_TOKEN"] = cached_token[0]
        return True

    def respond(request):
        if request.headers["Authorization"] == "Bearer terminal-login":
            return httpx.Response(200, json={"id": "job"})
        return httpx.Response(401)

    monkeypatch.setattr(core, "_try_refresh_token", refresh)
    client = IRIClient(transport=httpx.MockTransport(respond))
    with pytest.raises(IRIRequestError):
        client.status("compute", "job")
    assert "ALCF_API_TOKEN" not in os.environ
    # A separate terminal login updates the cache, not this process environment.
    cached_token[0] = "terminal-login"
    assert client.submit("compute", {}) == {"id": "job"}


def test_discarding_a_token_keeps_one_published_concurrently(monkeypatch):
    import chemgraph.tools.alcf_iri_core as core

    publisher = threading.Thread(target=core._publish_token, args=("fresh",))

    def publish_during_removal():
        publisher.start()
        publisher.join(timeout=0.2)

    env = _InterleavedEnv({"ALCF_API_TOKEN": "expired"}, publish_during_removal)
    monkeypatch.setattr(core.os, "environ", env)
    IRIClient._discard_rejected_token({"Authorization": "Bearer expired"})
    publisher.join(timeout=5)
    assert env.data == {"ALCF_API_TOKEN": "fresh"}


def test_concurrent_discards_of_one_token_do_not_raise(monkeypatch):
    import chemgraph.tools.alcf_iri_core as core

    barrier = threading.Barrier(2, timeout=0.3)

    def wait_for_other_removal():
        try:
            barrier.wait()
        except threading.BrokenBarrierError:
            pass

    env = _InterleavedEnv({"ALCF_API_TOKEN": "expired"}, wait_for_other_removal)
    monkeypatch.setattr(core.os, "environ", env)
    errors = []

    def discard():
        try:
            IRIClient._discard_rejected_token({"Authorization": "Bearer expired"})
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=discard) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert not errors and env.data == {}


def test_encoded_iri_responses_are_rejected_unread():
    calls = []

    class Stream(httpx.SyncByteStream):
        iterated = False

        def __iter__(self):
            Stream.iterated = True
            yield b"compressed"

    def respond(request):
        calls.append(request)
        return httpx.Response(200, headers={"Content-Encoding": "gzip"}, stream=Stream())

    client = IRIClient(
        transport=httpx.MockTransport(respond),
        headers=lambda: {"Accept-Encoding": "gzip", "Authorization": "Bearer token"},
    )
    with pytest.raises(RuntimeError, match="content encoding"):
        client.inspect("storage", "/run", operation="ls")
    with pytest.raises(RuntimeError, match="outcome may be unknown"):
        client.submit("compute", {})
    assert not Stream.iterated
    assert [request.headers["Accept-Encoding"] for request in calls] == ["identity"] * 2


@pytest.mark.parametrize("operation", ["submit", "status", "cancel"])
def test_iri_redirects_are_errors(operation):
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(307, headers={"Location": "https://example.org/elsewhere"})

    client = IRIClient(
        transport=httpx.MockTransport(respond), headers=lambda: {}, sleep=lambda _: None
    )
    call = {
        "submit": lambda: client.submit("compute", {}),
        "status": lambda: client.status("compute", "job"),
        "cancel": lambda: client.cancel("compute", "job"),
    }[operation]
    with pytest.raises(IRIRequestError) as error:
        call()
    assert error.value.status_code == 307 and len(calls) == 1


@pytest.mark.parametrize("resource", ["../x", "a?b", "a#b", "..", "a/b", ""])
@pytest.mark.parametrize("operation", ["prepare", "cancel", "status", "jobs", "inspect"])
def test_iri_resource_must_be_a_path_segment(resource, operation):
    calls = []
    headers = Mock(return_value={})
    client = IRIClient(
        transport=httpx.MockTransport(lambda request: calls.append(request)), headers=headers
    )
    call = {
        "prepare": lambda: client.prepare_submission(resource, {}),
        "cancel": lambda: client.cancel(resource, "job"),
        "status": lambda: client.status(resource, "job"),
        "jobs": lambda: client.jobs(resource),
        "inspect": lambda: client.inspect(resource, "/run"),
    }[operation]
    with pytest.raises(ValueError, match="resolve_resource"):
        call()
    assert not calls
    headers.assert_not_called()


def test_iri_file_views_allow_escaped_content():
    body = json.dumps({"content": "\x00" * 65536}).encode()
    assert len(body) > 131072
    client = IRIClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=body)),
        headers=lambda: {},
    )
    assert client.inspect("storage", "/run/f", size=65536)["content"] == "\x00" * 65536
    polled = client.inspect("storage", "/run/f", size=65536, operation_id="task")
    assert polled["content"] == "\x00" * 65536
    assert client.inspect("storage", "/run", operation="ls")["truncated"]


def test_iri_auth_errors_explain_recovery():
    message = str(IRIRequestError(401))
    assert "python -m chemgraph.tools.alcf_iri_core login" in message
    assert "restart" in message


def _iri_cache(monkeypatch, tmp_path, tokens, env_token=None):
    import chemgraph.tools.alcf_iri_core as core

    cache = tmp_path / "tokens.json"
    monkeypatch.setattr(core, "_TOKENS_PATH", str(cache))
    monkeypatch.setenv("ALCF_API_TOKEN", "unused")
    if env_token:
        monkeypatch.setenv("ALCF_API_TOKEN", env_token)
    else:
        monkeypatch.delenv("ALCF_API_TOKEN")
    core._save_iri_tokens(tokens)
    return core, cache


def _iri_refresh_response(access_token="new", **fields):
    import chemgraph.tools.alcf_iri_core as core

    # Real responses report an omitted refresh token as None, not a missing key.
    return _token_response(
        globus_sdk.OAuthRefreshTokenResponse, access_token=access_token,
        expires_in=3600, resource_server=core._GLOBUS_SCOPE_CLIENT_ID,
        scope=core._GLOBUS_SCOPE, token_type="Bearer", other_tokens=[], **fields,
    )


def test_iri_refresh_without_replacement_token_keeps_refresh_token(monkeypatch, tmp_path):
    core, cache = _iri_cache(
        monkeypatch, tmp_path, {"access_token": "old", "refresh_token": "refresh"}
    )
    auth = Mock()
    auth.oauth2_refresh_token.side_effect = lambda _: _iri_refresh_response()
    monkeypatch.setattr(globus_sdk, "NativeAppAuthClient", Mock(return_value=auth))
    assert core._try_refresh_token() and core._try_refresh_token()
    assert [call.args for call in auth.oauth2_refresh_token.call_args_list] == [
        ("refresh",), ("refresh",)
    ]
    assert json.loads(cache.read_text())["refresh_token"] == "refresh"
    if os.name == "posix":
        assert cache.stat().st_mode & 0o777 == 0o600
    assert os.environ["ALCF_API_TOKEN"] == "new"


@pytest.mark.parametrize("env_token", [None, "rejected"])
def test_iri_refresh_adopts_a_login_that_finished_meanwhile(monkeypatch, tmp_path, env_token):
    core, cache = _iri_cache(
        monkeypatch, tmp_path, {"access_token": "old", "refresh_token": "old-refresh"},
        env_token,
    )
    login = {"access_token": "login-token", "refresh_token": "login-refresh"}

    def refresh(_):
        # A terminal login in another process replaces the cache meanwhile.
        core._save_iri_tokens(login)
        return _iri_refresh_response(access_token="stale")

    auth = Mock()
    auth.oauth2_refresh_token.side_effect = refresh
    monkeypatch.setattr(globus_sdk, "NativeAppAuthClient", Mock(return_value=auth))
    assert core._try_refresh_token()
    assert os.environ["ALCF_API_TOKEN"] == "login-token"
    assert json.loads(cache.read_text()) == login


def test_iri_login_during_refresh_commit_wins(monkeypatch, tmp_path):
    core, cache = _iri_cache(
        monkeypatch, tmp_path, {"access_token": "old", "refresh_token": "old-refresh"}
    )
    login = {"access_token": "login-token", "refresh_token": "login-refresh"}
    pending = Mock()
    pending.oauth2_exchange_code_for_tokens.return_value.by_resource_server = {
        core._GLOBUS_SCOPE_CLIENT_ID: login,
    }
    save, threads = core._save_iri_tokens, []

    def save_refresh(data):
        if data["access_token"] == "refreshed":
            # An in-process login finishing mid-commit must wait for the lock.
            monkeypatch.setattr(core, "_PENDING_AUTH_CLIENT", pending)
            threads.append(threading.Thread(target=core._complete_reauth, args=("code",)))
            threads[0].start()
            threads[0].join(0.2)
        save(data)

    monkeypatch.setattr(core, "_save_iri_tokens", save_refresh)
    auth = Mock()
    auth.oauth2_refresh_token.side_effect = lambda _: _iri_refresh_response("refreshed")
    monkeypatch.setattr(globus_sdk, "NativeAppAuthClient", Mock(return_value=auth))
    assert core._try_refresh_token()
    threads[0].join()
    assert os.environ["ALCF_API_TOKEN"] == "login-token"
    assert json.loads(cache.read_text()) == login
