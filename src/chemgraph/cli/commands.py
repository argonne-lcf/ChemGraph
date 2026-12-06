"""Command implementations for the ChemGraph CLI.

Each public function corresponds to a CLI action: running a query,
starting interactive mode, managing sessions, etc.
"""

from __future__ import annotations

import logging
import os
import sys
import time
import uuid
from asyncio import CancelledError
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from contextlib import contextmanager
from copy import deepcopy
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

from rich.panel import Panel
from rich.console import Console
from rich.markup import escape
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.prompt import Confirm, Prompt
from rich.table import Table
from rich.text import Text

from chemgraph.agent.deepagent_backend import (
    DEEPAGENT_ENV_ALLOWLIST,
    resolve_workspace,
)
from chemgraph.agent.approvals import ApprovalMode, normalize_approval_mode
from chemgraph.agent.interrupts import (
    collect_pending_interrupts,
    is_tool_review as _is_tool_review,
    interrupt_question as _interrupt_question,
    normalize_interrupts,
)
from chemgraph.skills.runtime import resolve_skill_dirs
from chemgraph.graphs.deep_agent import normalize_skill_sources
from chemgraph.graphs.workspace import create_cli_workspace_backend
from chemgraph.memory.graph_config import validate_configuration_id
from chemgraph.registry.tools import RegistryError
from chemgraph.agent.usage import UsageCollector, combine_usage
from chemgraph.memory.store import SessionStore
from chemgraph.memory.durable import delete_durable_session
from chemgraph.cli.checkpoint_runtime import (
    DEFAULT_CHECKPOINT_DB,
    CheckpointRuntime,
)
from chemgraph.cli.history import enable_input_history
from chemgraph.cli.preflight import show_report, show_startup_report
from chemgraph.models.endpoints import (
    ModelRequest,
    missing_credential_help,
)
from chemgraph.models.endpoints.registry import select_endpoint
from chemgraph.models.supported_models import (
    DEFAULT_REASONING_EFFORT_BY_MODEL,
    REASONING_EFFORTS_BY_MODEL,
)
from chemgraph.utils.async_utils import run_async_callable
from chemgraph.utils.workflow_utils import get_removed_workflow_message

from chemgraph.cli.formatting import (
    console,
    create_session_header,
    create_interactive_help,
    action_review_summary,
    build_action_review,
    format_response,
    format_token_usage,
    StreamMessageRenderer,
    ToolEventRenderer,
    _safe_path_text,
    _safe_review_text,
    show_tool_output_log,
    tool_output_log,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Workflow helpers
# ---------------------------------------------------------------------------

def _anchor_skill_dirs(skill_dirs: Sequence[str] | None) -> tuple[str, ...]:
    """Retain invocation-relative host paths without checking filesystem access."""
    return tuple(
        str(Path(source).expanduser().absolute())
        for source in normalize_skill_sources(skill_dirs)
    )


# All workflow types registered in ChemGraph.workflow_map
ALL_WORKFLOW_TYPES = [
    "single_agent",
    "main_agent",
    "deep_agent",
    "multi_agent",
    "graspa",
    "mock_agent",
    "graspa_mcp",
    "rag_agent",
    "single_agent_xanes",
    "molecular_docking",
    "single_agent_iri",
]

# Common aliases so users can type the "obvious" name.
WORKFLOW_ALIASES: Dict[str, str] = {
    "deepagent": "deep_agent",
    "graspa_agent": "graspa",
    "iri": "single_agent_iri",
}


def resolve_workflow(name: str) -> str:
    """Resolve a workflow name, applying aliases.

    Parameters
    ----------
    name : str
        Workflow name or supported alias.

    Returns
    -------
    str
        Canonical workflow name.
    """
    return WORKFLOW_ALIASES.get(name, name)


# ---------------------------------------------------------------------------
# API-key validation
# ---------------------------------------------------------------------------


def check_api_keys(
    model_name: str,
    *,
    base_url: str | None = None,
) -> tuple[bool, str]:
    """Check if required API keys are available for *model_name*.

    Parameters
    ----------
    model_name : str
        Model identifier selected for a run.

    Returns
    -------
    tuple[bool, str]
        ``(is_available, error_message)``. The message is empty when the
        required credentials are available or not required.
    """
    try:
        spec = select_endpoint(ModelRequest(model=model_name, base_url=base_url))
    except ValueError as exc:
        return False, str(exc)

    policy = spec.credential
    if not policy.required:
        return True, ""
    if policy.env_var and os.getenv(policy.env_var):
        return True, ""
    return False, missing_credential_help(policy)


# ---------------------------------------------------------------------------
# Agent initialization
# ---------------------------------------------------------------------------

_INIT_TIMEOUT_SECONDS = 30

# Kept as an alias for existing imports; the list lives with the shared
# backend builder used by both the CLI and the Streamlit UI.
_DEEPAGENT_ENV_ALLOWLIST = DEEPAGENT_ENV_ALLOWLIST


def _create_experimental_deepagent_backend(
    workspace: str | None,
    *,
    require_confirmation: bool = True,
):
    """Create the explicitly approved development-only host-shell backend."""
    root = resolve_workspace(workspace)
    shown = _safe_path_text(str(root))

    console.print(
        Panel(
            # Literal text: a workspace name must never be read as Rich markup.
            Text(_safe_review_text((
                f"The workspace agent starts its shell in {shown}. Its file tools use "
                "real host paths: they take absolute paths (a relative path is read "
                "from /) and can reach any host file; reads outside the workspace "
                "need approval unless approvals are disabled. Neither the "
                "shell nor the file tools are confined to that directory. "
                if os.name != "nt" else
                "The workspace agent can read and modify files under "
                f"{shown} and can run arbitrary shell commands on this host. The "
                "shell is not confined to that directory. "
            )
            + (
                "Every shell command and file mutation will require approval."
                if require_confirmation
                else "Default tool approvals are disabled for this run."
            ))),
            title="[bold red]Experimental host-shell access[/bold red]",
            style="red",
        )
    )
    if require_confirmation and not Confirm.ask(
        "Enable host file and shell access?",
        default=False,
    ):
        raise RuntimeError("Host file and shell access was not approved.")

    return create_cli_workspace_backend(root)


def initialize_agent(
    model_name: str,
    workflow_type: str,
    structured_output: bool,
    return_option: str,
    generate_report: bool,
    recursion_limit: int,
    base_url: Optional[str] = None,
    argo_user: Optional[str] = None,
    verbose: bool = False,
    human_supervised: bool = False,
    tools: Optional[list] = None,
    on_event: Optional[Any] = None,
    enable_deepagent: bool = False,
    deepagent_workspace: str | None = None,
    deepagent_skills: Sequence[str] | None = None,
    deepagent_auto_approve: bool = False,
    checkpointer: Any | None = None,
    reasoning_effort: str | None = None,
    max_retries: int = 1,
    terminal_tool_names: tuple[str, ...] = (),
    deepagent_discover_skills: bool = True,
    deepagent_user_skills_dir: str | None = None,
    deepagent_skill_dirs: Sequence[str] | None = None,
    deepagent_tool_registry: Any | None = None,
    workspace: str | None = None,
    skills: Sequence[str] | None = None,
    skill_dirs: Sequence[str] | None = None,
    discover_skills: bool = True,
    user_skills_dir: str | None = None,
    tool_registry: Any | None = None,
    agent_registry: Any | None = None,
    subagent_names: Sequence[str] | None = None,
    main_agent_prompt: str | None = None,
    configuration_id: str | None = None,
    log_dir: str | None = None,
    model_endpoint=None,
    approval_mode: ApprovalMode | None = None,
    _raise_configuration_errors: bool = False,
    preflight: bool = True,
) -> Any:
    """Initialize a ChemGraph agent with progress indication.

    Uses a thread-pool executor for the timeout so it works on all
    platforms.

    Parameters
    ----------
    model_name : str
        LLM model identifier.
    workflow_type : str
        ChemGraph workflow name or alias.
    structured_output : bool
        Whether to request structured final output.
    return_option : str
        Agent return mode, such as ``"state"`` or ``"last_message"``.
    generate_report : bool
        Whether the agent should generate an HTML report.
    recursion_limit : int
        LangGraph recursion limit for the run.
    base_url : str, optional
        Custom model endpoint URL.
    argo_user : str, optional
        Argo username for Argo-hosted models.
    verbose : bool, optional
        Whether to print initialization details.
    human_supervised : bool, optional
        Whether to enable human-interrupt tooling.
    tools : list, optional
        Custom tools for MCP-backed workflows, or supervisor-level tools for
        ``main_agent``. The default chemistry subagent retains its built-ins.
    enable_deepagent : bool, optional
        Enable the development-only workspace worker for ``main_agent``.
    deepagent_workspace : str, optional
        Root directory exposed to the development-only local backend.
    deepagent_discover_skills : bool, optional
        Discover personal and project skill directories for local workspaces.
    deepagent_user_skills_dir : str, optional
        Resolved personal skill root retained when restoring a session.
    deepagent_skill_dirs : sequence of str, optional
        Host skill collections, resolved independently of the workspace.
    deepagent_tool_registry : ToolRegistry, optional
        Local catalog available on demand in the standalone Deep Agent.
        None selects built-ins; an empty registry disables discovery.
    deepagent_skills : sequence of str, optional
        Ordered backend-relative Agent Skills directories.
    deepagent_auto_approve : bool, optional
        Disable tool-review interrupts for standalone ``deep_agent``. This is
        intended only for explicitly trusted, isolated headless runs.

    Returns
    -------
    Any
        Initialized ``ChemGraph`` instance, or ``None`` when initialization
        fails.
    """
    # Resolve workflow alias before initializing.
    workflow_type = resolve_workflow(workflow_type)
    try:
        migration_message = get_removed_workflow_message(workflow_type)
        if migration_message:
            raise ValueError(migration_message)
        approval_mode = normalize_approval_mode(
            workflow_type, approval_mode, deepagent_auto_approve=deepagent_auto_approve,
        )
        if enable_deepagent and workflow_type != "main_agent":
            raise ValueError(
                "The experimental Deep Agent is available only with main_agent."
            )
        uses_deepagent = enable_deepagent or workflow_type == "deep_agent"
        if deepagent_workspace is not None and not uses_deepagent:
            raise ValueError(
                "deepagent_workspace requires enable_deepagent=True or the "
                "deep_agent workflow."
            )
        if deepagent_skills and not uses_deepagent:
            raise ValueError(
                "deepagent_skills requires enable_deepagent=True or the "
                "deep_agent workflow."
            )
        if deepagent_skill_dirs and not uses_deepagent:
            raise ValueError(
                "deepagent_skill_dirs requires enable_deepagent=True or the "
                "deep_agent workflow."
            )
        if deepagent_tool_registry is not None and workflow_type != "deep_agent":
            raise ValueError("deepagent_tool_registry requires the deep_agent workflow.")
        if deepagent_auto_approve and workflow_type != "deep_agent":
            raise ValueError(
                "deepagent_auto_approve is available only for the deep_agent workflow."
            )
        if deepagent_auto_approve and not deepagent_workspace:
            raise ValueError(
                "deepagent_auto_approve requires an explicit deepagent_workspace."
            )

        if workspace is not None and workflow_type != "main_agent":
            raise ValueError("workspace requires the main_agent workflow.")
        validate_configuration_id(configuration_id)
        if workspace is not None and (not isinstance(workspace, str) or not workspace.strip()):
            raise ValueError("Workspace must be a non-empty host directory path.")
        if subagent_names is not None:
            from chemgraph.registry.agents import AgentRegistry
            if not isinstance(subagent_names, Sequence) or isinstance(subagent_names, (str, bytes)):
                raise ValueError("subagents must be a list of worker names.")
            registry = agent_registry if agent_registry is not None else AgentRegistry()
            if not all(isinstance(name, str) and name.strip() for name in subagent_names):
                raise ValueError("subagents must contain non-empty strings.")
            subagent_names = tuple(registry.resolve_name(name) for name in subagent_names)
            if len(set(subagent_names)) != len(subagent_names):
                raise ValueError("Duplicate subagent names or aliases.")
            if enable_deepagent and "deep_agent" in subagent_names:
                raise ValueError("deep_agent is already selected; omit --deepagent.")
        skills = normalize_skill_sources(skills)
        skill_dirs = resolve_skill_dirs(skill_dirs)
        if not isinstance(discover_skills, bool):
            raise TypeError("discover_skills must be a boolean.")
        deepagent_skills = normalize_skill_sources(deepagent_skills)
        deepagent_skill_dirs = resolve_skill_dirs(deepagent_skill_dirs)
    except (TypeError, ValueError, RegistryError) as exc:
        if _raise_configuration_errors:
            raise
        console.print(f"[red]{escape(str(exc))}[/red]")
        return None

    if preflight and workflow_type in {"main_agent", "deep_agent"}:
        show_startup_report()

    backend = None
    if workspace is not None:
        try:
            backend = _create_experimental_deepagent_backend(
                workspace, **({"require_confirmation": False} if approval_mode == "bypass" else {}),
            )
        except (RuntimeError, ValueError, OSError) as exc:
            if _raise_configuration_errors:
                raise ValueError(str(exc)) from exc
            console.print(f"[red]{escape(str(exc))}[/red]")
            return None

    deepagent_backend = None
    if uses_deepagent:
        try:
            deepagent_backend = _create_experimental_deepagent_backend(
                deepagent_workspace,
                require_confirmation=approval_mode != "bypass",
            )
        except (RuntimeError, ValueError, OSError) as exc:
            if _raise_configuration_errors:
                raise ValueError(str(exc)) from exc
            console.print(f"[red]{escape(str(exc))}[/red]")
            return None

    if verbose:
        console.print("[blue]Initializing agent with:[/blue]")
        console.print(f"  Model: {model_name}")
        console.print(f"  Workflow: {workflow_type}")
        console.print(f"  Structured Output: {structured_output}")
        console.print(f"  Return Option: {return_option}")
        console.print(f"  Generate Report: {generate_report}")
        console.print(f"  Human Supervised: {human_supervised}")
        console.print(f"  Recursion Limit: {recursion_limit}")
        console.print(f"  Deep Agent: {uses_deepagent}")
        if deepagent_skills:
            console.print(f"  Deep Agent Skills: {len(deepagent_skills)} source(s)")
        for directory in deepagent_skill_dirs:
            console.print(f"  Deep Agent Host Skills: {escape(directory)}")
        if base_url:
            console.print(f"  Base URL: {base_url}")
        if argo_user:
            console.print(f"  Argo User: {argo_user}")
        if reasoning_effort:
            console.print(f"  Reasoning Effort: {reasoning_effort}")
        if tools:
            console.print(f"  MCP Tools: {len(tools)} loaded")

    # Check API keys before attempting initialization
    api_key_available, error_msg = check_api_keys(model_name, base_url=base_url)
    if not api_key_available:
        console.print(f"[red]{error_msg}[/red]")
        return None

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Initializing ChemGraph agent...", total=None)

        def _create_agent() -> Any:
            """Create the ChemGraph agent inside the initialization worker.

            Returns
            -------
            Any
                Initialized ``ChemGraph`` instance.
            """
            from chemgraph.agent.llm_agent import ChemGraph, PromptConfig

            return ChemGraph(
                model_name=model_name,
                workflow_type=workflow_type,
                backend=backend,
                tool_registry=tool_registry,
                agent_registry=agent_registry,
                skills=skills or None,
                skill_dirs=skill_dirs or None,
                discover_skills=discover_skills,
                user_skills_dir=user_skills_dir,
                subagent_names=subagent_names,
                prompts=PromptConfig(main_agent=main_agent_prompt),
                configuration_id=configuration_id,
                base_url=base_url,
                log_dir=log_dir,
                **({"_model_endpoint": model_endpoint} if model_endpoint is not None else {}),
                argo_user=argo_user,
                generate_report=generate_report,
                return_option=return_option,
                recursion_limit=recursion_limit,
                structured_output=structured_output,
                human_supervised=human_supervised,
                tools=tools,
                on_event=on_event,
                enable_deepagent=enable_deepagent,
                deepagent_backend=deepagent_backend,
                deepagent_tool_registry=deepagent_tool_registry,
                deepagent_skills=deepagent_skills,
                deepagent_skill_dirs=deepagent_skill_dirs,
                deepagent_discover_skills=deepagent_discover_skills,
                deepagent_user_skills_dir=deepagent_user_skills_dir,
                deepagent_auto_approve=deepagent_auto_approve,
                approval_mode=approval_mode,
                checkpointer=checkpointer,
                reasoning_effort=reasoning_effort,
                max_retries=max_retries,
                terminal_tool_names=terminal_tool_names,
            )

        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(_create_agent)
                agent = future.result(timeout=_INIT_TIMEOUT_SECONDS)

            progress.update(task, description="[green]Agent initialized successfully!")
            if workflow_type in {"deep_agent", "main_agent"}:
                registry = getattr(agent, "tool_registry" if workflow_type == "main_agent"
                                   else "deepagent_tool_registry", None)
                count = len(registry.names()) if registry is not None else 0
                console.print(
                    f"Local tools: {count} discoverable (loaded on demand)"
                    if count else "Local tools: discovery disabled"
                )
            time.sleep(0.5)
            return agent

        except FuturesTimeoutError:
            progress.update(task, description="[red]Agent initialization timed out!")
            console.print(
                f"[red]Agent initialization timed out after {_INIT_TIMEOUT_SECONDS}s[/red]"
            )
            console.print(
                "[dim]This might indicate network issues or invalid API credentials[/dim]"
            )
            return None
        except Exception as e:
            if _raise_configuration_errors and isinstance(e, (TypeError, ValueError, RegistryError)):
                raise
            progress.update(task, description="[red]Agent initialization failed!")
            console.print(f"[red]Error initializing agent: {escape(str(e))}[/red]")

            err_str = str(e).lower()
            if model_name.startswith("codex:"):
                console.print(
                    "[dim]Install the Codex CLI separately, install the optional "
                    "chemgraph\\[codex] extra, then run `codex login` and choose "
                    "ChatGPT authentication.[/dim]"
                )
            elif "authentication" in err_str or "api" in err_str:
                console.print(
                    "[dim]This looks like an API key issue. Check your credentials.[/dim]"
                )
            elif "connection" in err_str or "network" in err_str:
                console.print(
                    "[dim]This looks like a network connectivity issue.[/dim]"
                )
            return None


# ---------------------------------------------------------------------------
# Query execution
# ---------------------------------------------------------------------------

# Thread-ID counter for interactive mode so each query gets unique state.
_thread_counter: int = 0
_interactive_usage: ContextVar[dict | None] = ContextVar("interactive_usage", default=None)


class _AutoMode:
    """REPL-only switch that approves tool reviews; never saved with a session."""

    enabled = False
    # Bypass launches cannot turn reviews back on, so they cannot enter auto mode.
    available = True
    # Each resume gets a fresh recursion limit, so this count stops a looping agent.
    approved = 0


# Auto-approved actions in a row before the user is asked again.
_AUTO_APPROVE_LIMIT = 50

# Set only by interactive_mode, so headless and direct callers always review.
_review_auto_mode: ContextVar[_AutoMode | None] = ContextVar("review_auto_mode", default=None)


def _next_thread_id() -> int:
    """Return the next interactive-mode thread ID.

    Returns
    -------
    int
        Incremented thread ID.
    """
    global _thread_counter
    _thread_counter += 1
    return _thread_counter


def print_token_usage(owner: Any, *, stderr: bool = False, suffix: str | None = None) -> None:
    """Print locally collected counters without adding conversation messages."""
    usage = getattr(owner, "last_usage", None)
    if isinstance(usage, dict) or suffix:
        destination = Console(stderr=True) if stderr else console
        text = format_token_usage(usage) if isinstance(usage, dict) else Text(style="dim")
        if suffix:
            text.append((" · " if text else "") + suffix)
        destination.print(text)


def _print_interactive_usage(owner: Any) -> None:
    usage = getattr(owner, "last_usage", None)
    thread_id = getattr(owner, "thread_id", None)
    if thread_id is None and isinstance(usage, dict):
        thread_id = usage.get("thread_id")
    session_id = getattr(owner, "session_id", None)
    suffix = f"thread {thread_id}" if thread_id is not None else (
        f"session {session_id}" if session_id else None
    )
    print_token_usage(owner, suffix=suffix)


@contextmanager
def _working_progress(description: str = "Working…"):
    """Show elapsed time for one execution segment, outside user prompts."""
    original_stdout, original_stderr = sys.stdout, sys.stderr
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TimeElapsedColumn(),
        TextColumn("· Ctrl-C to interrupt", style="dim"),
        console=console,
        transient=True,
    ) as progress:
        progress.add_task(description, total=None)
        # StreamHandlers retain the streams from their creation, bypassing
        # Rich's live redirection unless we temporarily update them too.
        redirected = {}
        try:
            loggers = [logging.getLogger(), *list(logging.Logger.manager.loggerDict.values())]
            for owner in loggers:
                if not isinstance(owner, logging.Logger):
                    continue
                for handler in owner.handlers:
                    if not isinstance(handler, logging.StreamHandler) or handler in redirected:
                        continue
                    for original, live in ((original_stdout, sys.stdout), (original_stderr, sys.stderr)):
                        if handler.stream is original and live is not original:
                            redirected[handler] = original
                            handler.setStream(live)
                            break
            yield
        finally:
            for handler, original in redirected.items():
                handler.setStream(original)


def _report_failed_usage(operation):
    """Finalize usage and, unless suppressed, print failures and cancellation."""
    @wraps(operation)
    def run(owner, *args, **kwargs):
        result = None
        cancelled = False
        previous_operation = getattr(owner, "_usage_operation", 0)
        try:
            result = operation(owner, *args, **kwargs)
            return result
        except (KeyboardInterrupt, EOFError, CancelledError):
            cancelled = True
            raise
        finally:
            collector = getattr(owner, "_usage", None)
            executed = getattr(owner, "_usage_operation", 0) != previous_operation
            if executed and isinstance(collector, UsageCollector):
                collector.finish(
                    "cancelled" if cancelled else "failed" if result is None
                    else getattr(result, "status", "completed")
                )
                if result is None and kwargs.get("report_failure_usage", True):
                    print_token_usage(owner, stderr=kwargs.get("usage_stderr", False))
            summaries = _interactive_usage.get()
            if summaries is not None and (executed or result is not None):
                summary = getattr(owner, "session_usage", None)
                if isinstance(summary, dict):
                    store = getattr(owner, "session_store", None)
                    session_id = getattr(owner, "session_id", None) or getattr(owner, "thread_id", None)
                    summaries[(getattr(store, "db_path", None), session_id)] = deepcopy(summary)
    return run


def _report_session_usage(operation):
    """Print session counters once when the interactive CLI exits."""
    @wraps(operation)
    def run(*args, **kwargs):
        summaries = {}
        token = _interactive_usage.set(summaries)
        try:
            return operation(*args, **kwargs)
        finally:
            _interactive_usage.reset(token)
            if summaries:
                totals = combine_usage(list(summaries.values()))
                rendered = format_token_usage(totals).plain
                console.print("Session " + rendered[0].lower() + rendered[1:], markup=False)
    return run


@_report_failed_usage
def run_query(
    agent: Any,
    query: str,
    thread_id: Optional[int] = None,
    verbose: bool = False,
    resume_from: Optional[str] = None,
    *,
    usage_stderr: bool = False,
) -> Any:
    """Execute a query and display its streamed activity and remaining response.

    When the graph pauses for human input (``HumanInputRequired``), the
    spinner is stopped, the question is shown in a Rich panel, and the
    user is prompted for a response.  The graph is then resumed with the
    user's answer and the spinner restarts.  This loop repeats until the
    graph completes or a non-interrupt error occurs.

    Parameters
    ----------
    agent : Any
        Initialized ChemGraph-like agent with ``run`` and ``workflow`` methods.
    query : str
        User query to execute.
    thread_id : int, optional
        LangGraph thread identifier. A new ID is allocated when omitted.
    verbose : bool, optional
        Whether to print execution details.
    resume_from : str, optional
        Previous ChemGraph session ID to load as context.
    usage_stderr : bool
        Send failure/cancellation usage to stderr for non-interactive callers.

    Returns
    -------
    Any
        Agent result, resumed graph result, or ``None`` on failure.
    """
    if thread_id is None:
        thread_id = _next_thread_id()
    renderer = StreamMessageRenderer(console, verbose=verbose)
    previous = getattr(agent, "message_renderer", None)
    renderer.begin_turn()
    agent.message_renderer = renderer.render
    try:
        with _tool_activity(agent, verbose=verbose):
            result = _run_query(agent, query, thread_id, verbose, resume_from, renderer)
            if result:
                renderer.hand_off(result)
                format_response(result, verbose=verbose, exclude=renderer.excludes)
            return result
    finally:
        renderer.finish()
        agent.message_renderer = previous


def _run_query(agent, query, thread_id, verbose, resume_from, renderer):
    from langgraph.errors import GraphInterrupt
    from langgraph.types import Command
    from chemgraph.agent.llm_agent import HumanInputRequired

    if verbose:
        console.print(f"[blue]Executing query:[/blue] {query}")
        console.print(f"[blue]Thread ID:[/blue] {thread_id}")
        if resume_from:
            console.print(f"[blue]Resuming from session:[/blue] {resume_from}")

    config = {"configurable": {"thread_id": thread_id}}
    max_interrupts = 10  # safety guard
    interrupt_count = 0

    # --- First invocation: run the full agent.run() ---
    try:
        with _working_progress():
            result = run_async_callable(
                lambda: agent.run(query, config=config, resume_from=resume_from)
            )
        return result
    except HumanInputRequired as hir:
        pending_interrupts = hir.interrupts
        config = hir.resume_config or config
    except Exception as e:
        renderer.flush()
        console.print(f"[red]Error processing query: {e}[/red]")
        return None

    # --- Interrupt-resume loop ---
    # The spinner's `with` block has exited, so the terminal is free
    # for interactive user input.
    while pending_interrupts:
        interrupt_count += sum(
            not _is_tool_review(pending.payload) for pending in pending_interrupts
        )
        if interrupt_count > max_interrupts:
            console.print(
                "[red]Exceeded maximum number of human interrupts. Aborting.[/red]"
            )
            return None

        if len(pending_interrupts) > 1:
            if any(not pending.id for pending in pending_interrupts):
                console.print(
                    "[red]Multiple pending interrupts do not expose stable "
                    "IDs and cannot be resumed safely.[/red]"
                )
                return None

        renderer.flush()  # Prose before a question belongs above the prompt.
        try:
            answers = [
                _prompt_for_interrupt(pending.payload)
                for pending in pending_interrupts
            ]
            if len(pending_interrupts) == 1:
                human_answer = answers[0]
            else:
                human_answer = {
                    pending.id: answer
                    for pending, answer in zip(
                        pending_interrupts,
                        answers,
                        strict=True,
                    )
                }

        except (TypeError, ValueError) as exc:
            console.print(f"[red]Error processing query: {escape(str(exc))}[/red]")
            return None

        # Resume the graph, streaming messages so tool-call parameters
        # are printed just like the initial invocation.
        resume_config = dict(config)
        resume_config.setdefault("recursion_limit", agent.recursion_limit)

        async def _resume_stream():
            """Resume an interrupted graph and stream updates until completion.

            Returns
            -------
            dict or None
                Final streamed graph state.
            """
            prev_msgs: list = []
            last_st = None
            found_interrupts = []
            bare_interrupt = False
            try:
                async for s in agent.workflow.astream(
                    Command(resume=human_answer),
                    stream_mode="values",
                    config=resume_config,
                ):
                    if "__interrupt__" in s:
                        found_interrupts.extend(
                            normalize_interrupts(s["__interrupt__"])
                        )
                    if "messages" in s and s["messages"] != prev_msgs:
                        try:
                            renderer.render(s["messages"])
                        except Exception:
                            logger.debug("Could not display a message.", exc_info=True)
                        prev_msgs = s["messages"]
                    last_st = s
            except GraphInterrupt as exc:
                raw = exc.args[0] if exc.args else ()
                found_interrupts.extend(normalize_interrupts(raw))
                bare_interrupt = not raw
            except BaseException:
                try:
                    await agent.apersist_run_state(resume_config)
                except Exception:
                    logger.debug("Could not save the resumed workflow checkpoint.", exc_info=True)
                raise
            try:
                snapshot = await agent.workflow.aget_state(resume_config)
            except Exception:
                snapshot = None
            next_interrupts = collect_pending_interrupts(
                found_interrupts, snapshot, fallback=bare_interrupt,
            )
            if next_interrupts:
                await agent.apersist_run_state(resume_config)
                raise HumanInputRequired(
                    _interrupt_question(next_interrupts[0].payload),
                    payload=next_interrupts[0].payload,
                    interrupts=next_interrupts,
                )
            if last_st is None:
                return None
            return await agent.afinalize_completed_run(last_st, resume_config, query)

        try:
            with _working_progress():
                result = run_async_callable(_resume_stream)

            if result is None:
                console.print("[red]Resume produced no output.[/red]")
                return None

            return result
        except HumanInputRequired as hir:
            pending_interrupts = hir.interrupts
        except Exception as e:
            console.print(f"[red]Error processing query: {e}[/red]")
            return None

    return None


def create_main_agent_session(
    agent: Any,
    *,
    thread_id: str | None = None,
    checkpoint_db: str | None = None,
):
    """Create the CLI session driver for a constructed main-agent workflow."""
    from chemgraph.agent.main_session import MainAgentSession

    metadata = agent.main_agent_metadata.model_copy(deep=True)
    if checkpoint_db is not None:
        metadata.checkpoint_backend = "AsyncSqliteSaver"
        metadata.checkpoint_db = os.path.abspath(os.path.expanduser(checkpoint_db))
    return MainAgentSession(
        agent.workflow,
        thread_id=thread_id or agent.session_id,
        recursion_limit=agent.recursion_limit,
        session_store=agent.session_store,
        session_metadata=metadata,
    )


def make_tool_event_renderer(*, verbose: bool = False, subagents_only: bool = False):
    """Return a fresh tool-event renderer; ``subagents_only`` for Deep Agent runs."""
    return ToolEventRenderer(console, verbose=verbose, subagents_only=subagents_only)


@contextmanager
def _tool_activity(owner: Any, *, verbose: bool, session: bool = False):
    """Own callback display and the output log for one CLI operation, including resumes."""
    from chemgraph.agent.events import _AstreamEventCallback
    from chemgraph.agent.usage import add_callbacks

    tool_output_log.start_turn()
    config = getattr(owner, "config", None)
    if (session and not isinstance(config, dict)) or (
        not session and getattr(owner, "workflow_type", None) != "deep_agent"
    ):
        yield
        return
    renderer = make_tool_event_renderer(verbose=verbose, subagents_only=not session)
    previous = getattr(owner, "on_event", None)
    if session:
        owner.config = add_callbacks(config, [_AstreamEventCallback(renderer, owner.thread_id)])
    else:
        def on_event(event, payload):
            renderer(event, payload)
            if previous is not None:
                previous(event, payload)
        owner.on_event = on_event
    try:
        yield
    finally:
        renderer.finish()
        if session:
            owner.config = config
        else:
            owner.on_event = previous


def _clear_pending_review_input() -> None:
    """Discard TTY typeahead so an earlier Enter cannot approve a new action."""
    try:
        if not sys.stdin.isatty():
            return
        if sys.platform == "win32":
            import msvcrt

            while msvcrt.kbhit():
                msvcrt.getwch()
        else:
            import termios

            try:
                termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
            except termios.error:
                pass
    except (ImportError, AttributeError, OSError, ValueError):
        # Embedded consoles may advertise a TTY without a usable file descriptor.
        pass


def _prompt_for_interrupt(payload: Any, *, restored: bool = False) -> Any:
    """Render one interrupt and collect its resume value.

    Auto mode never approves a ``restored`` review, which an earlier launch proposed.
    """
    auto_mode = _review_auto_mode.get()
    if not _is_tool_review(payload):
        if auto_mode is not None:
            auto_mode.approved = 0
        console.print(
            Panel(
                _interrupt_question(payload),
                title="[bold yellow]Agent needs your input[/bold yellow]",
                style="yellow",
            )
        )
        return Prompt.ask("[bold cyan]Your response[/bold cyan]")

    review_configs = {
        item.get("action_name"): item
        for item in payload["review_configs"]
        if isinstance(item, dict)
    }
    decisions = []
    for index, action in enumerate(payload["action_requests"], start=1):
        if not isinstance(action, dict):
            raise ValueError("Invalid tool approval request.")
        name = str(action.get("name", "unknown"))
        config = review_configs.get(name, {})
        allowed = [
            item
            for item in config.get("allowed_decisions", [])
            if item in {"approve", "reject"}
        ]
        if not allowed:
            raise ValueError(
                f"Tool action {name!r} does not allow approve/reject."
            )
        auto_on = auto_mode is not None and auto_mode.enabled and "approve" in allowed
        auto_approve = auto_on and not restored and auto_mode.approved < _AUTO_APPROVE_LIMIT
        panel, truncated = build_action_review(
            action, index, len(payload["action_requests"]), viewable=not auto_approve,
        )
        console.print(panel)
        # Keep the preview so auto-approved commands remain visible.
        if auto_approve:
            auto_mode.approved += 1
            console.print("[dim]Auto-approved (auto mode)[/dim]")
            decisions.append({"type": "approve"})
            continue
        if auto_on:
            console.print(
                "[yellow]Auto mode: this action was pending in the restored "
                "session, so it needs your review.[/yellow]"
                if restored else
                f"[yellow]Auto mode approved {_AUTO_APPROVE_LIMIT} actions in a "
                "row; review this one to continue.[/yellow]"
            )
        offer_auto = auto_mode is not None and auto_mode.available and "approve" in allowed
        default = "approve" if "approve" in allowed else "reject"
        if "approve" in allowed:
            console.print("1. Approve this action (Enter / y)", markup=False)
        if "reject" in allowed:
            shortcut = "Enter / n" if default == "reject" else "n"
            console.print(f"2. Reject this action ({shortcut})", markup=False)
        if offer_auto:
            console.print(
                "3. Approve and auto-approve the rest of this session (3 / auto)",
                markup=False,
            )
        if "reject" in allowed:
            console.print(
                "Or type instructions to skip this action and revise it.",
                markup=False,
            )
        while True:
            console.print(action_review_summary(action))
            if truncated:
                console.print("v. View the full action before deciding", markup=False)
            _clear_pending_review_input()
            answer = Prompt.ask(
                "[bold cyan]Decision[/bold cyan]", default=default, console=console,
            ).strip()
            command = answer.casefold()
            if truncated and command in {"v", "view"}:
                full_panel, _ = build_action_review(
                    action, index, len(payload["action_requests"]), full=True,
                )
                with console.pager(styles=False, links=False):
                    console.print(full_panel)
                continue
            if not command:
                decision = {"type": default}
            elif command in {"1", "y", "yes", "a", "approve"}:
                decision = {"type": "approve"}
            elif command in {"2", "n", "no", "r", "reject"}:
                decision = {"type": "reject"}
            elif offer_auto and command in {"3", "auto"}:
                auto_mode.enabled = True
                console.print(
                    "[yellow]Auto mode on: tool actions are approved without "
                    "asking for the rest of this session. Use /auto off to "
                    "review again.[/yellow]"
                )
                decision = {"type": "approve"}
            else:
                decision = {"type": "reject", "message": answer}
            if decision["type"] in allowed:
                decisions.append(decision)
                if auto_mode is not None:
                    auto_mode.approved = 0
                break
            console.print(
                "[yellow]That response is not allowed for this action. "
                "Use one of the displayed choices.[/yellow]"
            )
    return {"decisions": decisions}


def _main_agent_failure_hint(session: Any) -> None:
    if getattr(session, "failed", False):
        console.print(
            "[yellow]The checkpoint can be resumed with the `/retry` command.[/yellow]"
        )


@_report_failed_usage
def _run_main_agent_operation(
    session: Any,
    operation: Any,
    *,
    progress_description: str,
    checkpoint_runtime: CheckpointRuntime | None = None,
    interactive: bool = True,
    report_failure_usage: bool = True,
    restored: bool = False,
    verbose: bool = False,
) -> Any:
    """Run one operation; headless callers own printing when reporting is disabled.

    With ``restored``, the first interrupts came from a checkpoint and are always asked.
    """
    with _tool_activity(session, verbose=verbose, session=True):
        from chemgraph.agent.main_session import IncompatibleCheckpointError

        try:
            with _working_progress(progress_description):
                result = (
                    checkpoint_runtime.run(operation)
                    if checkpoint_runtime is not None
                    else run_async_callable(operation)
                )
        except IncompatibleCheckpointError as exc:
            if not interactive:
                raise
            console.print(f"[red]{escape(str(exc))}[/red]")
            return None
        except Exception as exc:
            console.print(f"[red]Error processing main-agent session: {exc}[/red]")
            _main_agent_failure_hint(session)
            return None

        interrupt_count = 0
        while interactive and result.status == "waiting_for_user" and result.interrupts:
            interrupt_count += sum(
                not _is_tool_review(pending.payload) for pending in result.interrupts
            )
            if interrupt_count > 10:
                console.print(
                    "[red]Exceeded maximum number of nested clarifications.[/red]"
                )
                return None

            try:
                answers: Any
                if len(result.interrupts) == 1:
                    pending = result.interrupts[0]
                    answers = _prompt_for_interrupt(pending.payload, restored=restored)
                else:
                    if any(not pending.id for pending in result.interrupts):
                        raise ValueError("Multiple pending interrupts require stable IDs.")
                    answers = {}
                    for pending in result.interrupts:
                        answers[pending.id] = _prompt_for_interrupt(
                            pending.payload, restored=restored,
                        )
                restored = False

                with _working_progress(progress_description):
                    result = (
                        checkpoint_runtime.run(lambda: session.resume(answers))
                        if checkpoint_runtime is not None
                        else run_async_callable(lambda: session.resume(answers))
                    )
            except IncompatibleCheckpointError as exc:
                console.print(f"[red]{escape(str(exc))}[/red]")
                return None
            except Exception as exc:
                console.print(f"[red]Error resuming main-agent session: {exc}[/red]")
                _main_agent_failure_hint(session)
                return None

        return result


def run_main_agent_query(
    session: Any,
    query: str,
    verbose: bool = False,
    checkpoint_runtime: CheckpointRuntime | None = None,
    *,
    interactive: bool = True,
) -> Any:
    """Run one main-agent turn and resolve nested clarifications."""
    if verbose:
        console.print(f"[blue]Main-agent thread:[/blue] {session.thread_id}")

    return _run_main_agent_operation(
        session,
        lambda: session.run(query),
        progress_description="Working…",
        verbose=verbose,
        checkpoint_runtime=checkpoint_runtime,
        interactive=interactive,
        report_failure_usage=interactive,
    )


def retry_main_agent_session(
    session: Any,
    verbose: bool = False,
    checkpoint_runtime: CheckpointRuntime | None = None,
) -> Any:
    """Retry the failed operation for one main-agent session."""
    if verbose:
        console.print(f"[blue]Main-agent thread:[/blue] {session.thread_id}")
    return _run_main_agent_operation(
        session,
        session.retry,
        progress_description="Retrying main-agent operation...",
        verbose=verbose,
        checkpoint_runtime=checkpoint_runtime,
    )


def restore_main_agent_session(
    session: Any,
    *,
    checkpoint_runtime: CheckpointRuntime | None = None,
    interactive: bool = True,
    verbose: bool = False,
) -> Any:
    """Restore one durable thread and immediately resolve pending interrupts."""
    return _run_main_agent_operation(
        session,
        session.restore,
        progress_description="Restoring main-agent thread...",
        checkpoint_runtime=checkpoint_runtime,
        interactive=interactive,
        report_failure_usage=interactive,
        restored=True,
        verbose=verbose,
    )


# ---------------------------------------------------------------------------
# Session management
# ---------------------------------------------------------------------------


def list_sessions(limit: int = 20, db_path: Optional[str] = None) -> None:
    """Display recent sessions in a formatted table.

    Parameters
    ----------
    limit : int, optional
        Maximum number of sessions to display.
    db_path : str, optional
        Path to the session SQLite database.
    """
    store = SessionStore(db_path=db_path)
    sessions = store.list_sessions(limit=limit)

    if not sessions:
        console.print("[dim]No sessions found.[/dim]")
        return

    console.print(Panel(f"Recent Sessions ({len(sessions)})", style="bold cyan"))

    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Session ID", style="cyan", width=10)
    table.add_column("Title", style="white", width=40)
    table.add_column("Model", style="green", width=16)
    table.add_column("Workflow", style="yellow", width=14)
    table.add_column("Queries", style="white", justify="right", width=8)
    table.add_column("Messages", style="white", justify="right", width=9)
    table.add_column("Children", style="white", justify="right", width=8)
    table.add_column("Status", style="magenta", width=16)
    table.add_column("Date", style="dim", width=16)

    for s in sessions:
        table.add_row(
            s.session_id,
            s.title or "[dim]Untitled[/dim]",
            s.model_name,
            s.workflow_type,
            str(s.query_count),
            str(s.message_count),
            str(s.child_run_count),
            s.status,
            s.updated_at.strftime("%Y-%m-%d %H:%M"),
        )

    console.print(table)
    console.print(
        "\n[dim]Use 'chemgraph session show <id>' to view a session. "
        "Prefix matching is supported.[/dim]"
    )


def show_session(
    session_id: str,
    db_path: Optional[str] = None,
    max_content: int = 500,
) -> None:
    """Display a session's full conversation.

    Parameters
    ----------
    session_id : str
        Session ID or unique session prefix.
    db_path : str, optional
        Path to the session SQLite database.
    max_content : int, optional
        Maximum number of characters displayed for each message.
    """
    store = SessionStore(db_path=db_path)
    session = store.get_session(session_id)

    if session is None:
        console.print(
            f"[red]Session '{session_id}' not found. "
            f"The ID may be ambiguous or nonexistent.[/red]"
        )
        console.print("[dim]Use 'chemgraph session list' to see available sessions.[/dim]")
        return

    # Session metadata header
    meta_table = Table(show_header=False, box=None, padding=(0, 2))
    meta_table.add_column("Key", style="bold cyan")
    meta_table.add_column("Value")
    meta_table.add_row("Session ID", session.session_id)
    meta_table.add_row("Title", session.title or "Untitled")
    meta_table.add_row("Model", session.model_name)
    meta_table.add_row("Workflow", session.workflow_type)
    meta_table.add_row("Queries", str(session.query_count))
    meta_table.add_row("Status", session.status)
    meta_table.add_row("Child Runs", str(session.child_run_count))
    meta_table.add_row("Created", session.created_at.strftime("%Y-%m-%d %H:%M:%S"))
    meta_table.add_row("Updated", session.updated_at.strftime("%Y-%m-%d %H:%M:%S"))
    if session.log_dir:
        meta_table.add_row("Log Dir", session.log_dir)

    console.print(Panel(meta_table, title="Session Info", style="bold cyan"))

    if not session.messages:
        console.print("[dim]No messages in this session.[/dim]")
        return

    # Display conversation
    console.print(f"\n[bold]Conversation ({len(session.messages)} messages):[/bold]\n")

    for msg in session.messages:
        if msg.role == "human":
            label = "[bold cyan]User[/bold cyan]"
        elif msg.role == "ai":
            label = "[bold green]Assistant[/bold green]"
        elif msg.role == "tool":
            tool_label = f" ({msg.tool_name})" if msg.tool_name else ""
            label = f"[bold yellow]Tool{tool_label}[/bold yellow]"
        else:
            label = f"[dim]{msg.role}[/dim]"

        content = msg.content
        if max_content and len(content) > max_content:
            content = (
                content[:max_content]
                + f"\n... [truncated, {len(msg.content)} chars total]"
            )

        timestamp = msg.timestamp.strftime("%H:%M:%S") if msg.timestamp else ""

        console.print(f"  {label} [dim]{timestamp}[/dim]")
        console.print(f"    {content}\n")

    for child in session.child_runs:
        child_title = (
            f"{child.agent_name} · {child.status} · {child.run_id[:8]}"
        )
        console.print(Panel(child.delegated_task, title=child_title, style="magenta"))
        if child.error_text:
            console.print(f"  [red]{escape(child.error_text)}[/red]")
        for msg in child.messages:
            tool_label = f" ({msg.tool_name})" if msg.tool_name else ""
            console.print(f"  [bold]{msg.role}{tool_label}[/bold]: {msg.content}")


def delete_session_cmd(session_id: str, db_path: Optional[str] = None) -> None:
    """Delete a session from the database.

    Parameters
    ----------
    session_id : str
        Session ID or unique session prefix to delete.
    db_path : str, optional
        Path to the session SQLite database.
    """
    store = SessionStore(db_path=db_path)

    # Show session info before deleting
    session = store.get_session(session_id)
    if session is None:
        console.print(f"[red]Session '{session_id}' not found.[/red]")
        return

    console.print(
        f"[yellow]Deleting session: {session.session_id} "
        f"({session.title or 'Untitled'})[/yellow]"
    )

    try:
        deleted = delete_durable_session(store, session_id)
    except Exception as exc:
        console.print(
            f"[red]Could not fully delete the session: {escape(str(exc))}[/red]"
        )
        return
    if deleted:
        console.print("[green]Session deleted.[/green]")
    else:
        console.print("[red]Failed to delete session.[/red]")


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def save_output(content: str, output_file: str) -> bool:
    """Save UTF-8 output to a file and return whether the write succeeded.

    Parameters
    ----------
    content : str
        Text content to write.
    output_file : str
        Destination file path.
    """
    try:
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(content)
        console.print(f"[green]Output saved to: {output_file}[/green]")
        return True
    except Exception as e:
        console.print(f"[red]Error saving output: {escape(str(e))}[/red]")
        return False


# ---------------------------------------------------------------------------
# Interactive REPL
# ---------------------------------------------------------------------------


_INTERACTIVE_COMMANDS = {
    "auto",
    "clear",
    "config",
    "doctor",
    "expand",
    "help",
    "history",
    "model",
    "new",
    "quit",
    "resume",
    "retry",
    "show",
    "workflow",
}
_INTERACTIVE_SLASH_ALIASES = {
    "exit": "quit",
    "q": "quit",
}


def _parse_interactive_input(query: str) -> tuple[str, str] | None:
    """Parse explicit slash commands; leave plain text for the agent."""
    stripped = query.strip()
    if not stripped.startswith("/"):
        return None

    command_text = stripped[1:].strip()
    if not command_text:
        return "unknown", ""
    parts = command_text.split(maxsplit=1)
    name = parts[0]
    argument = parts[1] if len(parts) == 2 else ""
    name = _INTERACTIVE_SLASH_ALIASES.get(name.lower(), name.lower())
    if name not in _INTERACTIVE_COMMANDS:
        return "unknown", name
    return name, argument.strip()


def _main_agent_options(config):
    """Compatibility adapter for callers requesting only workspace settings."""
    from chemgraph.agent.configuration import validate_cli_configuration, workspace_arguments

    validate_cli_configuration(config)
    return workspace_arguments(config)


def validate_main_agent_approval(config, approval_mode):
    """Require launch authorization to match the saved graph before rebuilding it."""
    if config.approval_mode != approval_mode:
        raise ValueError(
            "The saved session's approval mode does not match this launch. "
            "Bypass sessions require --dangerously-skip-approvals on every launch; "
            "reviewed sessions must be resumed without it. Start a new session to change modes."
        )


def _initialize_saved_main_agent(config, *, return_option, checkpointer, argo_user=None, verbose=False,
                                 model_name=None, reasoning_effort=None, approval_mode="review",
                                 _raise_configuration_errors=False, preflight=True):
    from chemgraph.agent.configuration import restoration_arguments

    validate_main_agent_approval(config, approval_mode)
    options = restoration_arguments(config)
    if model_name is not None:
        options["model_name"] = model_name
        options["reasoning_effort"] = reasoning_effort
        if model_name != config.model_name:
            options.pop("model_endpoint")
            options["base_url"] = config.model_endpoint.base_url if config.model_endpoint.configured_base_url else None
    return initialize_agent(
        options.pop("model_name"), options.pop("workflow_type"),
        options.pop("structured_output"), return_option,
        options.pop("generate_report"), options.pop("recursion_limit"),
        checkpointer=checkpointer, argo_user=argo_user, verbose=verbose,
        _raise_configuration_errors=_raise_configuration_errors, preflight=preflight, **options,
    )


def _print_main_agent_restore_configuration(thread_id, config):
    """Show the saved settings before requesting access to their workspace."""
    console.print(f"[blue]Using saved main-agent configuration for session {escape(thread_id)}.[/blue]")
    console.print("[dim]Saved graph settings take precedence over current CLI flags and TOML settings.[/dim]")
    workers = config.subagent_names
    table = Table.grid(padding=(0, 2))
    table.add_column(no_wrap=True)
    table.add_column(overflow="fold")
    for label, value in (
        ("Workspace", config.workspace or "checkpoint files (no direct shell)"),
        ("Approval mode", config.approval_mode),
        ("Skills", ", ".join((*config.skills, *config.skill_dirs)) or "bundled skills"),
        ("Skill discovery", "enabled" if config.discover_skills else "disabled"),
        ("Worker catalog", ", ".join(workers) or "disabled"),
        ("Tool catalog", ", ".join(config.registry_tool_names) or "disabled"),
    ):
        table.add_row(label, escape(value))
    console.print(table)


_record_input: ContextVar[Callable[[str], None]] = ContextVar("record_cli_input")


def _interactive_session(operation):
    """Scope auto approvals and explicit input history to one REPL session."""
    @wraps(operation)
    def run(*args, **kwargs):
        with enable_input_history() as record_input:
            token = _review_auto_mode.set(_AutoMode())
            history_token = _record_input.set(record_input)
            try:
                return operation(*args, **kwargs)
            finally:
                _record_input.reset(history_token)
                _review_auto_mode.reset(token)
    return run


@_report_session_usage
@_interactive_session
def interactive_mode(
    model: str = "gpt-4o-mini",
    workflow: str = "single_agent",
    structured: bool = False,
    return_option: str = "state",
    generate_report: bool = True,
    human_supervised: bool = False,
    recursion_limit: int = 200,
    base_url: Optional[str] = None,
    argo_user: Optional[str] = None,
    verbose: bool = False,
    tools: Optional[list] = None,
    enable_deepagent: bool = False,
    deepagent_workspace: str | None = None,
    deepagent_skills: Sequence[str] | None = None,
    deepagent_auto_approve: bool = False,
    checkpoint_db: str | None = None,
    resume_session: str | None = None,
    deepagent_discover_skills: bool = True,
    deepagent_user_skills_dir: str | None = None,
    deepagent_skill_dirs: Sequence[str] | None = None,
    deepagent_tool_registry: Any | None = None,
    workspace: str | None = None,
    skills: Sequence[str] | None = None,
    skill_dirs: Sequence[str] | None = None,
    discover_skills: bool = True,
    user_skills_dir: str | None = None,
    tool_registry: Any | None = None,
    subagent_names: Sequence[str] | None = None,
    main_agent_prompt: str | None = None,
    configuration_id: str | None = None,
    approval_mode: ApprovalMode | None = None,
    reasoning_effort: str | None = None,
    preflight: bool = True,
) -> int | None:
    """Start interactive REPL mode for ChemGraph CLI.

    Accepts the same configuration parameters as a normal run so that
    ``--config`` and CLI flags are honoured when entering interactive
    mode.

    Parameters
    ----------
    model : str, optional
        Initial model selection.
    workflow : str, optional
        Initial workflow selection.
    structured : bool, optional
        Whether structured output is requested.
    return_option : str, optional
        Agent return mode.
    generate_report : bool, optional
        Whether report generation is enabled.
    human_supervised : bool, optional
        Whether human supervision tools are enabled.
    recursion_limit : int, optional
        LangGraph recursion limit.
    base_url : str, optional
        Custom model endpoint URL.
    argo_user : str, optional
        Argo username for Argo-hosted models.
    verbose : bool, optional
        Whether to print diagnostic output.
    tools : list, optional
        Custom tool list for MCP-backed workflows.
    enable_deepagent : bool, optional
        Whether to add the experimental workspace Deep Agent whenever the
        selected workflow is ``main_agent``.
    deepagent_workspace : str, optional
        Local workspace used by the experimental host-shell backend.
    deepagent_discover_skills : bool, optional
        Discover personal and project skill directories for local workspaces.
    deepagent_user_skills_dir : str, optional
        Resolved personal skill root retained when restoring a session.
    deepagent_skill_dirs : sequence of str, optional
        Host skill collections, resolved independently of the workspace.
    deepagent_tool_registry : ToolRegistry, optional
        Local catalog available on demand in the standalone Deep Agent.
        None selects built-ins; an empty registry disables discovery.
    deepagent_skills : sequence of str, optional
        Ordered backend-relative Agent Skills directories.
    deepagent_auto_approve : bool, optional
        Disable action approvals for a standalone Deep Agent. The CLI rejects
        this option in interactive mode.
    reasoning_effort : str, optional
        Reasoning effort for models with verified support.
    """
    workflow = resolve_workflow(workflow)
    try:
        approval_mode = normalize_approval_mode(
            resolve_workflow(workflow), approval_mode, deepagent_auto_approve=deepagent_auto_approve,
        )
    except ValueError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        return 2
    auto_mode = _review_auto_mode.get()
    auto_mode.available = approval_mode != "bypass"

    if workspace is not None and (not isinstance(workspace, str) or not workspace.strip()):
        console.print("[red]Workspace must be a non-empty host directory path.[/red]")
        return
    main_options = {
        "workspace": str(Path(workspace).expanduser().absolute()) if workspace is not None else None,
        "skills": skills,
        "skill_dirs": skill_dirs,
        "discover_skills": discover_skills,
        "user_skills_dir": user_skills_dir,
        "tool_registry": tool_registry,
        "subagent_names": subagent_names,
        "main_agent_prompt": main_agent_prompt,
        "configuration_id": configuration_id,
    }
    checkpoint_runtime: CheckpointRuntime | None = None
    checkpoint_saver = None
    restored_thread_id: str | None = None
    stored_graph_config = None
    max_retries = 1
    terminal_tool_names: tuple[str, ...] = ()
    if resume_session:
        resolved = SessionStore().get_session_metadata(resume_session)
        if resolved is None:
            console.print(
                f"[red]Durable main-agent session '{resume_session}' was not found.[/red]"
            )
            return
        if resolved[1] is None:
            console.print(
                f"[red]Session '{resume_session}' exists but is not a durable "
                "main-agent thread.[/red]"
            )
            return
        restored_thread_id, stored_metadata = resolved
        if stored_metadata.checkpoint_backend == "memory":
            console.print(
                f"[red]Session '{resume_session}' used a process-local checkpoint "
                "and cannot be restored after its owner process exits.[/red]"
            )
            return
        if stored_metadata.checkpoint_backend not in {None, "AsyncSqliteSaver"}:
            console.print(
                f"[red]Session '{resume_session}' uses a caller-owned external "
                "checkpointer and cannot be restored by the CLI.[/red]"
            )
            return
        stored_graph_config = stored_metadata.graph_config
        try:
            validate_main_agent_approval(stored_graph_config, approval_mode)
            main_options = _main_agent_options(stored_graph_config)
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return 2
        _print_main_agent_restore_configuration(restored_thread_id, stored_graph_config)
        model = stored_graph_config.model_name
        workflow = "main_agent"
        recursion_limit = stored_graph_config.recursion_limit
        structured = stored_graph_config.structured_output
        generate_report = stored_graph_config.generate_report
        human_supervised = stored_graph_config.human_supervised
        enable_deepagent = stored_graph_config.enable_deepagent
        deepagent_workspace = stored_graph_config.deepagent_workspace
        deepagent_skills = stored_graph_config.deepagent_skills
        deepagent_skill_dirs = stored_graph_config.deepagent_skill_dirs
        deepagent_discover_skills = stored_graph_config.deepagent_discover_skills
        deepagent_user_skills_dir = stored_graph_config.deepagent_user_skills_dir
        reasoning_effort = stored_graph_config.reasoning_effort
        max_retries = stored_graph_config.max_retries
        terminal_tool_names = stored_graph_config.terminal_tool_names
        checkpoint_db = stored_metadata.checkpoint_db or checkpoint_db
    else:
        try:
            # Freeze paths before startup prompts or later workflow commands can
            # change cwd. Strict access checks belong to Deep Agent initialization.
            deepagent_skill_dirs = _anchor_skill_dirs(deepagent_skill_dirs)
            main_options["skill_dirs"] = _anchor_skill_dirs(main_options["skill_dirs"])
        except (TypeError, ValueError, RuntimeError, OSError) as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return

    if workflow == "main_agent":
        checkpoint_runtime = CheckpointRuntime()
        try:
            checkpoint_saver = checkpoint_runtime.open_sqlite(
                checkpoint_db or DEFAULT_CHECKPOINT_DB
            )
        except Exception as exc:
            checkpoint_runtime.close()
            console.print(f"[red]Could not open checkpoint database: {exc}[/red]")
            return

    main_configuration = stored_graph_config

    def initialize_selection(selected_model, selected_workflow, selected_reasoning):
        if selected_workflow == "main_agent" and main_configuration is not None and main_configuration.cli_restorable:
            return _initialize_saved_main_agent(
                main_configuration, return_option=return_option, checkpointer=checkpoint_saver,
                argo_user=argo_user, verbose=verbose, model_name=selected_model,
                reasoning_effort=selected_reasoning,
                approval_mode=approval_mode,
                preflight=preflight,
            )
        return initialize_agent(
            selected_model,
            selected_workflow,
            structured,
            return_option,
            generate_report,
            recursion_limit,
            base_url=base_url,
            argo_user=argo_user,
            verbose=verbose,
            human_supervised=human_supervised,
            tools=tools,
            enable_deepagent=enable_deepagent and selected_workflow == "main_agent",
            deepagent_workspace=(
                deepagent_workspace
                if selected_workflow == "deep_agent"
                or (enable_deepagent and selected_workflow == "main_agent")
                else None
            ),
            deepagent_discover_skills=deepagent_discover_skills,
            deepagent_user_skills_dir=deepagent_user_skills_dir,
            deepagent_skills=(
                deepagent_skills
                if selected_workflow == "deep_agent"
                or (enable_deepagent and selected_workflow == "main_agent")
                else None
            ),
            deepagent_skill_dirs=(
                deepagent_skill_dirs
                if selected_workflow == "deep_agent"
                or (enable_deepagent and selected_workflow == "main_agent")
                else None
            ),
            deepagent_tool_registry=(
                deepagent_tool_registry if selected_workflow == "deep_agent" else None
            ),
            deepagent_auto_approve=(
                deepagent_auto_approve and selected_workflow == "deep_agent"
            ),
            checkpointer=checkpoint_saver if selected_workflow == "main_agent" else None,
            reasoning_effort=selected_reasoning,
            max_retries=max_retries,
            terminal_tool_names=terminal_tool_names,
            **(main_options if selected_workflow == "main_agent" else {}),
            approval_mode=approval_mode,
            preflight=preflight,
        )

    agent = initialize_selection(model, workflow, reasoning_effort)
    if not agent:
        if checkpoint_runtime is not None:
            checkpoint_runtime.close()
        return
    if workflow == "main_agent":
        main_configuration = getattr(getattr(agent, "runtime_config", None), "saved", main_configuration)
        main_options["workspace"] = str(agent.backend.cwd.resolve()) if getattr(agent, "backend", None) is not None else main_options["workspace"]
        main_options["skill_dirs"] = getattr(agent, "skill_dirs", main_options["skill_dirs"])
        main_options["user_skills_dir"] = getattr(agent, "user_skills_dir", main_options["user_skills_dir"])
    if workflow == "deep_agent" or (enable_deepagent and workflow == "main_agent"):
        deepagent_skill_dirs = getattr(agent, "deepagent_skill_dirs", deepagent_skill_dirs)
    reasoning_effort = getattr(agent, "reasoning_effort", reasoning_effort)

    main_session = (
        create_main_agent_session(
            agent,
            thread_id=restored_thread_id,
            checkpoint_db=checkpoint_db or DEFAULT_CHECKPOINT_DB,
        )
        if workflow == "main_agent"
        else None
    )
    deepagent_user_skills_dir = getattr(
        agent, "deepagent_user_skills_dir", deepagent_user_skills_dir,
    )
    standalone_thread_id = _next_thread_id() if workflow == "deep_agent" else None

    if restored_thread_id and main_session is not None:
        result = restore_main_agent_session(
            main_session,
            checkpoint_runtime=checkpoint_runtime,
            verbose=verbose,
        )
        if result is None:
            if checkpoint_runtime is not None:
                checkpoint_runtime.close()
            return
        if result.status == "failed":
            console.print(
                "[yellow]The restored operation can be continued with /retry.[/yellow]"
            )
        elif result.assistant_response:
            format_response(result, verbose=verbose)
            _print_interactive_usage(main_session)

    def print_header():
        header_workspace = main_options["workspace"] if workflow == "main_agent" else None
        if workflow == "deep_agent":
            header_workspace = getattr(getattr(agent, "deepagent_backend", None), "cwd", deepagent_workspace)
        console.print(create_session_header(
            model, workflow, approval_mode,
            workspace=str(header_workspace) if header_workspace is not None else None,
            auto=auto_mode.enabled,
        ))

    print_header()

    while True:
        try:
            query = Prompt.ask(
                "\n[bold cyan]ChemGraph[/bold cyan]"
                + (" [bold yellow]\\[auto][/bold yellow]" if auto_mode.enabled else "")
            )
            _record_input.get(lambda _value: None)(query)
            auto_mode.approved = 0
            parsed_command = _parse_interactive_input(query)

            if parsed_command is None:
                command = None
                argument = ""
            else:
                command, argument = parsed_command

            if command == "unknown":
                label = f"/{argument}" if argument else "/"
                console.print(
                    f"[red]Unknown interactive command: {label}[/red]"
                )
                console.print("[dim]Type /help to see available commands.[/dim]")
                continue
            if command == "quit":
                if argument:
                    console.print("[red]Usage: /quit[/red]")
                    continue
                console.print("[yellow]Goodbye![/yellow]")
                if checkpoint_runtime is not None:
                    checkpoint_runtime.close()
                break
            elif command == "help":
                if argument:
                    console.print("[red]Usage: /help[/red]")
                    continue
                console.print(create_interactive_help())
                continue
            elif command == "expand":
                if argument:
                    console.print("[red]Usage: /expand[/red]")
                    continue
                show_tool_output_log()
                continue
            elif command in {"new", "clear"}:
                if argument:
                    console.print(f"[red]Usage: /{command}[/red]")
                    continue
                session_id = str(uuid.uuid4())
                if workflow != "main_agent":
                    session_id = session_id[:8]
                new_session = (
                    create_main_agent_session(
                        agent, thread_id=session_id,
                        checkpoint_db=checkpoint_db or DEFAULT_CHECKPOINT_DB,
                    )
                    if workflow == "main_agent" else None
                )
                new_thread_id = _next_thread_id() if workflow == "deep_agent" else None
                agent._reset_session_tracking(session_id)
                main_session = new_session
                standalone_thread_id = new_thread_id
                tool_output_log.start_turn()
                if command == "clear":
                    console.clear()
                print_header()
                console.print(f"[green]Started a new conversation. Session ID: {session_id}[/green]")
                continue
            elif command == "doctor":
                if argument:
                    console.print("[red]Usage: /doctor[/red]")
                    continue
                show_report(console=console)
                continue
            elif command == "config":
                if argument:
                    console.print("[red]Usage: /config[/red]")
                    continue
                console.print(f"Model: {model}")
                console.print(f"Workflow: {workflow}")
                console.print(f"Approval mode: {approval_mode}")
                console.print(f"Auto mode: {'on' if auto_mode.enabled else 'off'}")
                console.print(
                    "Deep Agent: "
                    f"{'enabled' if workflow == 'deep_agent' or (enable_deepagent and workflow == 'main_agent') else 'disabled'}"
                )
                if main_session is not None:
                    console.print(f"Thread ID: {main_session.thread_id}")
                    console.print(f"Failed: {main_session.failed}")
                elif hasattr(agent, "session_id"):
                    console.print(f"Session ID: {agent.session_id}")
                continue
            elif command == "auto":
                setting = argument.casefold()
                if setting not in {"", "on", "off"}:
                    console.print("[red]Usage: /auto \\[on|off][/red]")
                    continue
                if setting and not auto_mode.available:
                    console.print(
                        "[yellow]Approvals are already bypassed for this launch "
                        "(--dangerously-skip-approvals); /auto off cannot restore "
                        "reviews. Restart without the flag to review actions.[/yellow]"
                    )
                    continue
                if setting == "off":
                    auto_mode.enabled = False
                    console.print("[green]Auto mode off: tool actions will be reviewed.[/green]")
                elif setting == "on" and not auto_mode.enabled:
                    console.print(
                        Panel(
                            "Auto mode approves every reviewed tool action, including "
                            "shell commands and file changes, without asking. The "
                            "shell is not confined to the workspace. Questions from "
                            "the agent are still asked. Auto mode lasts until "
                            "/auto off or exit and is never saved with a session.",
                            title="[bold red]Auto mode[/bold red]",
                            style="red",
                        )
                    )
                    if Confirm.ask("Turn on auto mode?", default=False):
                        auto_mode.enabled = True
                        console.print("[yellow]Auto mode on.[/yellow]")
                    else:
                        console.print("Auto mode stays off.")
                else:
                    console.print(
                        f"Auto mode: {'on' if auto_mode.enabled else 'off'}. "
                        "Usage: /auto [on|off]",
                        markup=False,
                    )
                continue
            elif command == "history":
                if argument:
                    console.print("[red]Usage: /history[/red]")
                    continue
                list_sessions()
                continue
            elif command == "show":
                if not argument:
                    console.print("[red]Usage: /show <session_id>[/red]")
                    continue
                show_session(argument)
                continue
            elif command == "resume":
                if not argument:
                    console.print("[red]Usage: /resume <session_id>[/red]")
                    continue
                target = SessionStore().get_session_metadata(argument)
                if target is None and main_session is not None:
                    console.print(f"[red]Session '{argument}' was not found.[/red]")
                    continue
                if target is not None and target[1] is not None:
                    target_id, target_metadata = target
                    if target_metadata.checkpoint_backend == "memory":
                        console.print(
                            "[red]The selected session used a process-local "
                            "checkpoint and is no longer restorable.[/red]"
                        )
                        continue
                    if target_metadata.checkpoint_backend not in {
                        None,
                        "AsyncSqliteSaver",
                    }:
                        console.print(
                            "[red]The selected session uses a caller-owned external "
                            "checkpointer and cannot be restored by the CLI.[/red]"
                        )
                        continue
                    target_config = target_metadata.graph_config
                    try:
                        validate_main_agent_approval(target_config, approval_mode)
                        target_main_options = _main_agent_options(target_config)
                    except ValueError as exc:
                        console.print(f"[red]{escape(str(exc))}[/red]")
                        continue
                    _print_main_agent_restore_configuration(target_id, target_config)
                    candidate_db = (
                        target_metadata.checkpoint_db or DEFAULT_CHECKPOINT_DB
                    )
                    previous_db = (
                        checkpoint_db or DEFAULT_CHECKPOINT_DB
                        if checkpoint_runtime is not None
                        else None
                    )
                    candidate_runtime = checkpoint_runtime or CheckpointRuntime()
                    try:
                        candidate_saver = candidate_runtime.open_sqlite(candidate_db)
                        candidate_agent = _initialize_saved_main_agent(
                            target_config, return_option=return_option, checkpointer=candidate_saver,
                            argo_user=argo_user, verbose=verbose,
                            approval_mode=approval_mode,
                            preflight=preflight,
                        )
                        if candidate_agent is None:
                            raise RuntimeError("Could not recreate the stored agent.")
                        candidate_session = create_main_agent_session(
                            candidate_agent,
                            thread_id=target_id,
                            checkpoint_db=candidate_db,
                        )
                        restored = restore_main_agent_session(
                            candidate_session,
                            checkpoint_runtime=candidate_runtime,
                            verbose=verbose,
                        )
                        if restored is None:
                            raise RuntimeError("The stored thread could not be restored.")
                    except Exception as exc:
                        if checkpoint_runtime is None:
                            candidate_runtime.close()
                        elif (
                            previous_db is not None
                            and os.path.abspath(os.path.expanduser(candidate_db))
                            != os.path.abspath(os.path.expanduser(previous_db))
                        ):
                            try:
                                candidate_runtime.close_sqlite(candidate_db)
                            except Exception:
                                pass
                        console.print(f"[red]Could not restore session: {exc}[/red]")
                        continue
                    checkpoint_runtime = candidate_runtime
                    checkpoint_saver = candidate_saver
                    agent = candidate_agent
                    main_configuration = target_config
                    main_options = target_main_options
                    main_session = candidate_session
                    model = target_config.model_name
                    workflow = "main_agent"
                    checkpoint_db = candidate_db
                    structured = target_config.structured_output
                    generate_report = target_config.generate_report
                    human_supervised = target_config.human_supervised
                    recursion_limit = target_config.recursion_limit
                    reasoning_effort = target_config.reasoning_effort
                    max_retries = target_config.max_retries
                    terminal_tool_names = target_config.terminal_tool_names
                    enable_deepagent = target_config.enable_deepagent
                    deepagent_workspace = target_config.deepagent_workspace
                    deepagent_skills = target_config.deepagent_skills
                    deepagent_skill_dirs = target_config.deepagent_skill_dirs
                    deepagent_discover_skills = target_config.deepagent_discover_skills
                    deepagent_user_skills_dir = target_config.deepagent_user_skills_dir
                    if (
                        previous_db is not None
                        and os.path.abspath(os.path.expanduser(previous_db))
                        != os.path.abspath(os.path.expanduser(candidate_db))
                    ):
                        try:
                            checkpoint_runtime.close_sqlite(previous_db)
                        except Exception as exc:
                            console.print(
                                "[yellow]Could not release the previous checkpoint "
                                f"database: {escape(str(exc))}[/yellow]"
                            )
                    if restored.status == "failed":
                        console.print(
                            "[yellow]The restored operation can be continued with "
                            "/retry.[/yellow]"
                        )
                    elif restored.assistant_response:
                        format_response(restored, verbose=verbose)
                        _print_interactive_usage(main_session)
                    continue
                if main_session is not None:
                    console.print(
                        "[red]The selected session is not a durable main-agent thread.[/red]"
                    )
                    continue
                resume_query = Prompt.ask(
                    "[bold cyan]Enter query to continue with[/bold cyan]"
                )
                if resume_query.strip():
                    run_options = {}
                    if standalone_thread_id is not None:
                        run_options["thread_id"] = standalone_thread_id
                    result = run_query(
                        agent,
                        resume_query,
                        verbose=verbose,
                        resume_from=argument,
                        **run_options,
                    )
                    if result:
                        _print_interactive_usage(main_session if main_session is not None else agent)
                continue
            elif command == "retry":
                if argument:
                    console.print("[red]Usage: /retry[/red]")
                    continue
                if main_session is None:
                    console.print(
                        "[yellow]/retry is available only for the main_agent "
                        "workflow.[/yellow]"
                    )
                    continue
                if checkpoint_runtime is None:
                    result = retry_main_agent_session(main_session, verbose=verbose)
                else:
                    result = retry_main_agent_session(
                        main_session,
                        verbose=verbose,
                        checkpoint_runtime=checkpoint_runtime,
                    )
                if result:
                    format_response(result, verbose=verbose)
                    _print_interactive_usage(main_session if main_session is not None else agent)
                continue
            elif command == "model":
                if not argument:
                    console.print("[red]Usage: /model <name>[/red]")
                    continue
                new_model = argument
                supported_efforts = REASONING_EFFORTS_BY_MODEL.get(new_model)
                if supported_efforts is None:
                    new_reasoning_effort = None
                elif reasoning_effort in supported_efforts:
                    new_reasoning_effort = reasoning_effort
                else:
                    new_reasoning_effort = DEFAULT_REASONING_EFFORT_BY_MODEL[
                        new_model
                    ]
                new_agent = initialize_selection(new_model, workflow, new_reasoning_effort)
                if new_agent:
                    if reasoning_effort is not None and new_reasoning_effort is None:
                        console.print(
                            "[yellow]Reasoning effort was reset because the new "
                            "model does not support it.[/yellow]"
                        )
                    elif reasoning_effort not in (None, new_reasoning_effort):
                        console.print(
                            "[yellow]Reasoning effort changed to "
                            f"'{new_reasoning_effort}' because the new model does "
                            "not support the previous value.[/yellow]"
                        )
                    model = new_model
                    reasoning_effort = getattr(
                        new_agent, "reasoning_effort", new_reasoning_effort
                    )
                    agent = new_agent
                    if workflow == "main_agent":
                        main_configuration = getattr(getattr(agent, "runtime_config", None), "saved", main_configuration)
                    main_session = (
                        create_main_agent_session(
                            agent,
                            checkpoint_db=checkpoint_db or DEFAULT_CHECKPOINT_DB,
                        )
                        if workflow == "main_agent"
                        else None
                    )
                    standalone_thread_id = (
                        _next_thread_id() if workflow == "deep_agent" else None
                    )
                    console.print(f"[green]Model changed to: {model}[/green]")
                continue
            elif command == "workflow":
                if not argument:
                    console.print("[red]Usage: /workflow <type>[/red]")
                    continue
                new_workflow = resolve_workflow(argument)
                migration_message = get_removed_workflow_message(new_workflow)
                if migration_message:
                    console.print(f"[red]{escape(migration_message)}[/red]")
                    continue
                if new_workflow in ALL_WORKFLOW_TYPES:
                    if new_workflow == "main_agent" and checkpoint_runtime is None:
                        candidate_runtime = None
                        try:
                            candidate_runtime = CheckpointRuntime()
                            candidate_saver = candidate_runtime.open_sqlite(
                                checkpoint_db or DEFAULT_CHECKPOINT_DB
                            )
                        except Exception as exc:
                            if candidate_runtime is not None:
                                candidate_runtime.close()
                            checkpoint_runtime = None
                            checkpoint_saver = None
                            console.print(
                                "[red]Could not open checkpoint database: "
                                f"{exc}[/red]"
                            )
                            continue
                        checkpoint_runtime = candidate_runtime
                        checkpoint_saver = candidate_saver
                    new_agent = initialize_selection(model, new_workflow, reasoning_effort)
                    if new_agent:
                        workflow = new_workflow
                        agent = new_agent
                        if workflow == "main_agent":
                            main_configuration = getattr(getattr(agent, "runtime_config", None), "saved", main_configuration)
                            main_options["workspace"] = str(agent.backend.cwd.resolve()) if getattr(agent, "backend", None) is not None else main_options["workspace"]
                            main_options["skill_dirs"] = getattr(agent, "skill_dirs", main_options["skill_dirs"])
                            main_options["user_skills_dir"] = getattr(agent, "user_skills_dir", main_options["user_skills_dir"])
                        if workflow == "deep_agent" or (
                            enable_deepagent and workflow == "main_agent"
                        ):
                            deepagent_skill_dirs = getattr(
                                agent, "deepagent_skill_dirs", deepagent_skill_dirs,
                            )
                        main_session = (
                            create_main_agent_session(
                                agent,
                                checkpoint_db=checkpoint_db or DEFAULT_CHECKPOINT_DB,
                            )
                            if workflow == "main_agent"
                            else None
                        )
                        standalone_thread_id = (
                            _next_thread_id()
                            if workflow == "deep_agent"
                            else None
                        )
                        console.print(
                            f"[green]Workflow changed to: {workflow}[/green]"
                        )
                else:
                    console.print(f"[red]Invalid workflow: {new_workflow}[/red]")
                    console.print(
                        f"[dim]Available: {', '.join(ALL_WORKFLOW_TYPES)}[/dim]"
                    )
                continue

            if main_session is not None:
                if checkpoint_runtime is None:
                    result = run_main_agent_query(
                        main_session,
                        query,
                        verbose=verbose,
                    )
                else:
                    result = run_main_agent_query(
                        main_session,
                        query,
                        verbose=verbose,
                        checkpoint_runtime=checkpoint_runtime,
                    )
            else:
                # Deep Agent keeps process-local context for this REPL; other
                # standalone workflows use a fresh thread for each query.
                run_options = {}
                if standalone_thread_id is not None:
                    run_options["thread_id"] = standalone_thread_id
                result = run_query(
                    agent,
                    query,
                    verbose=verbose,
                    **run_options,
                )
            if result:
                if main_session is not None:
                    format_response(result, verbose=verbose)
                _print_interactive_usage(main_session if main_session is not None else agent)

        except EOFError:
            console.print("\n[yellow]Goodbye![/yellow]")
            if checkpoint_runtime is not None:
                checkpoint_runtime.close()
            break
        except KeyboardInterrupt:
            console.print(
                "\n[yellow]Interrupted. Type '/quit' to exit.[/yellow]"
            )
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
