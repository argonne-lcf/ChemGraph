"""Main chat interface page for ChemGraph."""

import asyncio
import hashlib
import logging
import os
import pprint
import queue
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st
from ase.io import read as ase_read

from chemgraph.agent.interrupts import (
    collect_pending_interrupts,
    interrupt_question,
    is_tool_review,
    normalize_interrupts,
)
from chemgraph.agent.llm_agent import HumanInputRequired
from chemgraph.memory.store import SessionStore
from chemgraph.memory.durable import delete_durable_session
from chemgraph.models.endpoints import ModelRequest
from chemgraph.models.endpoints.registry import select_endpoint
from chemgraph.schemas.ase_input import (
    get_available_calculator_names,
    get_default_calculator_name,
)
from chemgraph.utils.config_utils import (
    get_argo_user_from_nested_config,
    get_base_url_for_model_from_nested_config,
)

from ui import alcf_auth
from ui import artifacts as artifact_utils
from ui import codex_auth
from ui import deepagent_policy
from ui import providers, results
from ui.agent_manager import initialize_agent, transfer_conversation_state
from ui.provider_widgets import apply_api_key, render_alcf_login, render_codex_login
from ui.review_cards import allowed_decisions, render_action_card, review_summary
from ui.branding import LOGO_IMAGES, first_existing_asset
from ui import config as ui_config
from ui.config import load_config, resolve_default_calculator, save_config
from ui.endpoint import check_local_model_endpoint
from ui.file_utils import (
    extract_log_dir_from_messages,
    find_latest_xyz_file_in_dir,
    persist_uploads,
)
from ui.message_utils import (
    extract_messages_from_result,
    extract_molecular_structure,
    extract_xyz_from_report_html,
    find_html_filename,
    find_structure_in_messages,
    has_structure_signal,
    is_infrared_requested,
    normalize_message_content,
    split_markdown_latex_blocks,
)
from ui.session_utils import (
    conversation_entry_to_messages,
    generate_session_id,
    session_to_conversation_history,
)
from ui.state import init_session_state
from ui.visualization import (
    PY3DMOL_AVAILABLE,
    display_molecular_structure,
    render_py3dmol,
    trajectory_to_xyz_frames,
    visualize_trajectory,
)

# Re-use the constants from the configuration page
from ui._pages.configuration import (
    DEEPAGENT_ACK_KEY,
    normalize_workflow_name,
    render_deepagent_acknowledgment,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Thin wrappers around config utilities
# ---------------------------------------------------------------------------


def _get_base_url_for_model(model_name: str, config: Dict[str, Any]) -> Optional[str]:
    """Resolve the configured base URL for a model.

    Parameters
    ----------
    model_name : str
        Selected model identifier.
    config : dict[str, Any]
        Nested UI configuration.

    Returns
    -------
    str or None
        Provider base URL, or ``None`` when not configured.
    """
    return get_base_url_for_model_from_nested_config(model_name, config)


def _initial_ui_log_root() -> str:
    """Return the root directory for per-chat UI artifacts."""
    env_log_dir = os.environ.get("CHEMGRAPH_LOG_DIR")
    if env_log_dir:
        path = Path(env_log_dir).expanduser()
        if path.name.startswith(("session_", "ui_session_")):
            path = path.parent
        return str(path.resolve())
    return str((Path.cwd() / "cg_logs").resolve())


def _ensure_chat_log_dir() -> str:
    """Create and activate a log directory owned by the current chat."""
    if not st.session_state.get("ui_log_root"):
        st.session_state.ui_log_root = _initial_ui_log_root()

    chat_log_dir = st.session_state.get("current_chat_log_dir")
    if not chat_log_dir:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        suffix = str(uuid.uuid4())[:8]
        chat_log_dir = str(
            Path(st.session_state.ui_log_root) / f"ui_session_{timestamp}_{suffix}"
        )
        st.session_state.current_chat_log_dir = chat_log_dir

    os.makedirs(chat_log_dir, exist_ok=True)
    os.environ["CHEMGRAPH_LOG_DIR"] = chat_log_dir
    return chat_log_dir


def _set_agent_log_dir(agent: Any, log_dir: Optional[str]) -> None:
    """Point ``CHEMGRAPH_LOG_DIR`` at *log_dir* for tools and the agent's shell.

    In-process tools read ``os.environ``; a Deep Agent's host shell keeps
    the environment it was built with, so it is updated explicitly.

    Parameters
    ----------
    agent : Any
        Active agent (may be ``None``).
    log_dir : str, optional
        Directory for this run's artifacts.
    """
    if not log_dir:
        return
    os.environ["CHEMGRAPH_LOG_DIR"] = log_dir
    backend = getattr(agent, "deepagent_backend", None)
    if backend is not None:
        from chemgraph.agent.deepagent_backend import update_shell_environment

        update_shell_environment(backend, CHEMGRAPH_LOG_DIR=log_dir)


def _append_attachment_note(resume_value: Any, note: str) -> Any:
    """Add the attachment note to every text the agent will read on resume.

    Plain answers get the note appended; Deep Agent review answers carry it
    in each rejection ``message`` (the revision instructions); several
    pending interrupts (a dict keyed by interrupt id) are handled per value.

    Parameters
    ----------
    resume_value : Any
        Value passed to ``Command(resume=...)``.
    note : str
        Text from :func:`_attachment_note`.

    Returns
    -------
    Any
        Resume value with the note attached where a message exists.
    """
    if not note:
        return resume_value
    if isinstance(resume_value, str):
        return resume_value + note
    if isinstance(resume_value, dict) and isinstance(resume_value.get("decisions"), list):
        decisions = []
        for decision in resume_value["decisions"]:
            if isinstance(decision, dict) and decision.get("type") == "reject":
                decision = {**decision, "message": str(decision.get("message") or "") + note}
            decisions.append(decision)
        return {**resume_value, "decisions": decisions}
    if isinstance(resume_value, dict):
        return {key: _append_attachment_note(value, note) for key, value in resume_value.items()}
    return resume_value


def _activate_turn_dir(chat_log_dir: Optional[str], turn_index: int) -> Optional[str]:
    """Create and activate a per-query subdirectory for run artifacts.

    Tool artifact names are deterministic per molecule
    (``water_opt.traj``, ``frequencies_water.csv``, ...), so a later query
    on the same molecule would overwrite an earlier query's files in a
    shared directory and retroactively change what that exchange
    displays. Giving every query its own subdirectory makes the recorded
    per-exchange artifact lists permanent.

    Parameters
    ----------
    chat_log_dir : str, optional
        The chat's log directory.
    turn_index : int
        One-based index of the query within the chat.

    Returns
    -------
    str or None
        The activated turn directory (also set as ``CHEMGRAPH_LOG_DIR``).
    """
    if not chat_log_dir:
        return None
    suffix = str(uuid.uuid4())[:4]
    turn_dir = str(Path(chat_log_dir) / f"turn_{turn_index:03d}_{suffix}")
    os.makedirs(turn_dir, exist_ok=True)
    os.environ["CHEMGRAPH_LOG_DIR"] = turn_dir
    return turn_dir


def _resolve_structured_output_for_model(
    model_name: str,
    structured_output: bool,
    base_url: Optional[str] = None,
) -> tuple[bool, Optional[str]]:
    """Apply the selected endpoint's structured-output capability.

    Parameters
    ----------
    model_name : str
        Selected model identifier.
    structured_output : bool
        Requested structured-output setting.

    Returns
    -------
    tuple[bool, str | None]
        Effective structured-output setting and optional warning message.
    """
    try:
        spec = select_endpoint(ModelRequest(model=model_name, base_url=base_url))
    except ValueError:
        return structured_output, None

    if not spec.supports_structured_output and structured_output:
        return (
            False,
            "Structured output is disabled for this model endpoint to avoid "
            "JSON parsing errors.",
        )
    return structured_output, None


# ---------------------------------------------------------------------------
# Page entry point
# ---------------------------------------------------------------------------


def _return_to_chat():
    """Show the next exchange even when a follow-up came from Results."""
    st.session_state.workspace_view = "Chat"


def render() -> None:
    """Render the Main Interface page."""
    init_session_state()

    config = st.session_state.config
    selected_model = config["general"]["model"]
    selected_workflow = normalize_workflow_name(config["general"]["workflow"])
    selected_output = config["general"]["output"]
    structured_output = config["general"]["structured"]
    generate_report = config["general"]["report"]
    human_supervised = config["general"].get("human_supervised", False)
    thread_id = config["general"]["thread"]

    # ----- Header -----
    if not st.session_state.conversation_history:
        logo_image = first_existing_asset(LOGO_IMAGES)
        if logo_image:
            st.image(logo_image, width=320)
        else:
            st.title("ChemGraph")

    # ----- First-run setup -----
    if _render_first_run_setup(config):
        return

    # ----- Calculator availability sidebar -----
    _render_available_calculators_sidebar()
    _render_chat_controls()

    selected_base_url = _get_base_url_for_model(selected_model, config)
    structured_output, ui_notice = _resolve_structured_output_for_model(
        selected_model,
        structured_output,
        selected_base_url,
    )
    st.session_state.ui_notice = ui_notice
    st.session_state.active_model = selected_model
    st.session_state.active_workflow = selected_workflow
    if ui_notice:
        st.info(ui_notice)

    endpoint_status = check_local_model_endpoint(selected_base_url)

    if codex_auth.is_codex_model(selected_model) and selected_workflow not in (
        "single_agent",
        "main_agent",
        "deep_agent",
    ):
        st.warning(
            f"Codex models support only the single_agent, main_agent and "
            f"deep_agent workflows; **{selected_workflow}** will fail to "
            "initialize. Change the workflow on the ⚙️ Configuration page."
        )

    # Warn when the selected model's provider is not usable yet.
    provider_info = providers.provider_for_model(selected_model)
    if provider_info is not None:
        provider_state = providers.provider_status(provider_info, config)
        if not provider_state.ready:
            st.warning(
                f"Model **{selected_model}** needs **{provider_state.info.label}**: "
                f"{provider_state.detail} Set it up on the ⚙️ Configuration page."
            )

    # ----- Session management sidebar -----
    _render_session_sidebar()

    # Reload config button
    if st.sidebar.button("\U0001f504 Reload Config"):
        st.session_state.config = load_config()
        st.success("\u2705 Configuration reloaded!")
        st.rerun()

    # ----- Agent status sidebar -----
    _render_agent_status(selected_model, selected_workflow, thread_id, endpoint_status)

    setup_save_error = st.session_state.pop("setup_save_error", None)
    if setup_save_error:
        st.error(setup_save_error)

    # ----- Auto-initialize agent -----
    _auto_initialize_agent(
        config,
        selected_model,
        selected_workflow,
        structured_output,
        selected_output,
        generate_report,
        human_supervised,
        selected_base_url,
    )

    history = st.session_state.conversation_history
    items = results.collect_results(
        history, lambda entry: _extract_final_answer(extract_messages_from_result(entry["result"]))
    )
    show_results = False
    if items and st.session_state.pending_human_question is None:
        view = st.segmented_control(
            "Workspace", ["Chat", "Results"], default="Chat", label_visibility="collapsed",
            format_func=lambda v: f"Results ({len(items)})" if v == "Results" else v,
            key="workspace_view",
        )
        show_results = view == "Results"
    if show_results:
        results.render_results(items)
    else:
        _render_conversation_history(thread_id)
        _render_pending_interrupt()
        _render_example_queries(config, selected_model)

    # ----- Chat input (handles both normal queries and interrupt responses) -----
    is_interrupt = st.session_state.pending_human_question is not None
    prompt = st.chat_input(
        (
            "Type your response..."
            if is_interrupt
            else "Ask a computational chemistry question (attach structure "
            "or data files with the paperclip)..."
        ),
        accept_file="multiple",
        on_submit=_return_to_chat,
    )

    # Check for example query submitted via button click
    example_query = st.session_state.pop("_pending_example_query", None)
    if example_query:
        prompt = example_query

    if prompt:
        # With accept_file, chat_input returns an object with .text/.files;
        # example-query buttons still submit a plain string.
        if isinstance(prompt, str):
            prompt_text, prompt_files = prompt, []
        else:
            prompt_text = prompt.text or ""
            prompt_files = list(prompt.files or [])

        if prompt_files and not prompt_text.strip():
            st.warning(
                "Please include a message describing what to do with the "
                "attached file(s), then send again."
            )
        elif is_interrupt:
            _handle_human_response(prompt_text, thread_id, prompt_files)
        else:
            _handle_query_submission(
                prompt_text,
                thread_id,
                endpoint_status,
                selected_base_url,
                prompt_files,
            )


# ---------------------------------------------------------------------------
# First-run setup
# ---------------------------------------------------------------------------


def _render_first_run_setup(config: dict) -> bool:
    """Guide new users to a working provider before showing the chat.

    Rendered only while no credentialed provider is usable and the chat
    is empty.  Returns ``True`` when the setup screen was shown (the
    caller should stop rendering the rest of the page).

    Parameters
    ----------
    config : dict
        Live nested UI configuration (mutated and saved on completion).

    Returns
    -------
    bool
        Whether the setup screen was rendered.
    """
    if st.session_state.conversation_history:
        return False
    if st.session_state.get("_setup_skipped"):
        return False
    # Skip setup only when the *selected* model's provider is usable. A
    # credential for a different provider does not make the chosen model
    # work, so gating on "any provider ready" would bypass setup and then
    # initialize an unusable model. A saved local-server choice reports
    # ready (auth_kind "none") and likewise skips setup.
    if providers.selected_provider_ready(config):
        return False

    st.info(
        "**Welcome!** Connect ChemGraph to an LLM to get started — "
        "pick one of the options below.",
        icon="\U0001f44b",
    )

    tab_argo, tab_key, tab_alcf, tab_codex, tab_local = st.tabs(
        [
            "\U0001f3db Argo (Argonne)",
            "\U0001f511 Your own API key",
            "\U0001f310 ALCF (Globus)",
            "\U0001f4ac Codex (ChatGPT)",
            "\U0001f4bb Local (Ollama)",
        ]
    )

    with tab_argo:
        info = providers.get_provider(providers.ARGO)
        st.caption(info.help_text)
        user = st.text_input("ANL username", key="setup_argo_user")
        if st.button(
            "Use Argo",
            key="setup_argo_go",
            type="primary",
            disabled=not user.strip(),
        ):
            config["api"].setdefault("argo", {})["argo_user"] = user.strip()
            _finish_first_run_setup(config, info)

    with tab_key:
        key_providers = [
            p for p in providers.PROVIDERS if p.auth_kind == "api_key"
        ]
        chosen_label = st.selectbox(
            "Provider",
            [p.label for p in key_providers],
            key="setup_key_provider",
        )
        chosen = next(p for p in key_providers if p.label == chosen_label)
        st.caption(chosen.help_text)
        key_value = st.text_input(
            f"{chosen.label} API key",
            type="password",
            key="setup_api_key",
            help=(
                f"Applied to this session as ${chosen.env_var}; "
                "not written to config.toml."
            ),
        )
        if st.button(
            "Apply key and start",
            key="setup_key_go",
            type="primary",
            disabled=not key_value.strip(),
        ):
            apply_api_key(chosen.env_var, key_value)
            _finish_first_run_setup(config, chosen)

    with tab_alcf:
        info = providers.get_provider(providers.ALCF)
        st.caption(info.help_text)
        if render_alcf_login(key_prefix="setup"):
            _finish_first_run_setup(config, info)

    with tab_codex:
        info = providers.get_provider(providers.CODEX)
        st.caption(info.help_text)
        codex_ready = providers.provider_status(info, config).ready
        if render_codex_login(key_prefix="setup"):
            _finish_first_run_setup(config, info)
        elif codex_ready:
            catalog = codex_auth.available_models()
            if catalog:
                names = [item["name"] for item in catalog]
                default_name = codex_auth.default_model_name(catalog)
                chosen = st.selectbox(
                    "Model",
                    names,
                    index=names.index(default_name) if default_name in names else 0,
                    format_func=lambda name: next(
                        (
                            item["display_name"] + (" — default" if item["is_default"] else "")
                            for item in catalog
                            if item["name"] == name
                        ),
                        name,
                    ),
                    key="setup_codex_model",
                )
            else:
                chosen = st.text_input(
                    "Model id", value=info.default_model, key="setup_codex_model",
                    help="Codex returned no catalog; enter codex:<model-id>.",
                ).strip()
            if st.button(
                "Use Codex", key="setup_codex_go", type="primary", disabled=not chosen
            ):
                _finish_first_run_setup(config, info, chosen)

    with tab_local:
        info = providers.get_provider(providers.OLLAMA)
        st.caption(info.help_text)
        base_url = st.text_input(
            "Server URL",
            value=config["api"]["local"]["base_url"],
            key="setup_local_url",
        )
        probe = check_local_model_endpoint(base_url)
        if probe["ok"]:
            st.success(probe["message"])
        else:
            st.error(probe["message"])
        if st.button("Use local server", key="setup_local_go", type="primary"):
            config["api"]["local"]["base_url"] = base_url.strip()
            _finish_first_run_setup(config, info)

    st.caption(
        "You can change providers anytime on the ⚙️ Configuration page."
    )
    if st.button("Skip setup for now", key="setup_skip"):
        st.session_state._setup_skipped = True
        st.rerun()
    return True


def _finish_first_run_setup(config: dict, info, model_name: Optional[str] = None) -> None:
    """Persist the chosen provider/model and enter the chat.

    Parameters
    ----------
    config : dict
        Live nested UI configuration.
    info : providers.ProviderInfo
        The chosen provider.
    model_name : str, optional
        Explicit model choice; defaults to the provider's default model
        (for Codex, the signed-in account's default).
    """
    model_name = model_name or providers.default_model_for(info)
    config["general"]["model"] = model_name
    providers.align_base_url_for_provider(config, info.id)
    st.session_state.config = config
    saved = save_config(config)
    # Local servers are never "proven" ready, so remember
    # that setup finished to avoid re-gating the chat.
    st.session_state._setup_skipped = True
    if saved:
        st.toast(f"Ready — using {model_name}", icon="\U0001f680")
    else:
        # The session keeps the choice, but it will not survive a restart.
        st.session_state.setup_save_error = (
            f"Using {model_name} for this session, but the configuration "
            f"could not be saved ({ui_config.last_save_error}). Set "
            f"${ui_config.CONFIG_PATH_ENV} to a writable file to persist settings."
        )
    st.rerun()


# ---------------------------------------------------------------------------
# Internal renderers
# ---------------------------------------------------------------------------


def _attachment_note(paths: list[str]) -> str:
    """Return the prompt suffix telling the agent where attachments live.

    Parameters
    ----------
    paths : list[str]
        Absolute paths of the saved attachments.

    Returns
    -------
    str
        Note to append to the agent query (empty when no attachments).
    """
    if not paths:
        return ""
    lines = "\n".join(f"- {path}" for path in paths)
    return (
        "\n\n[The user attached the following file(s). "
        "Read them from these exact paths:\n" + lines + "\n]"
    )


def _render_attachment_chips(names) -> None:
    """Show compact attachment indicators under a user message.

    Parameters
    ----------
    names : list[str] or None
        Display names of the attached files.
    """
    if names:
        st.caption("\U0001f4ce " + " · ".join(names))


def _render_markdown_with_math(text: str) -> None:
    """Render Markdown text, sending display math blocks through ``st.latex``.

    Parameters
    ----------
    text : str
        Markdown text that may contain display math blocks.
    """
    for block_type, content in split_markdown_latex_blocks(text):
        if block_type == "latex":
            st.latex(_prepare_latex_block(content))
        else:
            st.markdown(content)


def _prepare_latex_block(content: str) -> str:
    """Clean display math for Streamlit's KaTeX renderer.

    Parameters
    ----------
    content : str
        Raw LaTeX block content.

    Returns
    -------
    str
        KaTeX-compatible display math.
    """
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if not lines:
        return ""
    if len(lines) == 1 or r"\begin{" in content:
        return " ".join(lines)
    return "\\begin{aligned}\n" + (r" \\" + "\n").join(lines) + "\n\\end{aligned}"


def _format_calculator_label(calculator_name: str) -> str:
    """Format calculator class names for display.

    Parameters
    ----------
    calculator_name : str
        Calculator class name or label.

    Returns
    -------
    str
        Human-readable calculator label.
    """
    label = calculator_name.removesuffix("Calc")
    if label == "TBLite":
        return "TBLite (xTB, GFN1-xTB, GFN2-xTB)"
    return label


def _render_available_calculators_sidebar() -> None:
    """Render the calculators detected during ChemGraph initialization."""
    available = get_available_calculator_names()
    default = get_default_calculator_name()

    with st.sidebar.expander("\U0001f9ee Available Calculators", expanded=True):
        st.caption("Detected during ChemGraph initialization.")

        for calculator_name in available:
            label = _format_calculator_label(calculator_name)
            if calculator_name == default:
                st.success(f"{label} (default)")
            else:
                st.markdown(f"- {label}")

        st.caption(
            "The agent uses this list when choosing calculators for ASE simulations."
        )


def _start_new_chat() -> None:
    """Reset conversation state for a fresh chat session."""
    st.session_state.conversation_history.clear()
    st.session_state.current_session_id = None
    st.session_state.session_created = False
    st.session_state.query_input = ""
    st.session_state.last_run_error = None
    st.session_state.last_run_result = None
    st.session_state.last_run_query = None
    st.session_state.pop("_pending_example_query", None)
    st.session_state.agent = None
    st.session_state.last_config = None
    st.session_state.current_chat_log_dir = None
    os.environ.pop("CHEMGRAPH_LOG_DIR", None)
    _clear_interrupt_state()


def _render_chat_controls() -> None:
    """Render chat-level actions that must be available even without memory."""
    if st.sidebar.button("New Chat", key="new_chat_btn", use_container_width=True):
        _start_new_chat()
        st.rerun()


def _render_session_sidebar() -> None:
    """Render the session management panel in the sidebar."""
    store: Optional[SessionStore] = st.session_state.get("session_store")
    if store is None:
        return

    with st.sidebar.expander("\U0001f4c2 Sessions", expanded=False):
        # Show current session info
        current_sid = st.session_state.get("current_session_id")
        if current_sid:
            st.caption(f"Active session: `{current_sid}`")

        # List recent sessions
        try:
            sessions = store.list_sessions(limit=10)
        except Exception:
            sessions = []

        if not sessions:
            st.caption("No saved sessions yet.")
            return

        st.markdown("**Recent sessions:**")
        for s in sessions:
            # Highlight the active session
            is_active = current_sid and s.session_id == current_sid
            prefix = "\u25b6 " if is_active else ""
            label = s.title or "Untitled"
            if len(label) > 35:
                label = label[:32] + "..."

            col_load, col_del = st.columns([4, 1])
            with col_load:
                if st.button(
                    f"{prefix}{label}",
                    key=f"load_session_{s.session_id}",
                    use_container_width=True,
                    help=(
                        f"Model: {s.model_name} | "
                        f"Queries: {s.query_count} | "
                        f"{s.updated_at.strftime('%Y-%m-%d %H:%M')}"
                    ),
                ):
                    _load_session(s.session_id)
                    st.rerun()
            with col_del:
                if st.button(
                    "\U0001f5d1",
                    key=f"del_session_{s.session_id}",
                    help="Delete this session",
                ):
                    try:
                        delete_durable_session(store, s.session_id)
                        # If we just deleted the active session, reset
                        if current_sid == s.session_id:
                            _start_new_chat()
                    except Exception as exc:
                        logger.warning(
                            "Failed to delete session %s: %s", s.session_id, exc
                        )
                    st.rerun()


def _load_session(session_id: str) -> None:
    """Load a stored session into the active conversation.

    Parameters
    ----------
    session_id : str
        Session ID or prefix selected in the sidebar.
    """
    store: Optional[SessionStore] = st.session_state.get("session_store")
    if store is None:
        return

    session = store.get_session(session_id)
    if session is None:
        st.sidebar.error(f"Session '{session_id}' not found.")
        return

    # Rebuild conversation_history from stored messages, then re-attach the
    # per-exchange artifact lists recorded in the log-dir manifest.
    history = session_to_conversation_history(session)
    artifact_utils.attach_artifacts_to_history(history, session.log_dir)
    st.session_state.conversation_history = history
    st.session_state.current_session_id = session.session_id
    st.session_state.session_created = True
    st.session_state.query_input = ""
    st.session_state.last_run_error = None
    st.session_state.last_run_result = None
    st.session_state.last_run_query = None
    st.session_state.current_chat_log_dir = session.log_dir
    if session.log_dir:
        os.environ["CHEMGRAPH_LOG_DIR"] = session.log_dir
    # A pending question belongs to the abandoned chat, not this one.
    _clear_interrupt_state()


def _active_session_metadata() -> tuple[str, str]:
    """Return model/workflow metadata matching the active UI run."""
    config = st.session_state.config
    model = (
        st.session_state.get("pending_interrupt_model")
        or st.session_state.get("active_model")
        or config["general"]["model"]
    )
    workflow = (
        st.session_state.get("pending_interrupt_workflow")
        or st.session_state.get("active_workflow")
        or config["general"]["workflow"]
    )
    return model, normalize_workflow_name(workflow)


def _save_exchange_to_store(query: str, result: Any) -> None:
    """Persist a single query/result exchange to the SessionStore.

    Creates the session DB row on the first call, then appends messages.

    Parameters
    ----------
    query : str
        User query text.
    result : Any
        Agent result to persist as session messages.
    """
    store: Optional[SessionStore] = st.session_state.get("session_store")
    if store is None:
        return

    model, workflow = _active_session_metadata()

    try:
        # Create the session row on the first exchange
        if not st.session_state.session_created:
            sid = generate_session_id()
            st.session_state.current_session_id = sid
            title = SessionStore.generate_title(query)
            store.create_session(
                session_id=sid,
                model_name=model,
                workflow_type=workflow,
                title=title,
                log_dir=st.session_state.get("current_chat_log_dir"),
            )
            st.session_state.session_created = True

        # Build SessionMessage objects for this exchange
        entry = {"query": query, "result": result}
        messages = conversation_entry_to_messages(entry)
        if messages:
            store.save_messages(st.session_state.current_session_id, messages)
    except Exception as exc:
        # Best-effort persistence -- don't break the UI.
        logger.warning("Failed to save exchange to session store: %s", exc)


def _render_agent_status(
    selected_model: str,
    selected_workflow: str,
    thread_id: int,
    endpoint_status: dict,
) -> None:
    """Render sidebar status for the active agent.

    Parameters
    ----------
    selected_model : str
        Selected model name.
    selected_workflow : str
        Selected workflow name.
    thread_id : int
        Current LangGraph thread ID.
    endpoint_status : dict
        Local endpoint status dictionary.
    """
    st.sidebar.header("Agent Status")

    if st.session_state.agent:
        st.sidebar.success("\u2705 Agents Ready")
        st.sidebar.info(f"\U0001f9e0 Model: {selected_model}")
        st.sidebar.info(f"\u2699\ufe0f Workflow: {selected_workflow}")
        workspace = getattr(
            getattr(st.session_state.agent, "deepagent_backend", None), "cwd", None
        )
        if selected_workflow == "deep_agent" and workspace:
            st.sidebar.caption(f"Deep Agent workspace: `{workspace}`")
        st.sidebar.info(f"\U0001f517 Thread ID: {thread_id}")
        st.sidebar.info(
            f"\U0001f4ac Messages: {len(st.session_state.conversation_history)}"
        )
        if endpoint_status["ok"]:
            st.sidebar.caption(f"LLM endpoint: {endpoint_status['message']}")
        else:
            st.sidebar.error(f"LLM endpoint issue: {endpoint_status['message']}")
        if st.session_state.pending_human_question is not None:
            st.sidebar.warning("Waiting for your input...")
        if st.session_state.last_run_error:
            st.sidebar.error("Last run error (see verbose info).")

        if st.sidebar.button("\U0001f504 Refresh Agents"):
            st.session_state.agent = None
            # Checkpoint is lost on re-init, so clear interrupt state
            _clear_interrupt_state()
            st.rerun()
    else:
        st.sidebar.error("\u274c Agents Not Ready")
        st.sidebar.info("Agents will initialize automatically...")
        if not endpoint_status["ok"]:
            st.sidebar.error(f"LLM endpoint issue: {endpoint_status['message']}")

    st.sidebar.markdown("---")
    st.sidebar.markdown("**\u2699\ufe0f Configuration**")
    st.sidebar.markdown(
        "Use the Configuration page to modify settings, API endpoints, and chemistry parameters."
    )
    st.sidebar.markdown(f"Current config loaded from: `{ui_config.config_path()}`")


def _provider_credential_fingerprint(provider_info, alcf_token: Optional[str]) -> Optional[str]:
    """Return a non-reversible fingerprint of the credential the agent will use.

    Model clients read their API key once, when the agent is built, so a key
    applied or cleared afterwards must invalidate the cached agent. The
    fingerprint enters the configuration tuple compared on every rerun
    without keeping the secret itself in session state.

    Parameters
    ----------
    provider_info : providers.ProviderInfo or None
        Provider serving the selected model.
    alcf_token : str, optional
        Globus access token for ALCF endpoints, when applicable.

    Returns
    -------
    str or None
        SHA-256 hex digest of the active credential, or ``None`` when the
        provider needs none or none is set.
    """
    if provider_info is None:
        return None
    if provider_info.auth_kind == "globus":
        credential = alcf_token
    elif provider_info.auth_kind == "codex":
        # No secret is readable: Codex stores the login.  Key the
        # agent on the login state/identity so a sign-in or sign-out
        # rebuilds the model client instead of reusing a stale one.
        status = codex_auth.account_status()
        credential = f"{status.state}:{status.identity or ''}" if status.ready else None
    elif provider_info.env_var:
        credential = os.environ.get(provider_info.env_var)
    else:
        credential = None
    if not credential:
        return None
    return hashlib.sha256(credential.encode("utf-8")).hexdigest()


def _deepagent_settings(config: dict, selected_workflow: str) -> Optional[tuple]:
    """Return the hashable Deep Agent settings for the agent cache key.

    Parameters
    ----------
    config : dict
        Nested UI configuration.
    selected_workflow : str
        Selected workflow name.

    Returns
    -------
    tuple or None
        ``(workspace, skill_dirs, discover_skills, tool_names)`` for the
        ``deep_agent`` workflow, ``None`` otherwise.
    """
    if selected_workflow != "deep_agent":
        return None
    general = config.get("general", {})
    skills = general.get("deepagent_skills") or []
    if isinstance(skills, str):
        skills = [skills]
    tools = general.get("tools")
    return (
        str(general.get("deepagent_workspace") or ""),
        tuple(str(item) for item in skills),
        bool(general.get("deepagent_discover_skills", True)),
        tuple(str(item) for item in tools) if isinstance(tools, list) else None,
    )


def _deepagent_init_kwargs(settings: Optional[tuple]) -> dict:
    """Expand :func:`_deepagent_settings` into ``initialize_agent`` kwargs."""
    if settings is None:
        return {}
    workspace, skill_dirs, discover, tools = settings
    return {
        "deepagent_workspace": workspace or None,
        "deepagent_skill_dirs": list(skill_dirs) or None,
        "deepagent_discover_skills": discover,
        "deepagent_tool_names": list(tools) if tools is not None else None,
    }


def _deepagent_access_acknowledged() -> bool:
    """Gate Deep Agent initialization on the host-shell acknowledgment.

    Renders the acknowledgment checkbox in the chat when it is missing and
    reruns once it is ticked.

    Returns
    -------
    bool
        Whether the Deep Agent may be initialized in this session.
    """
    if st.session_state.get(DEEPAGENT_ACK_KEY):
        return True
    st.warning(
        "The **deep_agent** workflow can run shell commands on this host and "
        "modify files under its workspace. Every command and file change will "
        "pause for your approval in this chat.",
        icon="\u26a0\ufe0f",
    )
    if render_deepagent_acknowledgment(key="chat_deepagent_ack"):
        st.rerun()
    return False


def _auto_initialize_agent(
    config: dict,
    selected_model: str,
    selected_workflow: str,
    structured_output: bool,
    selected_output: str,
    generate_report: bool,
    human_supervised: bool,
    selected_base_url: Optional[str],
) -> None:
    """Initialize or refresh the cached Streamlit agent when config changes.

    Parameters
    ----------
    config : dict
        Nested UI configuration.
    selected_model : str
        Selected model name.
    selected_workflow : str
        Selected workflow name.
    structured_output : bool
        Effective structured-output setting.
    selected_output : str
        Agent return mode.
    generate_report : bool
        Whether report generation is enabled.
    human_supervised : bool
        Whether human-supervision tools are enabled.
    selected_base_url : str, optional
        Model endpoint URL.
    """
    # ALCF models authenticate via the exported Globus token; refresh it
    # before the loader reads it, and re-initialize when it changes.
    alcf_token = None
    provider_info = providers.provider_for_model(selected_model)
    if provider_info is not None and provider_info.auth_kind == "globus":
        alcf_token = alcf_auth.ensure_access_token()
    # API keys are read when the model client is built; include them so an
    # applied or cleared key rebuilds the agent instead of reusing the old one.
    credential_fingerprint = _provider_credential_fingerprint(provider_info, alcf_token)

    deepagent_settings = _deepagent_settings(config, selected_workflow)
    if selected_workflow == "deep_agent" and not deepagent_policy.deep_agent_enabled():
        # Server-side opt-in: a browser user cannot enable a host shell.
        st.error(deepagent_policy.DISABLED_MESSAGE)
        st.session_state.agent = None
        st.session_state.last_config = None
        return
    if selected_workflow == "deep_agent" and not _deepagent_access_acknowledged():
        # Same gate as the CLI's confirmation prompt: no host-shell backend
        # is built until the user acknowledges what the Deep Agent can do.
        # Drop any cached agent as well, so queries are neither sent to the
        # previously selected workflow nor to a Deep Agent whose
        # acknowledgment was withdrawn.
        st.session_state.agent = None
        st.session_state.last_config = None
        return

    current_config = (
        selected_model,
        selected_workflow,
        structured_output,
        selected_output,
        generate_report,
        human_supervised,
        config["general"]["recursion_limit"],
        selected_base_url,
        get_argo_user_from_nested_config(config),
        st.session_state.get("current_chat_log_dir"),
        deepagent_settings,
        credential_fingerprint,
    )

    previous_agent = st.session_state.agent
    last_config = st.session_state.last_config
    if previous_agent is None or last_config != current_config:
        # Only the credential changed: the graph topology, thread ids and
        # log directory are identical, so the conversation can move to the
        # rebuilt agent instead of restarting from an empty checkpointer.
        credential_only_change = (
            previous_agent is not None
            and last_config is not None
            and last_config[:-1] == current_config[:-1]
            and last_config[-1] != credential_fingerprint
        )
        with st.spinner("\U0001f680 Initializing ChemGraph agents..."):
            chat_log_dir = _ensure_chat_log_dir()
            agent = initialize_agent(
                selected_model,
                selected_workflow,
                structured_output,
                selected_output,
                generate_report,
                human_supervised,
                config["general"]["recursion_limit"],
                selected_base_url,
                get_argo_user_from_nested_config(config),
                log_dir=chat_log_dir,
                **_deepagent_init_kwargs(deepagent_settings),
            )
            if agent is not None:
                if credential_only_change:
                    transfer_conversation_state(previous_agent, agent)
                st.session_state.agent = agent
                st.session_state.last_config = (
                    selected_model,
                    selected_workflow,
                    structured_output,
                    selected_output,
                    generate_report,
                    human_supervised,
                    config["general"]["recursion_limit"],
                    selected_base_url,
                    get_argo_user_from_nested_config(config),
                    chat_log_dir,
                    deepagent_settings,
                    credential_fingerprint,
                )
            elif credential_only_change:
                # The new credential failed to build a client. Keep the
                # conversation on the previous agent so nothing is lost; its
                # cache key still differs from the current credential, so the
                # next rerun retries and can transfer the state on success.
                pass
            else:
                st.session_state.agent = None
                st.session_state.last_config = None


def _render_conversation_history(thread_id: int) -> None:
    """Render all saved conversation exchanges.

    Parameters
    ----------
    thread_id : int
        Current LangGraph thread ID.
    """
    if not st.session_state.conversation_history:
        return

    for idx, entry in enumerate(st.session_state.conversation_history, 1):
        _render_single_exchange(idx, entry, thread_id)


@st.fragment
def _render_single_exchange(idx: int, entry: dict, thread_id: int) -> None:
    """Render one user-query / agent-response exchange.

    Runs as a fragment so widget interactions inside an exchange (viewer
    style, vibrational-mode selection) rerun only that exchange instead
    of the whole app -- with long chats this is the difference between
    an instant update and re-rendering every viewer on the page.

    Parameters
    ----------
    idx : int
        One-based exchange index.
    entry : dict
        Conversation-history entry.
    thread_id : int
        Current LangGraph thread ID.
    """
    # User message
    with st.chat_message("user"):
        st.markdown(entry["query"])
        _render_attachment_chips(entry.get("attachments"))

    # Interrupt exchanges (if any occurred during this query)
    for exch in entry.get("interrupt_exchanges", []):
        with st.chat_message("assistant"):
            _render_markdown_with_math(exch["question"])
        with st.chat_message("user"):
            st.markdown(exch["answer"])

    messages = extract_messages_from_result(entry["result"])

    # Find final AI response
    final_answer = _extract_final_answer(messages)

    # Artifact kinds recorded for this exchange (None = legacy entry)
    artifact_kinds = _entry_artifact_kinds(entry)

    # Display the AI response with visualizations
    with st.chat_message("assistant"):
        if final_answer:
            _render_markdown_with_math(final_answer)

        # Structure visualisation
        if artifact_kinds is not None:
            reports = artifact_kinds.get(artifact_utils.REPORTS, [])
            html_filename = reports[-1] if reports else None
            if html_filename is None:
                # A legacy absolute reference must still pass the session path check.
                candidate = find_html_filename(messages)
                if (
                    candidate
                    and os.path.isabs(candidate)
                    and os.path.exists(candidate)
                ):
                    html_filename = candidate
        else:
            html_filename = find_html_filename(messages)
        _render_structure_section(idx, messages, final_answer, entry, html_filename)

        # HTML report
        if html_filename:
            _render_html_report(idx, html_filename, messages, entry)

        # Optimization convergence (needs the recorded trajectory artifact)
        if artifact_kinds is not None and artifact_kinds.get(
            artifact_utils.TRAJECTORIES
        ):
            _render_optimization_section(idx, entry, artifact_kinds)

        # IR spectrum: prefer the exchange's recorded artifacts; fall back to
        # keyword sniffing only for legacy entries without a manifest.
        if artifact_kinds is not None:
            if artifact_kinds.get(artifact_utils.IR_PLOTS) or artifact_kinds.get(
                artifact_utils.FREQUENCY_TABLES
            ):
                _render_ir_spectrum(idx, messages, entry)
        elif is_infrared_requested(messages):
            _render_ir_spectrum(idx, messages, entry)

        # Debug expander
        _render_verbose_info(idx, messages, entry)


def _entry_artifact_kinds(entry: dict) -> Optional[dict[str, list[str]]]:
    """Return classified artifacts for an exchange, or ``None`` for legacy entries.

    Parameters
    ----------
    entry : dict
        Conversation-history entry.

    Returns
    -------
    dict[str, list[str]] or None
        Artifact buckets from the run manifest, or ``None`` when the entry
        predates per-exchange artifact tracking.
    """
    files = entry.get("artifacts")
    if files is None:
        return None
    return artifact_utils.classify_artifacts(files)


def _extract_final_answer(messages: list) -> str:
    """Walk messages in reverse to find the last non-JSON AI message.

    Parameters
    ----------
    messages : list
        Message-like objects or dictionaries.

    Returns
    -------
    str
        Final displayable answer text, or an empty string.
    """
    final_answer = ""
    for message in reversed(messages):
        if hasattr(message, "content") and hasattr(message, "type"):
            content = normalize_message_content(message.content).strip()
            if message.type == "ai" and content:
                if not (
                    content.startswith("{")
                    and content.endswith("}")
                    and "numbers" in content
                ):
                    final_answer = content
                    break
        elif isinstance(message, dict):
            content = normalize_message_content(message.get("content", "")).strip()
            if message.get("type") == "ai" and content:
                if not (
                    content.startswith("{")
                    and content.endswith("}")
                    and "numbers" in content
                ):
                    final_answer = content
                    break
        elif hasattr(message, "content"):
            content = normalize_message_content(getattr(message, "content", "")).strip()
            if content and not (
                content.startswith("{")
                and content.endswith("}")
                and "numbers" in content
            ):
                final_answer = content
                break
    return final_answer


def _render_structure_section(
    idx: int,
    messages: list,
    final_answer: str,
    entry: dict,
    html_filename: Optional[str],
) -> None:
    """Render molecular structure artifacts for an exchange.

    Parameters
    ----------
    idx : int
        One-based exchange index.
    messages : list
        Message-like objects from the exchange.
    final_answer : str
        Final assistant answer text.
    entry : dict
        Conversation-history entry.
    html_filename : str, optional
        HTML report path/filename, if detected.
    """
    structure = find_structure_in_messages(messages)
    if structure:
        display_molecular_structure(
            structure["atomic_numbers"],
            structure["positions"],
            title=f"Molecular Structure (Query {idx})",
        )
        return

    structure_from_text = extract_molecular_structure(final_answer)
    if structure_from_text:
        display_molecular_structure(
            structure_from_text["atomic_numbers"],
            structure_from_text["positions"],
            title=f"Structure from Response {idx}",
        )
        return
    if html_filename:
        return

    xyz_path = _exchange_structure_path(messages, entry, final_answer)
    if xyz_path:
        try:
            atoms = ase_read(xyz_path)
            # Include the exchange index: viewer widget keys derive from
            # the title, and two exchanges can share a file basename.
            display_molecular_structure(
                atoms.get_atomic_numbers().tolist(),
                atoms.get_positions().tolist(),
                title=f"Structure from {Path(xyz_path).name} (Query {idx})",
            )
        except Exception as exc:
            st.warning(f"Failed to load XYZ structure: {exc}")


def _exchange_structure_path(
    messages: list, entry: dict, final_answer: str
) -> Optional[str]:
    """Return the XYZ file to show for an exchange, or ``None``.

    Entries with a recorded artifact list only ever show their own
    structures.  Legacy entries fall back to the newest XYZ in the entry's
    log directory, gated on the old keyword heuristic.

    Parameters
    ----------
    messages : list
        Message-like objects from the exchange.
    entry : dict
        Conversation-history entry.
    final_answer : str
        Final assistant answer text.

    Returns
    -------
    str or None
        Path to the structure file for this exchange.
    """
    artifact_kinds = _entry_artifact_kinds(entry)
    if artifact_kinds is not None:
        structures = artifact_kinds.get(artifact_utils.STRUCTURES, [])
        if not structures:
            return None
        path = _resolve_artifact_path(structures[-1], entry.get("log_dir"))
        return path if os.path.exists(path) else None

    if not has_structure_signal(messages, entry.get("query", ""), final_answer):
        return None
    log_dir = _artifact_log_dir(messages, entry)
    if log_dir and os.path.isdir(log_dir):
        return find_latest_xyz_file_in_dir(log_dir)
    return None


def _render_html_report(
    idx: int, html_filename: str, messages: list, entry: dict
) -> None:
    """Render an HTML report expander and download button.

    Parameters
    ----------
    idx : int
        One-based exchange index.
    html_filename : str
        HTML report path or filename.
    messages : list
        Message-like objects from the exchange.
    entry : dict
        Conversation-history entry.
    """
    with st.expander("\U0001f4ca Report", expanded=False):
        try:
            report = results.Result(
                idx, entry.get("query", ""), html_filename, _artifact_log_dir(messages, entry)
            )
            html_content = report.read().decode("utf-8")

            report_structure = extract_xyz_from_report_html(html_content)
            if report_structure:
                display_molecular_structure(
                    report_structure["atomic_numbers"],
                    report_structure["positions"],
                    title=f"Molecular Structure (Report {idx})",
                )

            st.download_button(
                "Download HTML Report",
                data=html_content,
                file_name=Path(html_filename).name,
                mime="text/html",
                key=f"download_report_{idx}",
            )
            if html_filename in (entry.get("artifacts") or []):
                st.caption("Open Results to inspect the source or run the interactive page.")
        except FileNotFoundError:
            path = Path(html_filename)
            if path.is_absolute() and path.is_file():
                st.warning(
                    "This report was saved outside this conversation's folder, so "
                    f"it can't be shown here. Open it from `{path}`."
                )
            else:
                st.warning(f"HTML file '{html_filename}' not found")
        except Exception as e:
            st.error(f"Error displaying HTML: {e}")


def _artifact_log_dir(messages: list, entry: dict) -> Optional[str]:
    """Return the log directory tied to a specific conversation entry.

    Parameters
    ----------
    messages : list
        Message-like objects from the exchange.
    entry : dict
        Conversation-history entry.

    Returns
    -------
    str or None
        Artifact/log directory, if found.
    """
    entry_log_dir = entry.get("log_dir")
    if entry_log_dir:
        return entry_log_dir

    # Fallback for legacy entries: paths mentioned in messages.  Only accept
    # directories inside the UI log root -- anything else (e.g. the launch
    # directory) is full of files from unrelated runs and showing one of
    # those is worse than showing nothing.
    candidate = extract_log_dir_from_messages(messages)
    if not candidate:
        return None
    root = st.session_state.get("ui_log_root")
    if not root:
        return None
    try:
        if Path(candidate).resolve().is_relative_to(Path(root).resolve()):
            return candidate
    except OSError:
        return None
    return None


def _latest_artifact_path(directory: Optional[str], pattern: str) -> Optional[str]:
    """Return the newest shallow match for an output artifact pattern.

    Parameters
    ----------
    directory : str, optional
        Directory to search.
    pattern : str
        Glob pattern to match.

    Returns
    -------
    str or None
        Newest matching file path, or ``None``.
    """
    if not directory or not os.path.isdir(directory):
        return None

    candidates: list[Path] = []
    try:
        candidates.extend(path for path in Path(directory).glob(pattern) if path.is_file())
    except OSError:
        return None

    if not candidates:
        return None
    return str(max(candidates, key=lambda path: path.stat().st_mtime))


def _resolve_artifact_path(filename: str, directory: Optional[str]) -> str:
    """Resolve an artifact path relative to its run directory when known.

    Parameters
    ----------
    filename : str
        Absolute or relative artifact path.
    directory : str, optional
        Run artifact directory.

    Returns
    -------
    str
        Resolved artifact path.
    """
    if os.path.isabs(filename):
        return filename
    if directory:
        return str(Path(directory) / filename)
    return filename


def _is_linear_geometry(atoms) -> bool:
    """Return whether an ASE ``Atoms`` object is (near-)linear.

    A linear molecule has one vanishing principal moment of inertia.

    Parameters
    ----------
    atoms : ase.Atoms
        Structure to inspect.

    Returns
    -------
    bool
        ``True`` when the geometry is linear.
    """
    try:
        moments = sorted(abs(float(m)) for m in atoms.get_moments_of_inertia())
    except Exception:
        return False
    if len(moments) < 3 or moments[-1] <= 0:
        return False
    return moments[0] < 1e-3 * moments[-1]


def _num_nonvibrational_modes(
    total_modes: int,
    log_dir: Optional[str],
    structure_path: Optional[str] = None,
) -> int:
    """Return how many legacy translational/rotational rows to skip.

    Current frequency CSV files contain only molecular vibrations.  Legacy
    files contain all ``3N`` modes, so their leading translation/rotation rows
    are removed when the corresponding structure is available.

    Parameters
    ----------
    total_modes : int
        Total number of rows in the frequency table.
    log_dir : str, optional
        Directory to search for a structure file used to test linearity.
    structure_path : str, optional
        Structure file recorded for the exchange; preferred over searching
        *log_dir* so the geometry matches the frequency table.

    Returns
    -------
    int
        Number of leading modes to discard.
    """
    xyz = structure_path
    if not xyz:
        if not log_dir:
            return 0
        xyz = find_latest_xyz_file_in_dir(log_dir)
    if not xyz:
        return 0

    try:
        atoms = ase_read(xyz)
    except Exception:
        return 0

    n_atoms = len(atoms)
    if total_modes != 3 * n_atoms:
        return 0
    if n_atoms == 1:
        return 3
    if n_atoms == 2 or _is_linear_geometry(atoms):
        return 5
    return 6


def _trajectory_mode_index(filename: str, fallback: int) -> int:
    """Return the original ASE mode index encoded in a trajectory filename."""
    try:
        return int(Path(filename).stem.rsplit(".", 1)[1])
    except (IndexError, ValueError):
        return fallback


def _format_frequency_option(
    value: object, display_index: int, imaginary: bool = False
) -> str:
    """Format a one-based mode label for a vibrational-frequency dropdown."""
    raw_value = str(value).strip()
    has_imaginary_suffix = raw_value.endswith("i")
    numeric_value = raw_value[:-1] if has_imaginary_suffix else raw_value
    suffix = "i" if imaginary or has_imaginary_suffix else ""
    try:
        frequency = f"{float(numeric_value):.2f}{suffix}"
    except ValueError:
        frequency = raw_value
    return f"Mode {display_index}: {frequency} cm⁻¹"


@st.cache_data(show_spinner=False)
def _cached_mode_frames(traj_path: str, mtime: float) -> Optional[str]:
    """Load a normal-mode trajectory as multi-model XYZ text (cached).

    Parameters
    ----------
    traj_path : str
        Path to the mode's ``.traj`` file.
    mtime : float
        File modification time; part of the cache key so rewritten
        files re-load.

    Returns
    -------
    str or None
        XYZ frame text, or ``None`` when the file cannot be read.
    """
    try:
        from ase.io.trajectory import Trajectory

        with Trajectory(traj_path) as traj:
            return trajectory_to_xyz_frames(traj)
    except Exception:
        return None


def _render_ir_explorer_panel(
    idx: int,
    peaks_path: Optional[str],
    freq_path: Optional[str],
    log_dir: Optional[str],
) -> bool:
    """Render the linked viewer + spectrum explorer for an IR run.

    Needs the per-mode peak data (``ir_peaks_*.csv``); returns ``False``
    so the caller falls back to the static layout when it is missing.

    Parameters
    ----------
    idx : int
        One-based exchange index.
    peaks_path : str, optional
        Resolved ``ir_peaks_*.csv`` path.
    freq_path : str, optional
        Resolved ``frequencies_*.csv`` path (maps modes to trajectories).
    log_dir : str, optional
        Run artifact directory.

    Returns
    -------
    bool
        ``True`` when the explorer was rendered.
    """
    if not peaks_path or not os.path.exists(peaks_path):
        return False
    if not freq_path or not os.path.exists(freq_path):
        return False
    try:
        from ui import plots as ui_plots
        from ui.ir_explorer import render_ir_explorer
    except ImportError:
        return False

    peak_records = ui_plots.load_ir_peaks_csv(peaks_path)
    if not peak_records:
        return False
    real_peaks = [
        p
        for p in peak_records
        if not p["imaginary"] and p["frequency"] is not None
    ]
    if not real_peaks:
        return False

    # Map mode index -> trajectory filename via the frequencies table.
    traj_names: dict[int, str] = {}
    try:
        df = pd.read_csv(freq_path, index_col=False, names=["filename", "frequency"])
        for row_idx, row in df.iterrows():
            name = str(row["filename"])
            traj_names[_trajectory_mode_index(name, row_idx)] = name
    except Exception:
        pass

    # ----- Controls: mode dropdown + Gaussian width slider -----
    col_mode, col_width = st.columns([3, 2], vertical_alignment="bottom")
    with col_mode:
        mode_labels: dict[int, str] = {}
        for display_index, p in enumerate(peak_records, start=1):
            freq_value = p["frequency"] if p["frequency"] is not None else 0.0
            mode_labels[p["mode"]] = _format_frequency_option(
                freq_value,
                display_index,
                p["imaginary"],
            )
        selected_mode = st.selectbox(
            "Normal mode",
            list(mode_labels),
            index=0,
            format_func=mode_labels.__getitem__,
            key=f"ir_frequency_select_{idx}",
        )
    with col_width:
        width = st.slider(
            "Peak width (FWHM, cm⁻¹)",
            min_value=1,
            max_value=100,
            value=8,
            key=f"ir_width_{idx}",
        )

    curve_x, curve_y = ui_plots.gaussian_broadened_spectrum(
        [p["frequency"] for p in real_peaks],
        [p["intensity"] for p in real_peaks],
        float(width),
    )

    import numpy as np

    traj_base = str(Path(freq_path).parent)
    peaks_payload = []
    for p in peak_records:
        frames = None
        traj_name = traj_names.get(p["mode"])
        if traj_name:
            traj_path = _resolve_artifact_path(traj_name, traj_base)
            if os.path.exists(traj_path):
                frames = _cached_mode_frames(
                    traj_path, os.path.getmtime(traj_path)
                )
        freq_value = p["frequency"] if p["frequency"] is not None else 0.0
        marker_y = (
            float(np.interp(freq_value, curve_x, curve_y))
            if not p["imaginary"]
            else 0.0
        )
        peaks_payload.append(
            {
                "mode": p["mode"],
                "freq": freq_value,
                "intensity": p["intensity"],
                "imaginary": p["imaginary"],
                "y": marker_y,
                "frames": frames,
            }
        )

    render_ir_explorer(curve_x, curve_y, peaks_payload, selected_mode)
    selected_record = next(
        (p for p in peak_records if p["mode"] == selected_mode), None
    )
    if selected_record is not None and selected_record["imaginary"]:
        st.caption(
            "The selected mode is imaginary and not part of the spectrum."
        )
    st.caption(
        "Hover a peak to preview its normal mode; the dropdown selection "
        "stays highlighted."
    )
    return True


def _render_ir_spectrum(idx: int, messages: list, entry: dict) -> None:
    """Render IR spectrum plot, frequency table, and trajectory viewer.

    Parameters
    ----------
    idx : int
        One-based exchange index.
    messages : list
        Message-like objects from the exchange.
    entry : dict
        Conversation-history entry.
    """
    log_dir = _artifact_log_dir(messages, entry)
    artifact_kinds = _entry_artifact_kinds(entry)
    peaks_path = None
    if artifact_kinds is not None:
        # Use exactly the files this exchange produced.
        ir_files = artifact_kinds.get(artifact_utils.IR_PLOTS, [])
        freq_files = artifact_kinds.get(artifact_utils.FREQUENCY_TABLES, [])
        peaks_files = artifact_kinds.get(artifact_utils.IR_PEAKS, [])
        ir_path = (
            _resolve_artifact_path(ir_files[-1], log_dir) if ir_files else None
        )
        freq_path = (
            _resolve_artifact_path(freq_files[-1], log_dir) if freq_files else None
        )
        if peaks_files:
            peaks_path = _resolve_artifact_path(peaks_files[-1], log_dir)
    else:
        # Legacy entries: newest match in the entry's own log directory.
        ir_path = _latest_artifact_path(log_dir, "ir_spectrum*.png")
        freq_path = _latest_artifact_path(log_dir, "frequencies*.csv")

    if not ir_path and not freq_path:
        st.warning("IR spectrum not found.")
        return

    # vib/thermo runs record frequencies but no spectrum -- label honestly.
    has_spectrum_data = bool(
        artifact_kinds and artifact_kinds.get(artifact_utils.IR_SPECTRA)
    )
    label = (
        "\U0001f50d IR Spectrum"
        if ir_path or has_spectrum_data or artifact_kinds is None
        else "\U0001f50d Vibrational Modes"
    )
    with st.expander(label, expanded=True):
        # Runs with per-mode peak data get the linked explorer: hover a
        # peak to see its mode animate, re-broaden with the width slider.
        if _render_ir_explorer_panel(idx, peaks_path, freq_path, log_dir):
            return

        col1, col2 = st.columns(2, border=True)

        with col1:
            if not _render_interactive_ir_spectrum(idx, artifact_kinds, log_dir):
                # Runs without spectrum data only produced the static image.
                if ir_path and os.path.exists(ir_path):
                    st.image(ir_path)
                elif artifact_kinds is not None:
                    st.caption(
                        "This run computed vibrational modes; no IR spectrum "
                        "was requested."
                    )
                else:
                    st.warning("IR spectrum plot not found.")

        with col2:
            if not freq_path or not os.path.exists(freq_path):
                st.warning("Frequencies file not found.")
                return

            df = pd.read_csv(
                freq_path,
                index_col=False,
                names=["filename", "frequency"],
            )
            exchange_xyz = None
            if artifact_kinds is not None:
                structures = artifact_kinds.get(artifact_utils.STRUCTURES, [])
                if structures:
                    exchange_xyz = _resolve_artifact_path(structures[-1], log_dir)
            n_skip = _num_nonvibrational_modes(
                len(df), log_dir, structure_path=exchange_xyz
            )
            modes = df.iloc[n_skip:] if len(df) > n_skip else df

            if modes.empty:
                st.warning("No vibrational frequencies found.")
                return

            st.write("**Select a frequency to visualize:**")
            frequency_labels = {}
            for display_index, (mode_idx, row) in enumerate(
                modes.iterrows(), start=1
            ):
                freq_text = str(row["frequency"]).strip()
                frequency_labels[mode_idx] = _format_frequency_option(
                    freq_text, display_index
                )

            selected_mode_row = st.selectbox(
                "Frequency",
                list(frequency_labels),
                index=0,
                format_func=frequency_labels.__getitem__,
                key=f"ir_frequency_select_{idx}",
            )
            traj_file = str(modes.loc[selected_mode_row]["filename"])
            # The CSV lists bare trajectory names; they live next to the CSV
            # (the run's own turn directory), not at the chat-dir root.
            traj_base = str(Path(freq_path).parent) if freq_path else log_dir
            traj_path = _resolve_artifact_path(traj_file, traj_base)
            if not os.path.exists(traj_path):
                st.warning(f"Trajectory file '{traj_file}' not found.")
            elif not PY3DMOL_AVAILABLE:
                st.info(
                    "3D viewer not available; install py3Dmol to animate "
                    "trajectories."
                )
            else:
                from ase.io.trajectory import Trajectory

                traj = Trajectory(traj_path)
                view = visualize_trajectory(traj)
                view.zoomTo()
                render_py3dmol(view)


def _render_interactive_ir_spectrum(
    idx: int, artifact_kinds: Optional[dict], log_dir: Optional[str]
) -> bool:
    """Render the exchange's IR spectrum as an interactive chart.

    Parameters
    ----------
    idx : int
        One-based exchange index.
    artifact_kinds : dict or None
        Classified artifacts for the exchange.
    log_dir : str, optional
        Run artifact directory.

    Returns
    -------
    bool
        ``True`` when the interactive chart was rendered.
    """
    if not artifact_kinds:
        return False
    spectra = artifact_kinds.get(artifact_utils.IR_SPECTRA, [])
    if not spectra:
        return False
    try:
        from ui import plots as ui_plots
    except ImportError:
        return False

    csv_path = _resolve_artifact_path(spectra[-1], log_dir)
    data = ui_plots.load_ir_spectrum_csv(csv_path)
    if data is None:
        return False
    frequencies, intensities = data
    st.plotly_chart(
        ui_plots.ir_spectrum_figure(frequencies, intensities),
        use_container_width=True,
        key=f"ir_chart_{idx}",
    )
    return True


@st.cache_data(show_spinner=False)
def _cached_optimization_steps(traj_path: str, mtime: float):
    """Load per-step energies/forces and geometries of an optimization (cached).

    Parameters
    ----------
    traj_path : str
        Path to the optimizer's ``.traj`` file.
    mtime : float
        File modification time; part of the cache key so rewritten files
        re-load.

    Returns
    -------
    tuple[list[dict], str] or None
        ``(steps, frames_xyz)`` as returned by
        :func:`ui.opt_explorer.read_optimization_steps`.
    """
    from ui.opt_explorer import read_optimization_steps

    return read_optimization_steps(traj_path)


def _load_optimization_explorer(traj_path: str):
    """Load explorer data for *traj_path*, or ``None`` when unavailable.

    Parameters
    ----------
    traj_path : str
        Resolved optimizer trajectory path.

    Returns
    -------
    tuple[list[dict], str] or None
        ``(steps, frames_xyz)`` with at least two steps.
    """
    try:
        loaded = _cached_optimization_steps(traj_path, os.path.getmtime(traj_path))
    except OSError:
        return None
    if loaded is None or len(loaded[0]) < 2:
        return None
    return loaded


def _render_optimization_explorer(idx: int, steps: list, frames_xyz: str) -> None:
    """Render the linked convergence plot + per-step 3D viewer.

    Parameters
    ----------
    idx : int
        One-based exchange index.
    steps : list[dict]
        Per-frame records from :func:`_load_optimization_explorer`.
    frames_xyz : str
        Multi-model XYZ text aligned with *steps*.
    """
    from ui.opt_explorer import render_opt_explorer

    col_speed, col_note = st.columns([1, 3], vertical_alignment="bottom")
    with col_speed:
        interval_ms = st.select_slider(
            "Playback speed",
            options=[600, 400, 250, 150, 80],
            value=250,
            format_func=lambda ms: f"{1000 / ms:.0f} fps",
            key=f"opt_speed_{idx}",
        )
    with col_note:
        st.caption(
            "Hover or click a step to see its geometry; use Play/Pause or the "
            "slider to animate the optimization path."
        )
    render_opt_explorer(steps, frames_xyz, interval_ms=int(interval_ms))


def _render_optimization_section(
    idx: int, entry: dict, artifact_kinds: dict
) -> None:
    """Render convergence chart and animation for an optimization run.

    Parameters
    ----------
    idx : int
        One-based exchange index.
    entry : dict
        Conversation-history entry.
    artifact_kinds : dict
        Classified artifacts for the exchange.
    """
    try:
        from ui import plots as ui_plots
    except ImportError:
        return

    traj_rel = artifact_kinds[artifact_utils.TRAJECTORIES][-1]
    traj_path = _resolve_artifact_path(traj_rel, entry.get("log_dir"))
    if not os.path.exists(traj_path):
        return

    # Linked explorer: every step in the plot maps to its geometry, with
    # Play/Pause and a step slider.  The separate chart + auto-looping
    # viewer is only a fallback when the frames cannot be embedded.
    explorer_steps = _load_optimization_explorer(traj_path)
    if explorer_steps is not None:
        steps, frames_xyz = explorer_steps
        # The last step is always kept when downsampling.
        total_steps = steps[-1]["step"] + 1
        with st.expander(
            f"\U0001f4c9 Optimization ({total_steps} steps)", expanded=False
        ):
            _render_optimization_explorer(idx, steps, frames_xyz)
        return

    data = ui_plots.read_optimization_trajectory(traj_path)
    if data is None:
        return
    energies, fmax_values = data
    if len(energies) < 2:
        return

    with st.expander(
        f"\U0001f4c9 Optimization ({len(energies)} steps)", expanded=False
    ):
        col_chart, col_anim = st.columns(2, border=True)
        with col_chart:
            st.plotly_chart(
                ui_plots.convergence_figure(energies, fmax_values),
                use_container_width=True,
                key=f"convergence_{idx}",
            )
        with col_anim:
            if PY3DMOL_AVAILABLE:
                try:
                    from ase.io.trajectory import Trajectory

                    view = visualize_trajectory(Trajectory(traj_path))
                    view.zoomTo()
                    render_py3dmol(view)
                    st.caption("Optimization path animation")
                except Exception as exc:
                    st.warning(f"Could not animate trajectory: {exc}")
            else:
                st.info("Install py3Dmol to animate the optimization path.")


def _render_verbose_info(idx: int, messages: list, entry: dict) -> None:
    """Render raw result/debug information for an exchange.

    Parameters
    ----------
    idx : int
        One-based exchange index.
    messages : list
        Message-like objects from the exchange.
    entry : dict
        Conversation-history entry.
    """
    structure = find_structure_in_messages(messages)
    with st.expander(f"\U0001f50d Verbose Info (Query {idx})", expanded=False):
        st.write(f"**Number of messages:** {len(messages)}")
        st.write(f"**Structure found:** {'Yes' if structure else 'No'}")
        raw_result = entry.get("result")
        if st.session_state.last_run_query == entry.get("query"):
            if st.session_state.last_run_error:
                st.write("**Last run error:**")
                st.code(str(st.session_state.last_run_error))
            if st.session_state.last_run_result is not None:
                raw_result = st.session_state.last_run_result

        st.write("**Raw result:**")
        st.code(pprint.pformat(raw_result, width=1, compact=False), language="text")


def _render_example_queries(config: dict, selected_model: str) -> None:
    """Show example queries that the user can click to submit directly.

    Parameters
    ----------
    config : dict
        Nested UI configuration.
    selected_model : str
        Selected model name.
    """
    # Hide after the first message or during an interrupt
    if (
        st.session_state.conversation_history
        or st.session_state.pending_human_question is not None
    ):
        return

    with st.expander("Example Queries", expanded=False):
        st.markdown("**Based on your current configuration:**")
        st.markdown(f"- Model: {selected_model}")
        st.markdown(
            f"- Default Calculator: {resolve_default_calculator(config)}"
        )

        examples = [
            "What is the SMILES string for caffeine?",
            "Create an interactive bond length explorer for H₂ with a distance slider. "
            "Reply with one self-contained html code block using inline CSS, SVG and "
            "JavaScript, without external resources.",
            f"Optimize the geometry of water molecule using {resolve_default_calculator(config)}",
            "Calculate the infrared spectrum of methanol with xtb calculator",
            "What is the reaction enthalpy of methane combustion using mace_mp",
        ]
        for ex in examples:
            if st.button(ex, key=f"ex_{ex}"):
                st.session_state._pending_example_query = ex
                st.rerun()


def _render_pending_interrupt() -> None:
    """Show the agent's pending question and any prior interrupt exchanges."""
    question = st.session_state.pending_human_question
    if question is None:
        return

    # Show the original user query that triggered the interrupt
    original_query = st.session_state.pending_interrupt_query
    if original_query:
        with st.chat_message("user"):
            _render_markdown_with_math(original_query)

    # Show any prior interrupt exchanges in this chain
    for exch in st.session_state.interrupt_exchanges:
        with st.chat_message("assistant"):
            _render_markdown_with_math(exch["question"])
        with st.chat_message("user"):
            _render_markdown_with_math(exch["answer"])

    records = st.session_state.get("pending_interrupts") or []

    # Show the current pending question / action reviews
    with st.chat_message("assistant"):
        if _pending_is_review(records):
            _render_review_cards(records)
        else:
            st.info("The agent needs your input to continue.", icon="\u2753")
            _render_markdown_with_math(question)
            if any(is_tool_review(r.get("payload")) for r in records):
                st.caption(
                    "This pause also includes Deep Agent actions; a typed reply "
                    "answers the question and returns it as revision "
                    "instructions for those actions."
                )

    # Cancel button
    if st.button("Cancel", key="cancel_interrupt"):
        _clear_interrupt_state()
        st.rerun()


def _render_review_cards(records: list[dict]) -> None:
    """Render Deep Agent action reviews with Approve/Reject controls.

    One pending action gets direct Approve/Reject buttons.  Several get a
    per-action choice plus Submit, Approve all and Reject all.  Typing in
    the chat input instead rejects the action(s) with the text as
    revision instructions, mirroring the CLI.

    Parameters
    ----------
    records : list[dict]
        Pending interrupt records, all of which are tool reviews.
    """
    rows = _review_actions(records)
    total = len(rows)
    st.info(
        "The Deep Agent wants to run the following "
        f"{'action' if total == 1 else str(total) + ' actions'}. Review and "
        "decide, or type instructions below to skip and revise.",
        icon="\U0001f6e1\ufe0f",
    )
    decisions: dict[tuple[int, int], dict] = {}
    # Widget keys include the interrupt ids/count so a later review renders
    # fresh controls instead of inheriting the previous choices.
    nonce = st.session_state.get("review_nonce", 0)
    for position, (record_index, action_index, payload, action) in enumerate(rows, start=1):
        key = f"review_{nonce}_{record_index}_{action_index}"
        render_action_card(action, position, total)
        allowed = allowed_decisions(payload, str(action.get("name", "unknown")))
        if not allowed:
            st.error(
                f"Action {action.get('name', 'unknown')!r} does not allow "
                "approve/reject; cancel and revise the request."
            )
            return
        if total == 1:
            col_ok, col_no = st.columns(2)
            with col_ok:
                if "approve" in allowed and st.button(
                    "\u2705 Approve", key=f"{key}_approve", type="primary",
                    use_container_width=True,
                ):
                    _submit_review_decisions(
                        records, {(record_index, action_index): {"type": "approve"}},
                        "Approved",
                    )
            with col_no:
                if "reject" in allowed and st.button(
                    "\u274c Reject", key=f"{key}_reject", use_container_width=True,
                ):
                    _submit_review_decisions(
                        records, {(record_index, action_index): {"type": "reject"}},
                        "Rejected",
                    )
            return
        options = [d for d in ("approve", "reject") if d in allowed]
        choice = st.radio(
            "Decision",
            options,
            index=0,
            horizontal=True,
            format_func=str.capitalize,
            key=f"{key}_choice",
        )
        decisions[(record_index, action_index)] = {"type": choice}

    col_submit, col_all_ok, col_all_no = st.columns(3)
    with col_submit:
        if st.button(
            "Submit decisions", key=f"review_{nonce}_submit", type="primary",
            use_container_width=True,
        ):
            approved = sum(1 for d in decisions.values() if d["type"] == "approve")
            _submit_review_decisions(
                records, decisions,
                f"Approved {approved} of {total}, rejected {total - approved}",
            )
    with col_all_ok:
        if st.button(
            "\u2705 Approve all", key=f"review_{nonce}_approve_all",
            use_container_width=True,
        ):
            _submit_review_decisions(
                records,
                {k: {"type": "approve"} for k in decisions},
                f"Approved all {total} actions",
            )
    with col_all_no:
        if st.button(
            "\u274c Reject all", key=f"review_{nonce}_reject_all",
            use_container_width=True,
        ):
            _submit_review_decisions(
                records,
                {k: {"type": "reject"} for k in decisions},
                f"Rejected all {total} actions",
            )


def _submit_review_decisions(
    records: list[dict], decisions: dict[tuple[int, int], dict], display_text: str
) -> None:
    """Resume the paused workflow with the chosen action decisions."""
    try:
        answers = _decision_answers(records, decisions)
        resume_value = _build_resume_value(records, answers)
    except ValueError as exc:
        st.error(str(exc))
        return
    thread_id = st.session_state.get("pending_interrupt_thread_id")
    _resume_pending_interrupts(resume_value, display_text, thread_id, None)


def _clear_interrupt_state() -> None:
    """Clear all interrupt-related session state."""
    st.session_state.pending_human_question = None
    st.session_state.pending_interrupts = None
    st.session_state.pending_interrupt_config = None
    st.session_state.pending_interrupt_query = None
    st.session_state.pending_interrupt_thread_id = None
    st.session_state.pending_interrupt_prev_msg_count = 0
    st.session_state.pending_interrupt_model = None
    st.session_state.pending_interrupt_workflow = None
    st.session_state.pending_interrupt_log_dir = None
    st.session_state.pending_interrupt_turn_dir = None
    st.session_state.pending_interrupt_artifact_snapshot = None
    st.session_state.pending_interrupt_attachments = None
    st.session_state.interrupt_count = 0
    st.session_state.interrupt_exchanges = []


def _classify_message(msg):
    """Classify a LangGraph message for UI display.

    Parameters
    ----------
    msg : Any
        LangGraph/LangChain message to classify.

    Returns
    -------
    tuple or None
        ``("tool_call", [tool_names])``, ``("tool_result", tool_name)``, or
        ``None`` when not relevant for display.
    """
    tool_calls = getattr(msg, "tool_calls", None)
    if tool_calls:
        names = [tc.get("name", "unknown") for tc in tool_calls if isinstance(tc, dict)]
        if names:
            return ("tool_call", names)
    if getattr(msg, "type", None) == "tool":
        name = getattr(msg, "name", None)
        if name:
            return ("tool_result", name)
    return None


def _stream_workflow(stream_input, config, agent, msg_queue):
    """Run the agent workflow in a background thread, pushing events to a queue.

    Events pushed:
        ("tool_call", [tool_names])   — agent is calling tool(s)
        ("tool_result", tool_name)    — a tool finished
        ("interrupt", [{"id", "payload"}, ...])  — pending interrupts
        ("done", last_state)
        ("error", exception)

    Parameters
    ----------
    stream_input : dict or Command
        Initial workflow input or resume command.
    config : dict
        LangGraph run configuration.
    agent : ChemGraph
        Active ChemGraph agent.
    msg_queue : queue.Queue
        Queue receiving stream events for the UI thread.
    """
    from langgraph.errors import GraphInterrupt

    async def _run():
        """Stream the workflow and enqueue UI events."""
        prev_msgs: list = []
        last_st = None
        streamed: list = []
        bare_interrupt = False

        try:
            async for s in agent.workflow.astream(
                stream_input, stream_mode="values", config=config
            ):
                if "__interrupt__" in s:
                    streamed.extend(normalize_interrupts(s["__interrupt__"]))
                    bare_interrupt = True

                if "messages" in s and s["messages"] != prev_msgs:
                    new_message = s["messages"][-1]
                    classified = _classify_message(new_message)
                    if classified:
                        msg_queue.put(classified)
                    prev_msgs = s["messages"]
                last_st = s
        except GraphInterrupt as gi:
            streamed.extend(normalize_interrupts(gi.args[0] if gi.args else []))
            bare_interrupt = True

        # Prefer the checkpoint's pending interrupts (they carry stable ids
        # and cover pauses that were not streamed), like the CLI does.
        snapshot = None
        try:
            snapshot = agent.workflow.get_state(config)
        except Exception:
            snapshot = None
        pending = collect_pending_interrupts(
            streamed, snapshot, fallback=bare_interrupt
        )

        if pending:
            msg_queue.put(("interrupt", _pending_to_records(pending)))
        else:
            msg_queue.put(("done", last_st))

    try:
        asyncio.run(_run())
    except HumanInputRequired as hir:
        payload = getattr(hir, "payload", None)
        if payload is None:
            payload = {"question": hir.question}
        msg_queue.put(("interrupt", [{"id": "", "payload": payload}]))
    except Exception as exc:
        msg_queue.put(("error", exc))


def _pending_to_records(pending) -> list[dict]:
    """Convert ``PendingInterrupt`` objects to plain session-state records."""
    return [{"id": item.id, "payload": item.payload} for item in pending]


def _pending_summary(records: list[dict]) -> str:
    """Return the text shown for a set of pending interrupts."""
    parts = []
    for record in records:
        payload = record.get("payload")
        if is_tool_review(payload):
            parts.append(review_summary(payload))
        else:
            parts.append(interrupt_question(payload))
    return "\n\n".join(parts) if parts else "The workflow needs your input."


def _pending_is_review(records: Optional[list[dict]]) -> bool:
    """Return whether every pending interrupt is a Deep Agent action review."""
    return bool(records) and all(
        is_tool_review(record.get("payload")) for record in records
    )


def _review_actions(records: list[dict]) -> list[tuple[int, int, dict, dict]]:
    """Flatten pending reviews into ``(record_index, action_index, payload, action)``.

    Identical actions may repeat, so positions are tracked explicitly.
    """
    rows = []
    for record_index, record in enumerate(records):
        payload = record.get("payload")
        if not is_tool_review(payload):
            continue
        for action_index, action in enumerate(payload["action_requests"]):
            if isinstance(action, dict):
                rows.append((record_index, action_index, payload, action))
    return rows


def _build_resume_value(records: list[dict], answers: list) -> Any:
    """Combine per-interrupt answers into the LangGraph resume value.

    A single pending interrupt resumes with its answer directly; several
    resume with a mapping keyed by interrupt id, which therefore must be
    present on every record.

    Raises
    ------
    ValueError
        When several interrupts are pending but not all expose ids.
    """
    if len(records) == 1:
        return answers[0]
    if any(not record.get("id") for record in records):
        raise ValueError(
            "Multiple pending interrupts do not expose stable IDs and cannot "
            "be resumed safely."
        )
    return {
        record["id"]: answer
        for record, answer in zip(records, answers, strict=True)
    }


def _text_answers(records: list[dict], text: str) -> list:
    """Answer every pending interrupt with typed text.

    Plain questions receive the text; action reviews treat it as revision
    instructions and reject each action with that message (the CLI's
    "type instructions to skip this action and revise it").
    """
    answers = []
    for record in records:
        payload = record.get("payload")
        if is_tool_review(payload):
            decisions = []
            for action in payload["action_requests"]:
                name = str(action.get("name", "unknown")) if isinstance(action, dict) else "unknown"
                allowed = allowed_decisions(payload, name)
                if "reject" not in allowed:
                    # Like the CLI: typed instructions are a rejection, and a
                    # response the policy does not allow is refused rather
                    # than converted into some other (e.g. approving) decision.
                    raise ValueError(
                        f"Deep Agent action {name!r} cannot be rejected; typed "
                        "instructions are not allowed for it. Use the buttons "
                        "on the review card."
                    )
                decisions.append({"type": "reject", "message": text})
            answers.append({"decisions": decisions})
        else:
            answers.append(text)
    return answers


def _decision_answers(records: list[dict], decisions: dict[tuple[int, int], dict]) -> list:
    """Assemble per-interrupt ``{"decisions": [...]}`` from card choices.

    Parameters
    ----------
    records : list[dict]
        Pending interrupt records (all reviews).
    decisions : dict
        ``(record_index, action_index) -> decision`` chosen in the UI.
    """
    answers = []
    for record_index, record in enumerate(records):
        payload = record["payload"]
        chosen = []
        for action_index, action in enumerate(payload["action_requests"]):
            decision = decisions.get((record_index, action_index))
            if decision is None:
                raise ValueError("Every action needs a decision.")
            name = str(action.get("name", "unknown")) if isinstance(action, dict) else "unknown"
            if decision["type"] not in allowed_decisions(payload, name):
                raise ValueError(
                    f"Decision {decision['type']!r} is not allowed for {name!r}."
                )
            chosen.append(decision)
        answers.append({"decisions": chosen})
    return answers


def _poll_and_display(msg_queue, status_container, placeholder, thread):
    """Poll the message queue and render a compact tool-call log.

    Uses a single ``st.empty()`` placeholder to re-render the full list
    each time, so completed tools get a checkmark and only the active
    tool shows a spinner indicator.

    Returns:
        ("done", last_state) | ("interrupt", question) | ("error", exception)

    Parameters
    ----------
    msg_queue : queue.Queue
        Queue receiving stream events.
    status_container : DeltaGenerator
        Streamlit status container.
    placeholder : DeltaGenerator
        Placeholder used for the tool-call log.
    thread : threading.Thread
        Background stream thread.

    Returns
    -------
    tuple
        ``("done", state)``, ``("interrupt", question)``, or
        ``("error", exception)``.
    """
    completed: list[str] = []  # tools that finished
    active: list[str] = []  # tools currently running

    def _render():
        """Render the current tool-call status list."""
        lines = []
        for name in completed:
            lines.append(f"- :green[**{name}**] :white_check_mark:")
        for name in active:
            lines.append(f"- **{name}** :hourglass_flowing_sand:")
        placeholder.markdown("\n".join(lines) if lines else "")

    while True:
        try:
            event_type, event_data = msg_queue.get(timeout=0.1)
        except queue.Empty:
            if not thread.is_alive():
                try:
                    event_type, event_data = msg_queue.get_nowait()
                except queue.Empty:
                    return ("error", RuntimeError("Stream ended without result."))
            else:
                continue

        if event_type == "tool_call":
            # Mark previously active tools as completed
            completed.extend(active)
            active.clear()
            active.extend(event_data)
            label = ", ".join(event_data)
            status_container.update(label=f"Running {label}", state="running")
            _render()
        elif event_type == "tool_result":
            # Move this specific tool from active to completed
            if event_data in active:
                active.remove(event_data)
            if event_data not in completed:
                completed.append(event_data)
            if active:
                status_container.update(
                    label=f"Running {', '.join(active)}", state="running"
                )
            else:
                status_container.update(label="Thinking...", state="running")
            _render()
        elif event_type in ("done", "interrupt", "error"):
            # Final render — mark everything as completed
            completed.extend(active)
            active.clear()
            _render()
            return (event_type, event_data)


def _handle_query_submission(
    query: str,
    thread_id: int,
    endpoint_status: dict,
    selected_base_url: Optional[str],
    attachments: Optional[list] = None,
) -> None:
    """Handle a submitted user query and stream the workflow response.

    Parameters
    ----------
    query : str
        User query text.
    thread_id : int
        Current LangGraph thread ID.
    endpoint_status : dict
        Local endpoint status dictionary.
    selected_base_url : str, optional
        Model endpoint URL used in error messages.
    attachments : list, optional
        Uploaded files from the chat input.
    """
    if not endpoint_status["ok"]:
        msg = (
            f"Cannot reach local model endpoint `{selected_base_url}`. "
            f"{endpoint_status['message']}"
        )
        st.session_state.last_run_error = RuntimeError(msg)
        st.error(msg)
        return
    if not st.session_state.agent:
        st.error("Agent not ready. Please check configuration and try again.")
        return
    if not query.strip():
        return

    trimmed_query = query.strip()
    agent = st.session_state.agent
    cfg = {"configurable": {"thread_id": str(thread_id)}}
    cfg["recursion_limit"] = agent.recursion_limit
    st.session_state.last_run_query = trimmed_query
    st.session_state.last_run_error = None
    st.session_state.last_run_result = None

    # Agent setup (mirroring agent.run() preamble). Tools write into a
    # per-query turn directory inside the chat log dir.
    turn_dir = _activate_turn_dir(
        agent.log_dir, len(st.session_state.conversation_history) + 1
    )
    _set_agent_log_dir(agent, turn_dir)
    try:
        agent._ensure_session(trimmed_query)
    except Exception:
        pass

    # Snapshot message count before streaming so we can isolate new messages
    prev_msg_count = 0
    try:
        snapshot = agent.workflow.get_state(cfg)
        if snapshot and snapshot.values:
            prev_msg_count = len(snapshot.values.get("messages", []))
    except Exception:
        pass

    # Snapshot the log dir so files created by this run can be attributed
    # to exactly this exchange.
    artifact_snapshot = artifact_utils.snapshot_mtimes(agent.log_dir)

    # Save attachments into the turn directory (after the snapshot, so
    # they are recorded as this exchange's files) and hand the agent
    # their exact paths.
    attachment_paths = persist_uploads(attachments, turn_dir or agent.log_dir)
    attachment_names = [Path(p).name for p in attachment_paths]
    agent_query = trimmed_query + _attachment_note(attachment_paths)

    # Show the user's message immediately
    with st.chat_message("user"):
        st.markdown(trimmed_query)
        _render_attachment_chips(attachment_names)

    # Stream agent response with live tool-call display
    with st.chat_message("assistant"):
        msg_q: queue.Queue = queue.Queue()
        inputs = {"messages": agent_query}

        stream_thread = threading.Thread(
            target=_stream_workflow,
            args=(inputs, cfg, agent, msg_q),
            daemon=True,
        )

        status = st.status("Thinking...", expanded=True)
        with status:
            tool_log = st.empty()
        stream_thread.start()
        event_type, event_data = _poll_and_display(
            msg_q, status, tool_log, stream_thread
        )
        stream_thread.join(timeout=5)

        if event_type == "done":
            status.update(label="Complete", state="complete", expanded=False)
            last_state = event_data
            if last_state is None:
                st.error("Workflow produced no output.")
                return

            # Only keep messages from this query (not prior thread history)
            all_msgs = last_state.get("messages", [])
            new_msgs = all_msgs[prev_msg_count:]
            result = {"messages": new_msgs}

            # Save messages to persistent session store (best-effort)
            try:
                agent._save_messages_to_store(
                    last_state, trimmed_query, thread_id=cfg["configurable"]["thread_id"]
                )
            except Exception:
                pass

            run_artifacts = artifact_utils.collect_new_files(
                agent.log_dir, artifact_snapshot
            )
            artifact_utils.append_manifest_entry(
                agent.log_dir,
                trimmed_query,
                run_artifacts,
                attachments=attachment_names,
            )
            st.session_state.last_run_result = result
            st.session_state.conversation_history.append(
                {
                    "query": trimmed_query,
                    "result": result,
                    "thread_id": thread_id,
                    "log_dir": agent.log_dir,
                    "artifacts": run_artifacts,
                    "attachments": attachment_names,
                }
            )
            _save_exchange_to_store(trimmed_query, result)
            st.session_state.query_input = ""
            st.rerun()

        elif event_type == "interrupt":
            status.update(label="Waiting for input", state="complete", expanded=False)
            cfg_for_resume = dict(cfg)
            st.session_state.pending_interrupts = list(event_data)
            st.session_state.pending_human_question = _pending_summary(event_data)
            st.session_state.review_nonce = st.session_state.get("review_nonce", 0) + 1
            st.session_state.pending_interrupt_config = cfg_for_resume
            st.session_state.pending_interrupt_query = trimmed_query
            st.session_state.pending_interrupt_thread_id = thread_id
            st.session_state.pending_interrupt_prev_msg_count = prev_msg_count
            st.session_state.pending_interrupt_artifact_snapshot = artifact_snapshot
            st.session_state.pending_interrupt_model = st.session_state.get(
                "active_model"
            )
            st.session_state.pending_interrupt_workflow = st.session_state.get(
                "active_workflow"
            )
            st.session_state.pending_interrupt_log_dir = agent.log_dir
            st.session_state.pending_interrupt_turn_dir = turn_dir
            st.session_state.pending_interrupt_attachments = attachment_names
            # Only free-form questions count against the follow-up limit.
            st.session_state.interrupt_count = sum(
                1 for r in event_data if not is_tool_review(r.get("payload"))
            )
            st.session_state.interrupt_exchanges = []
            st.rerun()

        else:  # error
            status.update(label="Error", state="error", expanded=False)
            st.session_state.last_run_error = event_data
            st.error(f"Processing error: {event_data}")


def _handle_human_response(
    answer: str, thread_id: int, attachments: Optional[list] = None
) -> None:
    """Resume the agent workflow with the human's typed reply.

    A plain question receives the text.  Pending Deep Agent action reviews
    treat the text as revision instructions and reject the action(s) with
    it, as the CLI does when instructions are typed at a review prompt.

    Parameters
    ----------
    answer : str
        Human response typed into the chat input.
    thread_id : int
        Current LangGraph thread ID.
    attachments : list, optional
        Uploaded files from the chat input.
    """
    records = st.session_state.get("pending_interrupts") or [
        {"id": "", "payload": {"question": st.session_state.pending_human_question}}
    ]
    try:
        answers = _text_answers(records, answer)
        resume_value = _build_resume_value(records, answers)
    except ValueError as exc:
        # Keep the pause: the user can still decide with the review buttons
        # (or cancel explicitly).
        st.error(str(exc))
        return
    _resume_pending_interrupts(resume_value, answer, thread_id, attachments)


def _resume_pending_interrupts(
    resume_value: Any,
    display_text: str,
    thread_id: int,
    attachments: Optional[list] = None,
) -> None:
    """Resume the paused workflow and stream the continuation.

    Parameters
    ----------
    resume_value : Any
        Value handed to ``Command(resume=...)`` (text, decisions, or a
        mapping keyed by interrupt id).
    display_text : str
        What to show as the user's reply in the transcript.
    thread_id : int
        Current LangGraph thread ID.
    attachments : list, optional
        Uploaded files from the chat input.
    """
    from langgraph.types import Command

    agent = st.session_state.agent
    resume_config = st.session_state.pending_interrupt_config
    original_query = st.session_state.pending_interrupt_query
    current_question = st.session_state.pending_human_question
    interrupt_count = st.session_state.interrupt_count

    if agent is None or resume_config is None:
        st.error("Agent was re-initialized. Please submit your query again.")
        _clear_interrupt_state()
        return
    # Resume inside the same turn directory the interrupted query used.
    resume_dir = st.session_state.get("pending_interrupt_turn_dir") or agent.log_dir
    _set_agent_log_dir(agent, resume_dir)

    MAX_INTERRUPTS = 10

    # Attachments sent with the reply land in the run's turn directory
    # (after the submission-time snapshot, so the manifest records them).
    reply_paths = persist_uploads(attachments, resume_dir)
    reply_names = [Path(p).name for p in reply_paths]
    if reply_names:
        st.session_state.pending_interrupt_attachments = (
            st.session_state.get("pending_interrupt_attachments") or []
        ) + reply_names
    if reply_paths:
        resume_value = _append_attachment_note(resume_value, _attachment_note(reply_paths))

    # Record this exchange
    st.session_state.interrupt_exchanges.append(
        {"question": current_question, "answer": display_text}
    )

    # Show the user's reply immediately
    with st.chat_message("user"):
        st.markdown(display_text)
        _render_attachment_chips(reply_names)

    # Stream resumed agent response
    with st.chat_message("assistant"):
        msg_q: queue.Queue = queue.Queue()
        resume_cmd = Command(resume=resume_value)

        stream_thread = threading.Thread(
            target=_stream_workflow,
            args=(resume_cmd, resume_config, agent, msg_q),
            daemon=True,
        )

        status = st.status("Processing your response...", expanded=True)
        with status:
            tool_log = st.empty()
        stream_thread.start()
        event_type, event_data = _poll_and_display(
            msg_q, status, tool_log, stream_thread
        )
        stream_thread.join(timeout=5)

        if event_type == "done":
            status.update(label="Complete", state="complete", expanded=False)
            result_state = event_data

            if result_state is None:
                st.error("Resume produced no output.")
                _clear_interrupt_state()
                return

            # Only keep messages from this query (not prior thread history)
            prev_msg_count = st.session_state.get("pending_interrupt_prev_msg_count", 0)
            all_msgs = result_state.get("messages", [])
            new_msgs = all_msgs[prev_msg_count:]
            final_result = {"messages": new_msgs}

            run_log_dir = (
                st.session_state.get("pending_interrupt_log_dir") or agent.log_dir
            )
            run_artifacts = artifact_utils.collect_new_files(
                run_log_dir,
                st.session_state.get("pending_interrupt_artifact_snapshot") or {},
            )
            all_attachments = (
                st.session_state.get("pending_interrupt_attachments") or []
            )
            artifact_utils.append_manifest_entry(
                run_log_dir,
                original_query,
                run_artifacts,
                attachments=all_attachments,
            )

            exchanges = list(st.session_state.interrupt_exchanges)
            st.session_state.last_run_result = final_result
            st.session_state.conversation_history.append(
                {
                    "query": original_query,
                    "result": final_result,
                    "thread_id": thread_id,
                    "log_dir": run_log_dir,
                    "interrupt_exchanges": exchanges,
                    "artifacts": run_artifacts,
                    "attachments": all_attachments,
                }
            )
            _save_exchange_to_store(original_query, final_result)
            st.session_state.query_input = ""
            _clear_interrupt_state()
            st.rerun()

        elif event_type == "interrupt":
            status.update(label="Waiting for input", state="complete", expanded=False)
            records = list(event_data)
            # Action reviews are routine for the Deep Agent; only free-form
            # questions count against the follow-up limit (as in the CLI).
            questions = sum(1 for r in records if not is_tool_review(r.get("payload")))
            new_count = interrupt_count + max(questions, 0)
            if new_count > MAX_INTERRUPTS:
                st.error(
                    "Agent exceeded maximum number of follow-up questions. Aborting."
                )
                _clear_interrupt_state()
                return
            st.session_state.pending_interrupts = records
            st.session_state.pending_human_question = _pending_summary(records)
            st.session_state.interrupt_count = new_count
            # Fresh decision widgets for the new set of actions.
            st.session_state.review_nonce = st.session_state.get("review_nonce", 0) + 1
            st.rerun()

        else:  # error
            status.update(label="Error", state="error", expanded=False)
            st.session_state.last_run_error = event_data
            st.error(f"Error during resume: {event_data}")
            _clear_interrupt_state()
