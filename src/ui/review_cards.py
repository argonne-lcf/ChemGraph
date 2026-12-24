"""Deep Agent action-review cards for the Streamlit chat.

The CLI renders each pending tool action (shell command, file write, file
edit, ...) as a panel and asks for approve/reject.  This module gives the
chat the same information as cards with buttons; the previews themselves
come from the Streamlit-free :mod:`ui.review_model`.
"""

from __future__ import annotations

import streamlit as st

from ui.review_model import action_preview, allowed_decisions, review_summary


def render_action_card(action: dict, index: int, total: int) -> None:
    """Render one action request as a bordered card.

    Parameters
    ----------
    action : dict
        Action request from the interrupt payload.
    index : int
        One-based position among the pending actions.
    total : int
        Total number of pending actions.
    """
    info = action_preview(action)
    with st.container(border=True):
        st.markdown(f"**Review action {index} of {total}**")
        # The tool/path identity comes from model-supplied arguments; render
        # it literally (like the CLI's Text line) so backticks or Markdown in
        # a path cannot restyle or inject content into the approval card.
        st.code(info["summary"], language="text")
        for label, text, language in info["blocks"]:
            st.caption(label)
            st.code(text, language=language or "text")
        if info["truncated"]:
            st.caption("Preview shortened.")
        with st.expander("Full arguments", expanded=False):
            st.code(info["arguments"], language="json")


__all__ = [
    "action_preview",
    "allowed_decisions",
    "render_action_card",
    "review_summary",
]
