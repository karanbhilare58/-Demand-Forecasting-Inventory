"""Reusable KPI card row components for Streamlit pages."""

from __future__ import annotations

from typing import Sequence

import streamlit as st


def render_kpi_row(
    items: Sequence[tuple[str, str, str | None]],
    max_cols_per_row: int | None = None,
) -> None:
    """Render ``st.metric`` KPI cards wrapped into rows to prevent label truncation.

    Args:
        items: Sequence of ``(label, value, help_text)`` tuples.
        max_cols_per_row: Optional max columns per row; defaults to 2 for 4 items,
            otherwise 3.
    """
    if not items:
        return
    step = (2 if len(items) == 4 else 3) if max_cols_per_row is None else max(1, int(max_cols_per_row))
    for start in range(0, len(items), step):
        row_items = items[start : start + step]
        cols = st.columns(len(row_items))
        for col, (label, value, help_text) in zip(cols, row_items):
            with col:
                st.metric(label=label, value=value, help=help_text)
