"""Reusable Streamlit status and disclaimer banners."""

from __future__ import annotations

import streamlit as st

from dashboard.services.data_loader import BENCHMARK_NOTICE


def render_benchmark_banner() -> None:
    """Display the mandatory January 2018 historical benchmark disclaimer."""
    st.warning(BENCHMARK_NOTICE, icon="📅")


def render_missing_data_banner(message: str) -> None:
    """Display an explicit missing operational or local dataset notice."""
    st.warning(message, icon="⚠️")


def render_test_exposure_banner() -> None:
    """Display the Stage 1 historical H2 2017 test exposure caveat."""
    st.info(
        "Holdout disclosure: The 2017-07-01 to 2017-12-31 test split was previously "
        "evaluated in Week 2. It was never used for Stage 1 tuning or model selection "
        "and is presented strictly as a post-selection historical comparison, not an "
        "untouched holdout benchmark.",
        icon="ℹ️",
    )
