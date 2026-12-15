"""Page 3: Inventory Risk & Replenishment Calculator."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.components.banners import (  # noqa: E402
    render_benchmark_banner,
    render_missing_data_banner,
)
from dashboard.components.charts import build_inventory_risk_chart  # noqa: E402
from dashboard.components.kpi_cards import render_kpi_row  # noqa: E402
from dashboard.services.data_loader import (  # noqa: E402
    cached_future_forecasts,
    cached_historical_demand_stats,
    cached_historical_sales,
    cached_replenishment_template,
)
from dashboard.services.inventory_service import (  # noqa: E402
    evaluate_uploaded_inventory,
    inspect_template_status,
)


def main() -> None:
    st.set_page_config(page_title="Inventory Risk", page_icon="📦", layout="wide")
    st.title("3. Inventory Risk & Replenishment")
    render_benchmark_banner()

    template_df = cached_replenishment_template()
    history_df, history_msg = cached_historical_sales()
    demand_stats_df, stats_error = cached_historical_demand_stats()
    future_df = cached_future_forecasts()
    template_status = inspect_template_status(template_df)

    st.markdown(
        "Replenishment calculations reuse `src.inventory.replenishment` formulas "
        "(`D_LT`, sample `sigma_d` up to `2017-12-31`, `SS = Z * sigma_d * sqrt(L)`, "
        "`ROP = D_LT + SS`, `IP = on_hand + on_order - backorders`, `Q = max(0, ceil(ROP - IP))`)."
    )

    if history_df is None:
        if demand_stats_df is not None:
            st.info(
                "Local `data/processed/sales_cleaned.csv` is absent; daily demand variability "
                "(`sigma_d`, `ddof=1`, `2013-01-01..2017-12-31`) will use the committed fallback "
                "report `reports/historical_demand_stats.csv` (500 series, 1,826 days each)."
            )
        else:
            render_missing_data_banner(
                f"{history_msg} Additionally, fallback variability table failed validation: {stats_error}"
            )

    st.subheader("1. Operational Input Template")
    st.write(
        f"Committed blank template: **{template_status['row_count']}** rows "
        f"(`{template_status['unique_pairs']}` unique store-item pairs, snapshot date "
        f"`{', '.join(template_status['snapshot_dates'])}`)."
    )
    st.download_button(
        label="Download Blank Template (500 Rows)",
        data=template_df.to_csv(index=False).encode("utf-8"),
        file_name="replenishment_inputs_template.csv",
        mime="text/csv",
    )

    st.subheader("2. Upload Completed Real Operational Inputs")
    uploaded_file = st.file_uploader(
        "Upload completed CSV (500 rows with real on_hand, on_order, backorders, lead_time_days 1–28, service_level 0.50–1.00)",
        type=["csv"],
    )

    if uploaded_file is None:
        render_missing_data_banner(
            "Operational inventory inputs are unavailable in the Kaggle dataset (`on_hand`, "
            "`on_order`, `backorders`, `lead_time_days`, `service_level` are blank in the "
            "template). No replenishment recommendations can be generated until a completed "
            "operational CSV is uploaded above."
        )
        return

    try:
        uploaded_df = pd.read_csv(uploaded_file, keep_default_na=False)
    except Exception as exc:
        st.error(f"Unable to parse uploaded CSV: {exc}")
        return

    result = evaluate_uploaded_inventory(
        uploaded_df=uploaded_df,
        history_df=history_df,
        future_df=future_df,
        demand_stats_df=demand_stats_df,
        require_all_series=True,
    )

    if result["status"] != "ok":
        render_missing_data_banner(f"Replenishment halted — {result['error']}")
        return

    summary = result["summary"]
    recs_df = result["recommendations"]
    at_risk_df = result["at_risk"]

    source_note = (
        "full local historical sales (`data/processed/sales_cleaned.csv`)"
        if result["variability_source"] == "local_full_history"
        else "committed historical stats fallback (`reports/historical_demand_stats.csv`)"
    )
    st.success(f"Validated all {summary['total_skus']} store-item combinations using {source_note}.")

    render_kpi_row(
        [
            ("Total SKUs", f"{summary['total_skus']:,}", "Validated store-item combinations"),
            ("At-Risk SKUs (Q > 0)", f"{summary['at_risk_skus']:,}", "Inventory position below ROP"),
            ("Covered SKUs", f"{summary['covered_skus']:,}", "Inventory position >= ROP"),
            ("Total Suggested Units", f"{summary['total_suggested_units']:,}", "Sum of Q across all SKUs"),
            ("Total Lead-Time Demand", f"{summary['total_lead_time_demand']:,.1f}", "Sum of D_LT across SKUs"),
        ]
    )

    st.plotly_chart(build_inventory_risk_chart(recs_df), width="stretch")

    st.subheader("At-Risk Store-Item Combinations (Suggested Order Quantity > 0)")
    if at_risk_df.empty:
        st.info("All 500 store-item combinations currently cover their reorder points (Q = 0).")
    else:
        st.dataframe(at_risk_df, width="stretch", hide_index=True)

    st.subheader("Complete Replenishment Output")
    st.download_button(
        label="Download Replenishment Recommendations CSV",
        data=recs_df.to_csv(index=False).encode("utf-8"),
        file_name="replenishment_recommendations.csv",
        mime="text/csv",
    )
    st.dataframe(recs_df, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
