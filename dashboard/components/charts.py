"""Reusable Plotly chart builders for the forecasting and inventory dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

_BASE_MARGIN = dict(t=64, b=45, l=50, r=20)


def build_daily_history_chart(
    daily_df: pd.DataFrame,
    title: str = "Historical Daily Total Demand",
) -> go.Figure:
    """Build an interactive daily total demand line chart.

    When ``forecast_origin`` is present (fallback mode across sampled 28-day windows),
    each origin window is plotted as a separate trace so gaps are never bridged.
    """
    if "forecast_origin" in daily_df.columns:
        fig = go.Figure()
        for idx, (origin, grp) in enumerate(daily_df.groupby("forecast_origin", sort=True)):
            fig.add_trace(
                go.Scatter(
                    x=grp["date"],
                    y=grp["sales"],
                    mode="lines+markers",
                    name="Sampled Backtest Actuals" if idx == 0 else f"Actuals ({origin})",
                    legendgroup="sampled_actuals",
                    showlegend=(idx == 0),
                    line=dict(color="#1f77b4", width=2.0),
                    marker=dict(size=4),
                )
            )
        fig.update_layout(
            title=title,
            xaxis_title="Date (Three 28-Day Sampled Windows)",
            yaxis_title="Total Units Sold",
            hovermode="x unified",
            margin=_BASE_MARGIN,
        )
        return fig

    fig = px.line(
        daily_df,
        x="date",
        y="sales",
        title=title,
        labels={"date": "Date", "sales": "Total Units Sold"},
    )
    fig.update_traces(line=dict(color="#1f77b4", width=1.8))
    fig.update_layout(hovermode="x unified", margin=_BASE_MARGIN)
    return fig


def build_monthly_history_chart(monthly_df: pd.DataFrame) -> go.Figure:
    """Build an interactive monthly demand trend chart."""
    fig = px.line(
        monthly_df,
        x="year_month",
        y="sales",
        markers=True,
        title="Historical Monthly Total Demand",
        labels={"year_month": "Month", "sales": "Total Units Sold"},
    )
    fig.update_traces(line=dict(color="#2ca02c", width=2.2))
    fig.update_layout(hovermode="x unified", margin=dict(t=64, b=60, l=50, r=20))
    return fig


def build_backtest_actual_vs_predicted_chart(
    daily_bt_df: pd.DataFrame,
    title: str = "H1 2017 Backtest: Actual vs. Predicted",
) -> go.Figure:
    """Plot actual vs predicted sales per origin without bridging gaps between windows."""
    fig = go.Figure()
    for idx, (origin, grp) in enumerate(daily_bt_df.groupby("forecast_origin", sort=True)):
        fig.add_trace(
            go.Scatter(
                x=grp["date"],
                y=grp["actual_sales"],
                mode="lines+markers",
                name="Actual Sales" if idx == 0 else f"Actual ({origin})",
                legendgroup="actual",
                showlegend=(idx == 0),
                line=dict(color="#1f77b4", width=2),
                marker=dict(size=4),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=grp["date"],
                y=grp["predicted_sales"],
                mode="lines+markers",
                name="Recursive Forecast" if idx == 0 else f"Forecast ({origin})",
                legendgroup="predicted",
                showlegend=(idx == 0),
                line=dict(color="#d62728", width=2, dash="dash"),
                marker=dict(size=4),
            )
        )
    fig.update_layout(
        title=title,
        xaxis_title="Date (Three 28-Day Origin Windows)",
        yaxis_title="Units",
        hovermode="x unified",
        margin=_BASE_MARGIN,
    )
    return fig


def build_benchmark_forecast_chart(
    daily_future_df: pd.DataFrame,
    y_col: str = "predicted_sales",
    title: str = "Benchmark Forecast (Jan 1–28, 2018)",
) -> go.Figure:
    """Plot the January 1–28, 2018 historical benchmark forecast curve."""
    fig = px.line(
        daily_future_df,
        x="date",
        y=y_col,
        markers=True,
        title=title,
        labels={"date": "Forecast Date (2018 Benchmark)", y_col: "Predicted Units"},
    )
    fig.update_traces(line=dict(color="#ff7f0e", width=2.4))
    fig.update_layout(hovermode="x unified", margin=_BASE_MARGIN)
    return fig


def build_sku_trajectory_chart(
    history_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    store_id: int,
    item_id: int,
    horizon_days: int,
    history_source: str = "local_full_history",
) -> go.Figure:
    """Plot historical sales alongside the selected 7/14/28-day benchmark forecast.

    In fallback mode (``forecast_origin`` present), plots each 28-day backtest origin
    window separately so gaps between windows are never bridged by a line.
    """
    fig = go.Figure()
    is_fallback = (
        history_source == "backtest_actuals_fallback"
        or "forecast_origin" in history_df.columns
    )
    if not history_df.empty:
        if is_fallback and "forecast_origin" in history_df.columns:
            for idx, (origin, grp) in enumerate(
                history_df.groupby("forecast_origin", sort=True)
            ):
                fig.add_trace(
                    go.Scatter(
                        x=grp["date"],
                        y=grp["sales"],
                        mode="lines+markers",
                        name="Sampled Backtest Actuals (H1 2017)"
                        if idx == 0
                        else f"Sampled Actuals ({origin})",
                        legendgroup="sampled_actuals",
                        showlegend=(idx == 0),
                        line=dict(color="#1f77b4", width=1.8),
                        marker=dict(size=4),
                    )
                )
        else:
            fig.add_trace(
                go.Scatter(
                    x=history_df["date"],
                    y=history_df["sales"],
                    mode="lines",
                    name="Historical Actual Sales",
                    line=dict(color="#1f77b4", width=1.8),
                )
            )

    fig.add_trace(
        go.Scatter(
            x=forecast_df["date"],
            y=forecast_df["predicted_sales"],
            mode="lines+markers",
            name=f"{horizon_days}-Day Forecast (Jan 2018)",
            line=dict(color="#ff7f0e", width=2.4),
            marker=dict(size=5),
        )
    )
    title_prefix = (
        "Sampled Backtest Actuals & "
        if is_fallback
        else "History & "
    )
    fig.update_layout(
        title=f"Store {store_id} / Item {item_id}: {title_prefix}{horizon_days}-Day Forecast",
        xaxis_title="Date",
        yaxis_title="Units",
        hovermode="x unified",
        margin=_BASE_MARGIN,
    )
    return fig


def build_model_comparison_bar_chart(
    df: pd.DataFrame,
    metric_col: str,
    title: str,
    y_label: str,
) -> go.Figure:
    """Build a bar chart comparing candidate models within a single evaluation regime."""
    ordered = df.sort_values(metric_col, ascending=True)
    y_max = float(ordered[metric_col].max()) if not ordered.empty else 1.0
    fig = px.bar(
        ordered,
        x="model",
        y=metric_col,
        color="model",
        text=ordered[metric_col].map(lambda v: f"{v:.3f}"),
        title=title,
        labels={"model": "Model", metric_col: y_label},
    )
    fig.update_traces(textposition="outside")
    fig.update_yaxes(range=[0, y_max * 1.18])
    fig.update_layout(showlegend=False, margin=_BASE_MARGIN)
    return fig


def build_store_item_heatmap(store_item_df: pd.DataFrame) -> go.Figure:
    """Build an interactive 10 x 50 Store vs Item MAE heatmap."""
    pivot_df = store_item_df.pivot(index="store", columns="item", values="mae")
    fig = px.imshow(
        pivot_df,
        labels=dict(x="Item ID", y="Store ID", color="MAE (Units)"),
        title="Store × Item Backtest MAE Heatmap (500 Pairs)",
        color_continuous_scale="YlOrRd",
        aspect="auto",
    )
    fig.update_layout(margin=_BASE_MARGIN)
    return fig


def build_inventory_risk_chart(recommendations_df: pd.DataFrame) -> go.Figure:
    """Plot top suggested order quantities or inventory position vs reorder point."""
    at_risk = recommendations_df[
        recommendations_df["suggested_order_quantity"] > 0
    ].sort_values("suggested_order_quantity", ascending=False).head(20)

    if at_risk.empty:
        fig = px.scatter(
            recommendations_df,
            x="reorder_point",
            y="inventory_position",
            hover_data=["store", "item", "suggested_order_quantity"],
            title="Inventory Position vs. Reorder Point (All Covered)",
            labels={"reorder_point": "Reorder Point (Units)", "inventory_position": "Inventory Position (Units)"},
        )
        fig.update_layout(margin=_BASE_MARGIN)
        return fig

    plot_df = at_risk.assign(
        sku=lambda d: "S" + d["store"].astype(str) + "-I" + d["item"].astype(str)
    )
    fig = px.bar(
        plot_df,
        x="sku",
        y="suggested_order_quantity",
        hover_data=["store", "item", "inventory_position", "reorder_point", "safety_stock"],
        title="Top 20 At-Risk SKUs by Suggested Order Qty",
        labels={"sku": "Store-Item", "suggested_order_quantity": "Suggested Order Qty (Units)"},
    )
    fig.update_traces(marker_color="#d62728")
    fig.update_layout(margin=dict(t=64, b=60, l=50, r=20))
    return fig
