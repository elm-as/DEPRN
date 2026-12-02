"""Standalone HTML5 Plotly deposit-behaviour dashboard for DEPRN."""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.core.deprn_config import PlotThemeConfig
from src.core.deprn_contracts import DeprnVisualizationPayload


def generate_deprn_dashboard(payload: DeprnVisualizationPayload, theme: PlotThemeConfig, output_path: Path) -> Path:
    """Build a self-contained dashboard: bank beta vs uninsured share map and industry cost timeline."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    betas = payload.evaluation.betas.bank_betas_df
    industry = payload.panel.industry_df.dropna(subset=["industry_deposit_cost_pct"])
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Bank cycle beta vs uninsured share (bubble = deposits)", "Industry deposit cost vs Fed funds"),
    )
    fig.add_trace(
        go.Scatter(
            x=100 * betas["uninsured_share"],
            y=betas["deposit_beta"],
            text=betas["NAME"],
            mode="markers",
            name="Banks",
            marker={"size": (betas["DEP"] / betas["DEP"].max()) ** 0.35 * 40 + 3, "color": theme.navy, "opacity": 0.5},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(go.Scatter(x=industry.index, y=industry["fed_funds_pct"], name="Fed funds", line={"color": theme.crimson}), row=1, col=2)
    fig.add_trace(
        go.Scatter(x=industry.index, y=industry["industry_deposit_cost_pct"], name="Cost of deposits", line={"color": theme.navy}),
        row=1,
        col=2,
    )
    fig.update_xaxes(title_text="Uninsured deposits (% of deposits, 2021Q4)", row=1, col=1)
    fig.update_yaxes(title_text="Deposit beta 2021Q4 -> 2024Q2", row=1, col=1)
    fig.update_layout(
        title="DEPRN: US Deposit Betas, Runoff & Non-Maturity Deposit Behaviour (FDIC Call Reports)",
        paper_bgcolor=theme.page_bg,
        plot_bgcolor=theme.surface_bg,
        height=600,
        font={"family": "Inter, Segoe UI, sans-serif", "color": theme.navy},
    )
    fig.write_html(output_path, include_plotlyjs="cdn")
    return output_path
