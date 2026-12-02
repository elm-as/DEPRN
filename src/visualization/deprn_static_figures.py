"""300 DPI static Matplotlib figures for DEPRN deposit betas, 2023 runoff, and NMD / EVE treatment."""

from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.core.deprn_config import PlotThemeConfig
from src.core.deprn_contracts import DeprnVisualizationPayload

FIGURE_FILES: tuple[str, ...] = (
    "deprn_deposit_beta_cycle.png",
    "deprn_runoff_2023.png",
    "deprn_nmd_core_eve.png",
)


def _style_axis(ax: plt.Axes, theme: PlotThemeConfig) -> None:
    """Apply clean ALM report styling."""
    ax.set_facecolor(theme.surface_bg)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45, color="#CBD5E1")


def _save(fig: plt.Figure, theme: PlotThemeConfig, out_path: Path) -> None:
    """Tight-layout, save at report DPI, and release memory."""
    fig.tight_layout()
    fig.savefig(out_path, dpi=theme.dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_beta_cycle(payload: DeprnVisualizationPayload, theme: PlotThemeConfig, out_path: Path) -> None:
    """Rates timeline, cross-section of bank betas, and drivers of the beta."""
    industry = payload.panel.industry_df.dropna(subset=["industry_deposit_cost_pct"])
    national = payload.panel.national_rates_df
    betas = payload.evaluation.betas
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), facecolor=theme.page_bg)
    axes[0].plot(industry.index, industry["fed_funds_pct"], color=theme.crimson, linewidth=2.2, label="Fed funds (quarter avg)")
    axes[0].plot(industry.index, industry["industry_deposit_cost_pct"], color=theme.navy, linewidth=2.2, label="Industry cost of deposits (FDIC)")
    axes[0].plot(national.index, national["NDR12MCD"], color=theme.amber, linewidth=1.4, label="National 12m CD rate")
    axes[0].plot(national.index, national["SNDR"], color=theme.teal, linewidth=1.4, label="National savings rate")
    axes[0].set_ylabel("Percent")
    axes[0].set_title("Fed Funds vs Deposit Rates (2020-2025)", fontweight="bold", color=theme.navy)
    axes[0].legend(frameon=False, fontsize=7.5)
    axes[1].hist(betas.bank_betas_df["deposit_beta"], bins=60, color=theme.navy, alpha=0.85)
    axes[1].axvline(betas.bank_median_beta, color=theme.amber, linestyle="--", label=f"Bank median {betas.bank_median_beta:.2f}")
    axes[1].axvline(betas.industry_cycle_beta, color=theme.crimson, linestyle="--", label=f"Industry (deposit-weighted) {betas.industry_cycle_beta:.2f}")
    axes[1].set_xlabel("Cumulative deposit beta 2021Q4 -> 2024Q2")
    axes[1].set_title(f"Cycle Betas of {len(betas.bank_betas_df):,} US Banks", fontweight="bold", color=theme.navy)
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    coef = betas.driver_coefficients_df
    colors = [theme.crimson if c > 0 else theme.teal for c in coef["coefficient"]]
    axes[2].barh(coef["driver"], coef["coefficient"], xerr=1.96 * coef["std_error"], color=colors)
    axes[2].axvline(0, color=theme.slate, linewidth=0.8)
    axes[2].set_title(f"Beta Drivers at Cycle Start (WLS, R² = {betas.driver_r_squared:.2f})", fontweight="bold", color=theme.navy)
    for ax in axes:
        _style_axis(ax, theme)
    _save(fig, theme, out_path)


def _plot_runoff(payload: DeprnVisualizationPayload, theme: PlotThemeConfig, out_path: Path) -> None:
    """Weekly H.8 deposits around March 2023, runoff incidence by uninsured quintile, and OOT early-warning skill."""
    weekly = payload.panel.weekly_h8_df.loc["2022-06-01":"2023-12-31"]
    base = weekly.loc[:"2023-03-01"].iloc[-1]
    runoff = payload.evaluation.runoff
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), facecolor=theme.page_bg)
    axes[0].plot(weekly.index, 100 * weekly["large_bank_deposits_bn"] / base["large_bank_deposits_bn"], color=theme.navy, linewidth=2, label="Large domestic banks")
    axes[0].plot(weekly.index, 100 * weekly["small_bank_deposits_bn"] / base["small_bank_deposits_bn"], color=theme.crimson, linewidth=2, label="Small domestic banks")
    axes[0].axvline(pd.Timestamp("2023-03-10"), color=theme.amber, linestyle="--", label="SVB failure (10 Mar 2023)")
    axes[0].set_ylabel("Deposits, 1 Mar 2023 = 100")
    axes[0].set_title("Fed H.8 Weekly Deposits by Bank Size", fontweight="bold", color=theme.navy)
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    profile = runoff.quintile_profile_df
    axes[1].bar(profile["quintile"].astype(str), profile["runoff_incidence_pct"], color=theme.crimson, width=0.6)
    for idx, row in profile.iterrows():
        axes[1].text(idx, row["runoff_incidence_pct"] + 0.3, f"{row['runoff_incidence_pct']:.1f}%\n({row['uninsured_share_median_pct']:.0f}% unins.)", ha="center", fontsize=7.5)
    axes[1].set_ylabel("Banks losing > 5% of deposits in 2023Q1 (%)")
    axes[1].set_title("2023Q1 Runoff by Uninsured-Share Quintile", fontweight="bold", color=theme.navy)
    rows = runoff.metric_rows
    x_pos = np.arange(len(rows))
    axes[2].bar(x_pos - 0.2, [r.oot_roc_auc for r in rows], width=0.4, color=theme.navy, label="OOT ROC-AUC")
    axes[2].bar(x_pos + 0.2, [r.top_decile_capture_pct / 100 for r in rows], width=0.4, color=theme.teal, label="Top-decile capture (share)")
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels([textwrap.fill(r.model_name, 16) for r in rows], fontsize=8)
    axes[2].set_title(f"Next-Quarter Runoff EWS (OOT, {runoff.n_test:,} bank-quarters)", fontweight="bold", color=theme.navy)
    axes[2].set_ylim(0, 0.85)
    axes[2].legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    for ax in axes:
        _style_axis(ax, theme)
    _save(fig, theme, out_path)


def _plot_nmd_eve(payload: DeprnVisualizationPayload, theme: PlotThemeConfig, out_path: Path) -> None:
    """Core share, beta, and +200 bps EVE gain of non-maturity deposits per funding segment."""
    rows = payload.evaluation.nmd_rows
    labels = [textwrap.fill(r.segment, 18) for r in rows]
    x_pos = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9), facecolor=theme.page_bg)
    axes[0].bar(x_pos - 0.27, [r.core_share_pct for r in rows], width=0.27, color=theme.navy, label="Core share (%)")
    axes[0].bar(x_pos, [r.stress_runoff_pct for r in rows], width=0.27, color=theme.crimson, label="Stressed 4Q runoff, 99th pct (%)")
    axes[0].bar(x_pos + 0.27, [100 * r.median_beta for r in rows], width=0.27, color=theme.amber, label="Median cycle beta (x100)")
    axes[0].set_title("Behavioural NMD Parameters by Segment", fontweight="bold", color=theme.navy)
    axes[0].legend(frameon=False, fontsize=8)
    gains = [r.eve_gain_bn for r in rows]
    axes[1].bar(x_pos, gains, color=theme.teal, width=0.55)
    for idx, gain in enumerate(gains):
        axes[1].text(idx, gain * 1.02, f"${gain:,.0f}B", ha="center", fontweight="bold", color=theme.navy)
    axes[1].set_title(f"EVE Gain on NMD Liabilities, +{payload.evaluation.eve_shock_bps} bps", fontweight="bold", color=theme.navy)
    axes[1].set_ylabel("USD billions (contractual overnight view: 0)")
    for ax in axes:
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, fontsize=8.5)
        _style_axis(ax, theme)
    _save(fig, theme, out_path)


def render_deprn_figures(payload: DeprnVisualizationPayload, theme: PlotThemeConfig, images_dir: Path) -> tuple[Path, ...]:
    """Render all three static DEPRN figures and return their paths."""
    images_dir.mkdir(parents=True, exist_ok=True)
    plotters = (_plot_beta_cycle, _plot_runoff, _plot_nmd_eve)
    paths = tuple(images_dir / name for name in FIGURE_FILES)
    for plotter, path in zip(plotters, paths):
        plotter(payload, theme, path)
    return paths
