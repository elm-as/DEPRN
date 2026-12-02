"""Immutable domain contracts and custom exception for DEPRN."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


class DeprnDataError(ValueError):
    """Raised when FDIC or FRED data cannot be fetched or fails schema checks."""


@dataclass(frozen=True)
class DepositSourceBundle:
    """Raw FDIC bank-quarter Call Report deposit panel and FRED rate / H.8 deposit series."""

    fdic_panel_df: pd.DataFrame
    fred_df: pd.DataFrame


@dataclass(frozen=True)
class DepositPanelBundle:
    """Bank-quarter features, industry aggregates, weekly H.8 deposits, and national deposit rates."""

    bank_quarters_df: pd.DataFrame
    industry_df: pd.DataFrame
    weekly_h8_df: pd.DataFrame
    national_rates_df: pd.DataFrame
    n_banks: int


@dataclass(frozen=True)
class DepositBetaReport:
    """Hiking-cycle deposit betas at bank, industry, and national-rate level, with their cross-sectional drivers."""

    bank_betas_df: pd.DataFrame
    driver_coefficients_df: pd.DataFrame
    driver_r_squared: float
    industry_cycle_beta: float
    bank_median_beta: float
    lag_cumulative_betas: tuple[float, ...]
    national_savings_beta: float
    national_cd12m_beta: float
    fed_funds_change_pct: float


@dataclass(frozen=True)
class RunoffMetricRow:
    """Out-of-time performance of one next-quarter deposit-runoff classifier."""

    model_name: str
    oot_roc_auc: float
    oot_pr_auc: float
    top_decile_capture_pct: float
    base_rate_pct: float


@dataclass(frozen=True)
class RunoffReport:
    """Out-of-time runoff early warning and the 2023Q1 runoff profile by uninsured-share quintile."""

    metric_rows: tuple[RunoffMetricRow, ...]
    n_train: int
    n_test: int
    quintile_profile_df: pd.DataFrame
    test_scores_df: pd.DataFrame
    logistic_coefficients_df: pd.DataFrame


@dataclass(frozen=True)
class NmdSegmentRow:
    """Basel IRRBB behavioural treatment of non-maturity deposits for one funding segment."""

    segment: str
    basel_category: str
    n_banks: int
    deposits_bn: float
    median_beta: float
    stress_runoff_pct: float
    core_share_pct: float
    behavioural_maturity_years: float
    eve_gain_bn: float


@dataclass(frozen=True)
class DeprnEvaluationReport:
    """Aggregated deposit-beta, runoff, and NMD / EVE evidence."""

    betas: DepositBetaReport
    runoff: RunoffReport
    nmd_rows: tuple[NmdSegmentRow, ...]
    total_eve_gain_bn: float
    eve_shock_bps: int


@dataclass(frozen=True)
class DeprnVisualizationPayload:
    """Read-only bundle consumed by static PNG figures and the Plotly dashboard."""

    panel: DepositPanelBundle
    evaluation: DeprnEvaluationReport
