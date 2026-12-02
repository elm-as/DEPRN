"""Hiking-cycle deposit betas: bank-level cumulative betas, their drivers, industry distributed lags, and national rates."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.core.deprn_config import DeprnModelConfig
from src.core.deprn_contracts import DepositBetaReport, DepositPanelBundle, DeprnDataError

BETA_DRIVERS: tuple[str, ...] = (
    "uninsured_share",
    "demand_share",
    "mmda_share",
    "time_share",
    "securities_to_assets",
    "log_assets",
)
BETA_CLIP = (-0.25, 1.50)


def compute_bank_cycle_betas(bank_quarters: pd.DataFrame, model: DeprnModelConfig) -> pd.DataFrame:
    """Cumulative deposit beta per bank: change in deposit cost / change in Fed funds over the cycle.

    Funding-mix characteristics are taken at the cycle start so the drivers are pre-determined.
    Betas are clipped to [-0.25, 1.50] because a handful of de novo or merging banks produce
    cost jumps unrelated to pricing.
    """
    start = bank_quarters[bank_quarters["REPDTE"] == pd.Timestamp(model.cycle_start_quarter)].set_index("CERT")
    peak = bank_quarters[bank_quarters["REPDTE"] == pd.Timestamp(model.cycle_peak_quarter)].set_index("CERT")
    if start.empty or peak.empty:
        raise DeprnDataError("Cycle start or peak quarter missing from the FDIC panel.")
    ff_change = float(peak["fed_funds_pct"].iloc[0] - start["fed_funds_pct"].iloc[0])
    joined = start[["NAME", "DEP", "deposit_cost_pct", *BETA_DRIVERS]].join(
        peak[["deposit_cost_pct", "DEP"]].rename(columns={"deposit_cost_pct": "peak_cost_pct", "DEP": "peak_dep"}), how="inner"
    )
    joined["deposit_beta"] = ((joined["peak_cost_pct"] - joined["deposit_cost_pct"]) / ff_change).clip(*BETA_CLIP)
    joined["cycle_deposit_growth_pct"] = 100 * (joined["peak_dep"] / joined["DEP"] - 1)
    return joined.dropna(subset=["deposit_beta", *BETA_DRIVERS]).reset_index()


def fit_beta_drivers(bank_betas: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Deposit-weighted OLS of bank beta on pre-cycle funding mix, with HC1 robust standard errors."""
    x = sm.add_constant(bank_betas[list(BETA_DRIVERS)])
    fitted = sm.WLS(bank_betas["deposit_beta"], x, weights=np.sqrt(bank_betas["DEP"])).fit(cov_type="HC1")
    table = pd.DataFrame(
        {"coefficient": fitted.params, "std_error": fitted.bse, "p_value": fitted.pvalues}
    ).drop(index="const")
    return table.reset_index().rename(columns={"index": "driver"}), float(fitted.rsquared)


def fit_industry_distributed_lag(industry: pd.DataFrame, n_lags: int) -> tuple[float, ...]:
    """Cumulative pass-through after 0..n_lags quarters from OLS of d(deposit cost) on lagged d(Fed funds)."""
    frame = pd.DataFrame(
        {"d_cost": industry["industry_deposit_cost_pct"].diff(), "d_ff": industry["fed_funds_pct"].diff()}
    )
    for lag in range(1, n_lags + 1):
        frame[f"d_ff_lag{lag}"] = frame["d_ff"].shift(lag)
    frame = frame.dropna()
    regressors = ["d_ff"] + [f"d_ff_lag{lag}" for lag in range(1, n_lags + 1)]
    fitted = sm.OLS(frame["d_cost"], sm.add_constant(frame[regressors])).fit()
    return tuple(float(v) for v in np.cumsum(fitted.params[regressors].to_numpy()))


def _national_rate_beta(national: pd.DataFrame, column: str, model: DeprnModelConfig) -> float:
    """Cycle beta of an FDIC national posted rate against monthly Fed funds."""
    start = national.loc[: model.cycle_start_quarter].iloc[-1]
    peak = national.loc[: model.cycle_peak_quarter].iloc[-1]
    return float((peak[column] - start[column]) / (peak["FEDFUNDS"] - start["FEDFUNDS"]))


def build_deposit_beta_report(panel: DepositPanelBundle, model: DeprnModelConfig) -> DepositBetaReport:
    """Estimate every deposit-beta view of the 2022-2024 hiking cycle."""
    bank_betas = compute_bank_cycle_betas(panel.bank_quarters_df, model)
    drivers, r_squared = fit_beta_drivers(bank_betas)
    industry = panel.industry_df
    start, peak = pd.Timestamp(model.cycle_start_quarter), pd.Timestamp(model.cycle_peak_quarter)
    ff_change = float(industry.loc[peak, "fed_funds_pct"] - industry.loc[start, "fed_funds_pct"])
    cost_change = float(industry.loc[peak, "industry_deposit_cost_pct"] - industry.loc[start, "industry_deposit_cost_pct"])
    return DepositBetaReport(
        bank_betas_df=bank_betas,
        driver_coefficients_df=drivers,
        driver_r_squared=round(r_squared, 4),
        industry_cycle_beta=round(cost_change / ff_change, 4),
        bank_median_beta=round(float(bank_betas["deposit_beta"].median()), 4),
        lag_cumulative_betas=tuple(round(v, 4) for v in fit_industry_distributed_lag(industry, model.distributed_lags)),
        national_savings_beta=round(_national_rate_beta(panel.national_rates_df, "SNDR", model), 4),
        national_cd12m_beta=round(_national_rate_beta(panel.national_rates_df, "NDR12MCD", model), 4),
        fed_funds_change_pct=round(ff_change, 3),
    )
