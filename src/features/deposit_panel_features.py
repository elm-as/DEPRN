"""Bank-quarter deposit cost, growth, and funding-mix features plus industry aggregates and quarterly Fed funds."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.deprn_config import DeprnModelConfig
from src.core.deprn_contracts import DepositPanelBundle, DepositSourceBundle, DeprnDataError

MIX_COLUMNS: dict[str, str] = {
    "DDT": "demand_share",
    "NTRSMMDA": "mmda_share",
    "NTRSOTH": "savings_share",
    "NTRTIME": "time_share",
    "DEPUNINS": "uninsured_share",
}


def compute_quarterly_interest_expense(ytd_expense: pd.Series, quarter_dates: pd.Series, bank_ids: pd.Series) -> pd.Series:
    """De-cumulate year-to-date Call Report interest expense into single-quarter expense.

    Q1 values are already one quarter; later quarters subtract the previous quarter of the same
    bank and year. A missing previous quarter leaves NaN instead of silently using a YTD amount.
    """
    frame = pd.DataFrame({"ytd": ytd_expense.to_numpy(), "date": quarter_dates.to_numpy(), "bank": bank_ids.to_numpy()})
    previous = frame.groupby("bank")["ytd"].shift(1)
    prev_date = frame.groupby("bank")["date"].shift(1)
    is_first_quarter = frame["date"].dt.quarter == 1
    consecutive = (frame["date"] - prev_date).dt.days.between(80, 100)
    quarterly = np.where(is_first_quarter, frame["ytd"], np.where(consecutive, frame["ytd"] - previous, np.nan))
    return pd.Series(quarterly, index=ytd_expense.index)


def build_bank_quarter_features(panel: pd.DataFrame, model: DeprnModelConfig) -> pd.DataFrame:
    """Annualized deposit cost, quarter-on-quarter deposit growth, and funding-mix shares per bank-quarter."""
    df = panel.sort_values(["CERT", "REPDTE"]).reset_index(drop=True)
    prev_dep = df.groupby("CERT")["DEP"].shift(1)
    prev_date = df.groupby("CERT")["REPDTE"].shift(1)
    consecutive = (df["REPDTE"] - prev_date).dt.days.between(80, 100)
    q_expense = compute_quarterly_interest_expense(df["EDEP"], df["REPDTE"], df["CERT"])
    avg_dep = (df["DEP"] + prev_dep) / 2.0
    df["deposit_cost_pct"] = np.where(consecutive & (avg_dep > 0), 400.0 * q_expense / avg_dep, np.nan)
    df["deposit_growth_pct"] = np.where(consecutive & (prev_dep > 0), 100.0 * (df["DEP"] / prev_dep - 1.0), np.nan)
    for source, name in MIX_COLUMNS.items():
        df[name] = df[source] / df["DEP"].replace(0, np.nan)
    df["securities_to_assets"] = df["SC"] / df["ASSET"].replace(0, np.nan)
    df["equity_to_assets"] = df["EQ"] / df["ASSET"].replace(0, np.nan)
    df["log_assets"] = np.log(df["ASSET"].clip(lower=1))
    return df


def build_fed_funds_quarterly(fred: pd.DataFrame) -> pd.Series:
    """Quarter-average effective Fed funds rate (percent), indexed by quarter-end date."""
    series = fred.set_index("date")["FEDFUNDS"].dropna()
    return series.resample("QE").mean().rename("fed_funds_pct")


def build_industry_aggregates(bank_quarters: pd.DataFrame, fed_funds: pd.Series) -> pd.DataFrame:
    """Deposit-weighted industry deposit cost and growth per quarter, joined with Fed funds."""
    valid = bank_quarters.dropna(subset=["deposit_cost_pct"])
    grouped = valid.assign(cost_x_dep=valid["deposit_cost_pct"] * valid["DEP"]).groupby("REPDTE")
    industry = pd.DataFrame(
        {
            "total_deposits_tn": bank_quarters.groupby("REPDTE")["DEP"].sum() / 1e9,
            "industry_deposit_cost_pct": grouped["cost_x_dep"].sum() / grouped["DEP"].sum(),
            "n_banks": bank_quarters.groupby("REPDTE")["CERT"].nunique(),
        }
    )
    industry["deposit_growth_pct"] = 100 * industry["total_deposits_tn"].pct_change()
    return industry.join(fed_funds, how="left")


def build_deposit_panel_bundle(sources: DepositSourceBundle, model: DeprnModelConfig) -> DepositPanelBundle:
    """Assemble bank-quarter features, industry aggregates, and weekly H.8 deposits by bank size."""
    bank_quarters = build_bank_quarter_features(sources.fdic_panel_df, model)
    bank_quarters = bank_quarters[bank_quarters["DEP"] >= model.min_deposits_thousand].reset_index(drop=True)
    if bank_quarters.empty:
        raise DeprnDataError("No bank-quarters left after the minimum-deposit filter.")
    fed_funds = build_fed_funds_quarterly(sources.fred_df)
    weekly = sources.fred_df.set_index("date")[["DPSLCBW027SBOG", "DPSSCBW027SBOG"]].dropna()
    weekly.columns = ["large_bank_deposits_bn", "small_bank_deposits_bn"]
    national = sources.fred_df.set_index("date")[["SNDR", "NDR12MCD"]].dropna().join(
        sources.fred_df.set_index("date")["FEDFUNDS"], how="left"
    )
    return DepositPanelBundle(
        bank_quarters_df=bank_quarters.merge(fed_funds, left_on="REPDTE", right_index=True, how="left"),
        industry_df=build_industry_aggregates(bank_quarters, fed_funds),
        weekly_h8_df=weekly.loc["2022-01-01":],
        national_rates_df=national,
        n_banks=int(bank_quarters["CERT"].nunique()),
    )
