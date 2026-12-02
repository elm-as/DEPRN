"""Tests for DEPRN YTD de-cumulation, cycle betas, runoff labelling, and Basel NMD / EVE arithmetic."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.core.deprn_config import DeprnModelConfig
from src.evaluation.nmd_irrbb_evaluation import compute_core_share, compute_eve_gain_bn, compute_worst_four_quarter_change
from src.features.deposit_panel_features import build_bank_quarter_features, compute_quarterly_interest_expense
from src.modeling.deposit_beta_models import compute_bank_cycle_betas, fit_industry_distributed_lag
from src.modeling.deposit_runoff_models import build_runoff_transitions, compute_top_decile_capture

MODEL = DeprnModelConfig()


def _bank_panel(dep_path: list[float], ytd_expense: list[float], start: str = "2021-12-31") -> pd.DataFrame:
    """One synthetic bank with a quarterly deposit path and YTD deposit interest expense."""
    dates = pd.date_range(start, periods=len(dep_path), freq="QE")
    n = len(dates)
    return pd.DataFrame(
        {
            "CERT": 1, "NAME": "TEST BANK", "REPDTE": dates, "ASSET": np.array(dep_path) * 1.2, "DEP": dep_path,
            "DEPUNINS": np.array(dep_path) * 0.3, "EDEP": ytd_expense, "DDT": np.array(dep_path) * 0.2,
            "NTRSMMDA": np.array(dep_path) * 0.2, "NTRSOTH": np.array(dep_path) * 0.2, "NTRTIME": np.array(dep_path) * 0.2,
            "SC": np.full(n, 100.0), "EQ": np.full(n, 50.0),
        }
    )


def test_ytd_expense_is_decumulated_within_year() -> None:
    """Q2-Q4 subtract the prior quarter, Q1 restarts the year, and a first observation outside Q1 is unknown."""
    dates = pd.Series(pd.to_datetime(["2022-12-31", "2023-03-31", "2023-06-30", "2023-09-30"]))
    ytd = pd.Series([40.0, 10.0, 25.0, 45.0])
    quarterly = compute_quarterly_interest_expense(ytd, dates, pd.Series([1, 1, 1, 1]))
    assert np.isnan(quarterly.iloc[0])
    assert quarterly.iloc[1:].tolist() == [10.0, 15.0, 20.0]


def test_missing_quarter_breaks_decumulation() -> None:
    """A gap in reporting yields NaN rather than a full YTD amount."""
    dates = pd.Series(pd.to_datetime(["2023-03-31", "2023-09-30"]))
    quarterly = compute_quarterly_interest_expense(pd.Series([10.0, 45.0]), dates, pd.Series([1, 1]))
    assert np.isnan(quarterly.iloc[1])


def test_deposit_cost_and_cycle_beta() -> None:
    """Cost = 4 x quarterly expense / average deposits; beta divides the cost change by the Fed funds change."""
    deps = [1000.0] * 12
    ytd = [0.75, 1.0, 0.25, 0.5, 0.75, 1.0, 5.0, 10.0, 15.0, 20.0, 10.0, 20.0]
    features = build_bank_quarter_features(_bank_panel(deps, ytd, start="2021-09-30"), MODEL)
    assert features["deposit_cost_pct"].iloc[1] == pytest.approx(0.1)
    features["fed_funds_pct"] = np.linspace(0.1, 5.6, len(features))
    betas = compute_bank_cycle_betas(features, MODEL)
    start, peak = features.iloc[1], features.iloc[-1]
    expected = (peak["deposit_cost_pct"] - start["deposit_cost_pct"]) / (peak["fed_funds_pct"] - start["fed_funds_pct"])
    assert betas["deposit_beta"].iloc[0] == pytest.approx(expected)


def test_distributed_lag_recovers_known_pass_through() -> None:
    """With cost = 0.3 x FF(t) + 0.2 x FF(t-1), the cumulative beta reaches 0.5."""
    rng = np.random.default_rng(2)
    ff = np.cumsum(rng.normal(0, 0.5, 60))
    cost = 0.3 * ff + 0.2 * np.r_[ff[0], ff[:-1]]
    industry = pd.DataFrame({"fed_funds_pct": ff, "industry_deposit_cost_pct": cost})
    cumulative = fit_industry_distributed_lag(industry, 2)
    assert cumulative[0] == pytest.approx(0.3, abs=1e-6)
    assert cumulative[-1] == pytest.approx(0.5, abs=1e-6)


def test_runoff_label_uses_next_quarter_and_drops_mergers() -> None:
    """The label looks one quarter ahead and transitions above 50% growth are discarded."""
    deps = [1000.0, 1000.0, 900.0, 2000.0, 2000.0]
    features = build_bank_quarter_features(_bank_panel(deps, [1.0] * 5), MODEL)
    features["fed_funds_pct"] = 1.0
    transitions = build_runoff_transitions(features, MODEL)
    assert transitions.set_index("REPDTE")["is_runoff"].to_dict() == {pd.Timestamp("2021-12-31"): 0, pd.Timestamp("2022-03-31"): 1, pd.Timestamp("2022-09-30"): 0}


def test_top_decile_capture() -> None:
    """All events in the top decile give 100% capture."""
    target = np.r_[np.zeros(90), np.ones(10)]
    assert compute_top_decile_capture(target, np.arange(100.0)) == pytest.approx(100.0)


def test_worst_four_quarter_change_and_nmd_arithmetic() -> None:
    """Worst 4Q change within the stress window; Basel cap and EVE formula behave as specified."""
    deps = [100.0, 100, 100, 100, 100, 80, 80, 80, 80, 80, 80]
    panel = _bank_panel(deps, [1.0] * len(deps))
    assert compute_worst_four_quarter_change(panel).iloc[0] == pytest.approx(-0.2)
    assert compute_core_share(0.05, "wholesale") == pytest.approx(0.50)
    assert compute_core_share(0.40, "retail_transactional") == pytest.approx(0.60)
    assert compute_eve_gain_bn(1000.0, (0.5, 0.4, 4.0), 200) == pytest.approx(24.0)
