"""Basel IRRBB non-maturity-deposit treatment: stressed runoff, core share, behavioural maturity, and EVE impact."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.deprn_config import BASEL_CORE_CAPS, BASEL_MAX_AVG_MATURITY_YEARS, DeprnModelConfig
from src.core.deprn_contracts import (
    DepositBetaReport,
    DepositPanelBundle,
    DeprnEvaluationReport,
    NmdSegmentRow,
    RunoffReport,
)

SEGMENTS: tuple[tuple[str, str, float, float], ...] = (
    ("Retail-heavy (<20% uninsured)", "retail_transactional", 0.0, 0.20),
    ("Mixed (20-40% uninsured)", "retail_non_transactional", 0.20, 0.40),
    ("Wholesale-heavy (>40% uninsured)", "wholesale", 0.40, 10.0),
)
MAX_ABS_FOUR_QUARTER_CHANGE = 0.60
STRESS_WINDOW = ("2022-03-31", "2023-12-31")


def compute_worst_four_quarter_change(bank_quarters: pd.DataFrame) -> pd.Series:
    """Worst 4-quarter deposit change per bank during the 2022-2023 tightening (fraction, negative = outflow).

    Changes beyond +/-60% are treated as mergers or charter events and excluded.
    """
    dep = bank_quarters.pivot_table(index="REPDTE", columns="CERT", values="DEP").sort_index()
    change = dep.shift(-4) / dep - 1.0
    window = change.loc[STRESS_WINDOW[0] : STRESS_WINDOW[1]]
    window = window.where(window.abs() <= MAX_ABS_FOUR_QUARTER_CHANGE)
    return window.min().dropna().rename("worst_4q_change")


def compute_core_share(stress_runoff: float, basel_category: str) -> float:
    """Core NMD share = 1 - stressed runoff, capped by the Basel IRRBB category limit."""
    return float(min(max(1.0 - stress_runoff, 0.0), BASEL_CORE_CAPS[basel_category]))


def compute_eve_gain_bn(deposits_bn: float, profile: tuple[float, float, float], shock_bps: int) -> float:
    """EVE gain (USD bn) from a parallel up-shock on the rate-insensitive core of non-maturity deposits.

    Args:
        deposits_bn: segment deposits.
        profile: (core share, deposit beta, behavioural maturity in years).
        shock_bps: parallel shock size.

    Returns:
        deposits x core x (1 - beta) x maturity x shock: the fall in the liability's economic value,
        i.e. the 'deposit franchise' hedge that a contractual overnight treatment (duration 0) ignores.
    """
    core, beta, maturity = profile
    return float(deposits_bn * core * (1.0 - beta) * maturity * shock_bps / 10_000)


def _segment_row(spec: tuple[str, str, float, float], frame: pd.DataFrame, model: DeprnModelConfig) -> NmdSegmentRow:
    """Behavioural NMD parameters and EVE impact for one funding segment."""
    name, category, low, high = spec
    seg = frame[(frame["uninsured_share"] >= low) & (frame["uninsured_share"] < high)]
    stress_runoff = float(-np.percentile(seg["worst_4q_change"], 100 - model.runoff_stress_percentile))
    core = compute_core_share(stress_runoff, category)
    beta = float(seg["deposit_beta"].median())
    maturity = BASEL_MAX_AVG_MATURITY_YEARS[category]
    deposits_bn = float(seg["current_dep"].sum()) / 1e6
    return NmdSegmentRow(
        segment=name,
        basel_category=category,
        n_banks=int(len(seg)),
        deposits_bn=round(deposits_bn, 1),
        median_beta=round(beta, 4),
        stress_runoff_pct=round(100 * stress_runoff, 2),
        core_share_pct=round(100 * core, 2),
        behavioural_maturity_years=maturity,
        eve_gain_bn=round(compute_eve_gain_bn(deposits_bn, (core, beta, maturity), model.eve_shock_bps), 1),
    )


def build_deprn_evaluation_report(
    panel: DepositPanelBundle, estimates: tuple[DepositBetaReport, RunoffReport], model: DeprnModelConfig
) -> DeprnEvaluationReport:
    """Combine betas and runoff evidence into segment-level Basel NMD parameters and EVE sensitivity."""
    betas, runoff = estimates
    bank_quarters = panel.bank_quarters_df
    latest = bank_quarters[bank_quarters["REPDTE"] == bank_quarters["REPDTE"].max()].set_index("CERT")["DEP"]
    frame = (
        betas.bank_betas_df.set_index("CERT")[["uninsured_share", "deposit_beta"]]
        .join(compute_worst_four_quarter_change(bank_quarters), how="inner")
        .join(latest.rename("current_dep"), how="inner")
    )
    rows = tuple(_segment_row(spec, frame, model) for spec in SEGMENTS)
    return DeprnEvaluationReport(
        betas=betas,
        runoff=runoff,
        nmd_rows=rows,
        total_eve_gain_bn=round(sum(r.eve_gain_bn for r in rows), 1),
        eve_shock_bps=model.eve_shock_bps,
    )
