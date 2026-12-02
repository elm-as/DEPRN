"""Out-of-time next-quarter deposit-runoff early warning (logistic vs LightGBM) trained before the 2023 bank runs."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.core.deprn_config import DeprnModelConfig
from src.core.deprn_contracts import DepositPanelBundle, RunoffMetricRow, RunoffReport

RUNOFF_FEATURES: tuple[str, ...] = (
    "uninsured_share",
    "demand_share",
    "mmda_share",
    "savings_share",
    "time_share",
    "securities_to_assets",
    "equity_to_assets",
    "log_assets",
    "rate_gap_pct",
    "deposit_growth_pct",
)
MAX_ABS_GROWTH_PCT = 50.0


def build_runoff_transitions(bank_quarters: pd.DataFrame, model: DeprnModelConfig) -> pd.DataFrame:
    """One row per bank and start quarter t, with features at t and label 'deposits fall > threshold in t+1'.

    Transitions with |growth| > 50% are dropped because they are mergers or charter changes,
    not depositor behaviour.
    """
    df = bank_quarters.sort_values(["CERT", "REPDTE"]).copy()
    df["rate_gap_pct"] = df["fed_funds_pct"] - df["deposit_cost_pct"]
    df["next_growth_pct"] = df.groupby("CERT")["deposit_growth_pct"].shift(-1)
    df["next_date"] = df.groupby("CERT")["REPDTE"].shift(-1)
    df = df[(df["next_date"] - df["REPDTE"]).dt.days.between(80, 100)]
    df = df[df["next_growth_pct"].abs() <= MAX_ABS_GROWTH_PCT]
    df["is_runoff"] = (df["next_growth_pct"] < -model.runoff_threshold_pct).astype(int)
    return df.dropna(subset=["uninsured_share", "next_growth_pct"]).reset_index(drop=True)


def compute_top_decile_capture(target: np.ndarray, scores: np.ndarray) -> float:
    """Share of all runoff events found among the 10% highest-scored banks."""
    cutoff = np.quantile(scores, 0.90)
    return float(100 * target[scores >= cutoff].sum() / max(target.sum(), 1))


def _metric_row(name: str, target: np.ndarray, scores: np.ndarray) -> RunoffMetricRow:
    """OOT discrimination metrics of one classifier."""
    return RunoffMetricRow(
        model_name=name,
        oot_roc_auc=round(float(roc_auc_score(target, scores)), 4),
        oot_pr_auc=round(float(average_precision_score(target, scores)), 4),
        top_decile_capture_pct=round(compute_top_decile_capture(target, scores), 2),
        base_rate_pct=round(100 * float(target.mean()), 2),
    )


def _uninsured_quintile_profile(transitions: pd.DataFrame) -> pd.DataFrame:
    """2023Q1 runoff incidence and deposit-weighted growth by uninsured-share quintile (the SVB quarter)."""
    svb_quarter = transitions[transitions["REPDTE"] == pd.Timestamp("2022-12-31")].copy()
    svb_quarter["quintile"] = pd.qcut(svb_quarter["uninsured_share"], 5, labels=["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"])
    grouped = svb_quarter.groupby("quintile", observed=True)
    profile = pd.DataFrame(
        {
            "uninsured_share_median_pct": 100 * grouped["uninsured_share"].median(),
            "runoff_incidence_pct": 100 * grouped["is_runoff"].mean(),
            "weighted_growth_pct": grouped.apply(lambda g: np.average(g["next_growth_pct"], weights=g["DEP"]), include_groups=False),
            "n_banks": grouped.size(),
        }
    )
    return profile.reset_index()


def build_runoff_report(panel: DepositPanelBundle, model: DeprnModelConfig) -> RunoffReport:
    """Train on 2022Q1-Q3 starts, test out-of-time on 2022Q4-2023Q2 starts (spanning the March 2023 runs)."""
    transitions = build_runoff_transitions(panel.bank_quarters_df, model)
    train = transitions[transitions["REPDTE"].isin(pd.to_datetime(list(model.runoff_train_quarters)))]
    test = transitions[transitions["REPDTE"].isin(pd.to_datetime(list(model.runoff_test_quarters)))]
    features = list(RUNOFF_FEATURES)
    logistic = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
    logistic.fit(train[features], train["is_runoff"])
    booster = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=80, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, random_state=model.seed, verbose=-1,
    )
    booster.fit(train[features], train["is_runoff"])
    target = test["is_runoff"].to_numpy()
    logit_scores = logistic.predict_proba(test[features])[:, 1]
    gbm_scores = booster.predict_proba(test[features])[:, 1]
    naive_scores = test["uninsured_share"].fillna(0).to_numpy()
    coefficients = pd.DataFrame({"feature": features, "standardized_coefficient": logistic[-1].coef_[0]})
    return RunoffReport(
        metric_rows=(
            _metric_row("Uninsured Share Only (naive)", target, naive_scores),
            _metric_row("Logistic Funding-Mix EWS", target, logit_scores),
            _metric_row("LightGBM Funding-Mix EWS", target, gbm_scores),
        ),
        n_train=int(len(train)),
        n_test=int(len(test)),
        quintile_profile_df=_uninsured_quintile_profile(transitions),
        test_scores_df=test[["CERT", "NAME", "REPDTE", "is_runoff", "next_growth_pct"]].assign(logistic_score=logit_scores, lgbm_score=gbm_scores),
        logistic_coefficients_df=coefficients.sort_values("standardized_coefficient", key=np.abs, ascending=False),
    )
