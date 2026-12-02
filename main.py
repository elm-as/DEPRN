"""End-to-end CLI orchestrator for DEPRN: Deposit Runoff & Non-Maturity Deposit Behavioural Modelling."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from src.core.deprn_config import DeprnPipelineConfig
from src.core.deprn_contracts import DeprnVisualizationPayload
from src.evaluation.nmd_irrbb_evaluation import build_deprn_evaluation_report
from src.features.deposit_panel_features import build_deposit_panel_bundle
from src.ingestion.fdic_fred_deposit_loader import load_deposit_sources
from src.modeling.deposit_beta_models import build_deposit_beta_report
from src.modeling.deposit_runoff_models import build_runoff_report
from src.visualization.deprn_plotly_dashboard import generate_deprn_dashboard
from src.visualization.deprn_static_figures import FIGURE_FILES, render_deprn_figures


def _serialize_results(payload: DeprnVisualizationPayload, config: DeprnPipelineConfig) -> dict:
    """Serialize data audit, deposit betas, runoff early warning, and NMD / EVE KPIs."""
    ev = payload.evaluation
    betas, runoff = ev.betas, ev.runoff
    best = max(runoff.metric_rows, key=lambda r: r.oot_roc_auc)
    profile = runoff.quintile_profile_df
    panel = payload.panel.bank_quarters_df
    return {
        "project": "DEPRN",
        "dataset": {
            "source": "FDIC BankFind Call Reports (all insured institutions) + FRED FEDFUNDS, H.8 weekly deposits, FDIC national rates",
            "bank_quarters": int(len(panel)),
            "banks": payload.panel.n_banks,
            "first_quarter": str(panel["REPDTE"].min().date()),
            "last_quarter": str(panel["REPDTE"].max().date()),
            "banks_with_cycle_beta": int(len(betas.bank_betas_df)),
        },
        "primary_kpis": {
            "fed_funds_change_pct": betas.fed_funds_change_pct,
            "industry_cycle_beta": betas.industry_cycle_beta,
            "bank_median_beta": betas.bank_median_beta,
            "national_savings_beta": betas.national_savings_beta,
            "national_cd12m_beta": betas.national_cd12m_beta,
            "beta_driver_r_squared": betas.driver_r_squared,
            "best_runoff_model": best.model_name,
            "best_runoff_oot_auc": best.oot_roc_auc,
            "runoff_incidence_q5_vs_q1": round(float(profile["runoff_incidence_pct"].iloc[-1] / profile["runoff_incidence_pct"].iloc[0]), 2),
            "total_eve_gain_bn": ev.total_eve_gain_bn,
            "eve_shock_bps": ev.eve_shock_bps,
        },
        "industry_lag_cumulative_betas": list(betas.lag_cumulative_betas),
        "beta_drivers": betas.driver_coefficients_df.round(5).to_dict(orient="records"),
        "runoff_models": [asdict(r) for r in runoff.metric_rows],
        "runoff_by_uninsured_quintile": profile.round(3).astype({"quintile": str}).to_dict(orient="records"),
        "runoff_logistic_coefficients": runoff.logistic_coefficients_df.round(4).to_dict(orient="records"),
        "nmd_segments": [asdict(r) for r in ev.nmd_rows],
        "hyperparameters": asdict(config.model),
        "figures": list(FIGURE_FILES),
    }


def execute_deprn_pipeline(config: DeprnPipelineConfig) -> dict:
    """Run all six DEPRN stages and export JSON, PNG, and HTML artifacts."""
    print("[1/6] Loading FDIC Call Report deposit panel (2019Q4-2025Q4) & FRED rate / H.8 series...")
    sources = load_deposit_sources(config.paths, config.model)

    print("[2/6] Building bank-quarter deposit cost, growth & funding-mix features...")
    panel = build_deposit_panel_bundle(sources, config.model)

    print("[3/6] Estimating bank, industry & national deposit betas over the 2022-2024 cycle...")
    betas = build_deposit_beta_report(panel, config.model)

    print("[4/6] Out-of-time runoff early warning & Basel NMD core / EVE treatment...")
    runoff = build_runoff_report(panel, config.model)
    evaluation = build_deprn_evaluation_report(panel, (betas, runoff), config.model)

    print("[5/6] Rendering 300 DPI static PNGs & interactive Plotly dashboard...")
    payload = DeprnVisualizationPayload(panel=panel, evaluation=evaluation)
    render_deprn_figures(payload, config.theme, config.paths.images_dir)
    generate_deprn_dashboard(payload, config.theme, config.paths.dashboard_html_path)

    print("[6/6] Serializing artifacts/results.json...")
    results = _serialize_results(payload, config)
    config.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    config.paths.results_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    """CLI entrypoint for DEPRN."""
    config = DeprnPipelineConfig.create_default(Path(__file__).resolve().parent)
    kpis = execute_deprn_pipeline(config)["primary_kpis"]
    print(
        f"Completed DEPRN | Industry beta={kpis['industry_cycle_beta']:.3f} (bank median {kpis['bank_median_beta']:.3f}) "
        f"| Runoff OOT AUC={kpis['best_runoff_oot_auc']:.4f} | EVE +{kpis['eve_shock_bps']}bps gain=${kpis['total_eve_gain_bn']:.0f}B"
    )


if __name__ == "__main__":
    main()
