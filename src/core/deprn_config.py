"""Frozen configuration dataclasses and deposit-behaviour constants for DEPRN."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

FDIC_FINANCIALS_URL = "https://api.fdic.gov/banks/financials"
FRED_CSV_BASE_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="

FDIC_FIELDS: tuple[str, ...] = (
    "CERT",
    "NAME",
    "REPDTE",
    "ASSET",
    "DEP",
    "DEPUNINS",
    "EDEP",
    "DDT",
    "NTRSMMDA",
    "NTRSOTH",
    "NTRTIME",
    "SC",
    "EQ",
)

# Fed funds (monthly average) plus H.8 weekly deposits at large and small domestic banks and FDIC national rates.
FRED_SERIES: tuple[str, ...] = ("FEDFUNDS", "DPSLCBW027SBOG", "DPSSCBW027SBOG", "SNDR", "NDR12MCD")

# Basel IRRBB (BCBS 368, Table 2) caps on the core share of non-maturity deposits, by category.
BASEL_CORE_CAPS: dict[str, float] = {"retail_transactional": 0.90, "retail_non_transactional": 0.70, "wholesale": 0.50}
BASEL_MAX_AVG_MATURITY_YEARS: dict[str, float] = {"retail_transactional": 5.0, "retail_non_transactional": 4.5, "wholesale": 4.0}


@dataclass(frozen=True)
class DeprnPathConfig:
    """Filesystem paths for cached FDIC / FRED data, artifacts, and figures."""

    project_root: Path
    raw_dir: Path
    artifacts_dir: Path
    images_dir: Path
    fdic_panel_csv_path: Path
    fred_csv_path: Path
    results_json_path: Path
    dashboard_html_path: Path


@dataclass(frozen=True)
class DeprnModelConfig:
    """Panel window, hiking-cycle dates, runoff label, and IRRBB shock parameters."""

    first_quarter: str = "2019-12-31"
    last_quarter: str = "2025-12-31"
    cycle_start_quarter: str = "2021-12-31"
    cycle_peak_quarter: str = "2024-06-30"
    runoff_threshold_pct: float = 5.0
    runoff_train_quarters: tuple[str, ...] = ("2022-03-31", "2022-06-30", "2022-09-30")
    runoff_test_quarters: tuple[str, ...] = ("2022-12-31", "2023-03-31", "2023-06-30")
    min_deposits_thousand: float = 50_000.0
    distributed_lags: int = 4
    runoff_stress_percentile: float = 99.0
    eve_shock_bps: int = 200
    seed: int = 42


@dataclass(frozen=True)
class PlotThemeConfig:
    """Institutional ALM palette."""

    page_bg: str = "#F7F8FA"
    surface_bg: str = "#FFFFFF"
    navy: str = "#0F2942"
    teal: str = "#0F766E"
    amber: str = "#B45309"
    crimson: str = "#B91C1C"
    slate: str = "#475569"
    dpi: int = 300


@dataclass(frozen=True)
class DeprnPipelineConfig:
    """Master immutable configuration for DEPRN."""

    paths: DeprnPathConfig
    model: DeprnModelConfig
    theme: PlotThemeConfig

    @classmethod
    def create_default(cls, root_dir: Path) -> DeprnPipelineConfig:
        """Build default frozen configuration anchored at project root."""
        root = root_dir.resolve()
        raw = root / "data" / "raw"
        artifacts = root / "artifacts"
        paths = DeprnPathConfig(
            project_root=root,
            raw_dir=raw,
            artifacts_dir=artifacts,
            images_dir=root / "images",
            fdic_panel_csv_path=raw / "fdic_deposit_panel.csv",
            fred_csv_path=raw / "fred_deposit_rates.csv",
            results_json_path=artifacts / "results.json",
            dashboard_html_path=artifacts / "dashboard.html",
        )
        return cls(paths=paths, model=DeprnModelConfig(), theme=PlotThemeConfig())
