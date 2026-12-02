"""Live FDIC BankFind Call Report and FRED CSV ingestion with local raw-file caching."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request

import pandas as pd

from src.core.deprn_config import (
    FDIC_FIELDS,
    FDIC_FINANCIALS_URL,
    FRED_CSV_BASE_URL,
    FRED_SERIES,
    DeprnModelConfig,
    DeprnPathConfig,
)
from src.core.deprn_contracts import DeprnDataError, DepositSourceBundle

FDIC_PAGE_LIMIT = 10_000


def _fetch_json(url: str) -> dict:
    """Fetch a JSON payload from the public FDIC BankFind API."""
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "ElmasCore-DEPRN/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        raise DeprnDataError(f"FDIC API request failed: {exc}") from exc


def _fetch_quarter(repdte: str) -> pd.DataFrame:
    """Every insured institution's deposit fields for one Call Report quarter."""
    params = urllib.parse.urlencode(
        {"filters": f"REPDTE:{repdte}", "fields": ",".join(FDIC_FIELDS), "limit": str(FDIC_PAGE_LIMIT)}
    )
    payload = _fetch_json(f"{FDIC_FINANCIALS_URL}?{params}")
    rows = [item["data"] for item in payload.get("data", []) if "data" in item]
    if not rows:
        raise DeprnDataError(f"FDIC returned zero institutions for {repdte}.")
    return pd.DataFrame(rows)


def _load_fdic_panel(paths: DeprnPathConfig, model: DeprnModelConfig) -> pd.DataFrame:
    """Cached bank-quarter panel covering first_quarter..last_quarter."""
    if paths.fdic_panel_csv_path.exists() and paths.fdic_panel_csv_path.stat().st_size > 0:
        return pd.read_csv(paths.fdic_panel_csv_path)
    quarters = pd.date_range(model.first_quarter, model.last_quarter, freq="QE")
    panel = pd.concat([_fetch_quarter(q.strftime("%Y%m%d")) for q in quarters], ignore_index=True)
    panel = panel[list(FDIC_FIELDS)]
    paths.raw_dir.mkdir(parents=True, exist_ok=True)
    panel.to_csv(paths.fdic_panel_csv_path, index=False)
    return panel


def _load_fred_series(paths: DeprnPathConfig) -> pd.DataFrame:
    """Cached FRED series on their native frequency, outer-joined on date."""
    if paths.fred_csv_path.exists() and paths.fred_csv_path.stat().st_size > 0:
        return pd.read_csv(paths.fred_csv_path, parse_dates=["date"])
    frames = []
    for series_id in FRED_SERIES:
        try:
            raw = pd.read_csv(f"{FRED_CSV_BASE_URL}{series_id}")
        except Exception as exc:
            raise DeprnDataError(f"FRED download failed for {series_id}: {exc}") from exc
        raw.columns = ["date", series_id]
        raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
        raw[series_id] = pd.to_numeric(raw[series_id], errors="coerce")
        frames.append(raw.dropna().set_index("date"))
    fred = pd.concat(frames, axis=1).sort_index().reset_index()
    fred.to_csv(paths.fred_csv_path, index=False)
    return fred


def load_deposit_sources(paths: DeprnPathConfig, model: DeprnModelConfig) -> DepositSourceBundle:
    """Load the FDIC bank-quarter deposit panel and FRED rate / H.8 series, with schema checks."""
    panel = _load_fdic_panel(paths, model)
    missing = [f for f in FDIC_FIELDS if f not in panel.columns]
    if missing:
        raise DeprnDataError(f"FDIC panel lacks fields {missing}")
    fred = _load_fred_series(paths)
    if any(s not in fred.columns for s in FRED_SERIES):
        raise DeprnDataError("FRED cache is missing series; delete it to re-download.")
    panel["REPDTE"] = pd.to_datetime(panel["REPDTE"].astype(str), format="%Y%m%d")
    return DepositSourceBundle(fdic_panel_df=panel, fred_df=fred)
