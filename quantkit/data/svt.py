"""Loader for the SkyVast Tracker (svt) HK Level-2 feature store.

svt persists per-symbol, per-day feature tables (Hive-partitioned parquet) under
<ETFT_DATA>/hkl2_svt/table=<name>/date=<YYYY-MM-DD>/symbol=<HK.xxxxx>/part-*.parquet.
These are derived from HK L2 tick + order book + broker queue by the svt engine
(see /opt/hk-l2/svt on the recorder host). The key table here is feature_bars,
which carries the online order-flow Hawkes branching ratio (hawkes_eta) per 60s bar.

Branching ratio eta = alpha/beta of a univariate exponential Hawkes fit on SWEEP
START times (one aggressive parent order = one event; see svt/indicators/hawkes.py).
eta -> 0 Poisson/independent, eta -> 1 self-sustaining/critical.
"""
from __future__ import annotations

import glob
import re

import pandas as pd

from quantkit import paths

_FB_COLS = [
    "bar_ts_us", "mid", "last", "vwap", "session_volume", "session_turnover",
    "hawkes_eta", "hawkes_mu", "hawkes_beta", "hawkes_n_events", "d_eta",
    "ofi_cum", "touch_imbalance", "depth_imbalance_5",
    "conc_broker_hhi", "conc_broker_top5_share", "conc_n_brokers",
    "dist_directional_net", "dist_churn_net", "dist_n_brokers",
]


def svt_root():
    return paths.data_root() / "hkl2_svt"


def _part_files(table: str):
    return sorted(glob.glob(str(svt_root() / f"table={table}" / "date=*" / "symbol=*" / "part-*.parquet")))


def load_feature_bars(cols=None) -> pd.DataFrame:
    """All feature_bars across every (date, symbol), with date/symbol columns added.
    Returns one tidy frame; ts is a tz-naive datetime from bar_ts_us (microseconds)."""
    cols = cols or _FB_COLS
    pat = re.compile(r"date=([\d-]+)/symbol=(HK\.\d+)")
    frames = []
    for f in _part_files("feature_bars"):
        m = pat.search(f)
        if not m:
            continue
        date, sym = m.group(1), m.group(2)
        try:
            x = pd.read_parquet(f, columns=cols)
        except Exception:
            x = pd.read_parquet(f)
        x["date"] = date
        x["symbol"] = sym
        frames.append(x)
    df = pd.concat(frames, ignore_index=True)
    df["ts"] = pd.to_datetime(df["bar_ts_us"], unit="us")
    return df.sort_values(["symbol", "date", "bar_ts_us"]).reset_index(drop=True)


def load_table(table: str) -> pd.DataFrame:
    pat = re.compile(r"date=([\d-]+)/symbol=(HK\.\d+)")
    frames = []
    for f in _part_files(table):
        m = pat.search(f)
        x = pd.read_parquet(f)
        if "date" not in x.columns:
            x["date"] = m.group(1)
        if "symbol" not in x.columns:
            x["symbol"] = m.group(2)
        frames.append(x)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def symbol_names() -> dict:
    import json
    f = svt_root() / "symbol_meta.json"
    if f.exists():
        return json.load(open(f)).get("names", {})
    return {}
