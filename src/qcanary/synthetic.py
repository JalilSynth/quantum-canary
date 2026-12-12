"""Calibrated *synthetic* data so the project runs offline, in tests and in the public demo.

Nothing here is real chain data. The cohort table reproduces the published December 2026
aggregates (DefiLlama quantum-readiness page: 6.57M BTC exposed, of which 4.69M in reused
addresses, 1.69M in P2PK and 0.18M in Taproot) with plausible shapes for creation year, value and
dormancy. The daily flow series imitates spends of old coins, including real-world style "whale
wake-ups" that are *not* attacks. Replace both with ``qcanary bq`` output for real numbers; every
report labels which source it used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .exposure import DORMANCY_LABELS, VALUE_LABELS

SUPPLY_BTC = 19_960_000

# script type -> (total BTC, BTC in reused addresses, first year seen, mean BTC per UTXO)
_SCRIPT_MIX = {
    "pubkeyhash": (8_000_000, 2_600_000, 2009, 0.35),
    "witness_v0_keyhash": (6_090_000, 1_200_000, 2017, 0.06),
    "scripthash": (3_000_000, 700_000, 2012, 0.25),
    "witness_v0_scripthash": (1_000_000, 190_000, 2017, 3.0),
    "pubkey": (1_690_000, 0, 2009, 45.0),
    "witness_v1_taproot": (176_000, 0, 2021, 0.002),
    "multisig": (500, 0, 2012, 0.0001),
}
_ALWAYS = {"pubkey", "witness_v1_taproot", "multisig"}


def _year_weights(first: int, last: int, script_type: str) -> pd.Series:
    years = np.arange(first, last + 1)
    # P2PK: Satoshi-era coinbase outputs, almost all 2009-2011; others ramp up with adoption
    pubkey = script_type == "pubkey"
    w = np.exp(-(years - 2009) * 1.6) if pubkey else np.exp((years - first) * 0.25)
    return pd.Series(w / w.sum(), index=years)


def _value_weights(mean_btc: float) -> pd.Series:
    centers = np.array([0.003, 0.03, 0.3, 3, 30, 300, 3_000, 30_000])
    w = np.exp(-0.5 * ((np.log10(centers) - np.log10(mean_btc * 20)) / 1.1) ** 2)
    if mean_btc > 10:  # P2PK: 50 BTC coinbase rewards
        w = np.where(centers == 30, w * 6, w)
    return pd.Series(w / w.sum(), index=VALUE_LABELS)


def _dormancy_weights(year: int, script_type: str, snapshot_year: int) -> pd.Series:
    age = snapshot_year - year
    edges = np.array([0.5, 2, 4, 7.5, 12])
    w = np.where(edges <= age + 0.5, 1.0, 0.0) * np.exp(-np.abs(edges - age) * 0.15)
    if script_type == "pubkey":
        w = np.where(edges >= 12, 50.0, w)  # most P2PK coins never moved
    w = w + 1e-9
    return pd.Series(w / w.sum(), index=DORMANCY_LABELS)


def synthetic_cohorts(snapshot_year: int = 2026, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    centers = dict(zip(VALUE_LABELS, [0.003, 0.03, 0.3, 3, 30, 300, 3_000, 30_000], strict=True))
    for st, (total, reused, first, mean_btc) in _SCRIPT_MIX.items():
        exposures = (
            {"always": total} if st in _ALWAYS else {"reused": reused, "hidden": total - reused}
        )
        yw = _year_weights(first, snapshot_year, st)
        vw = _value_weights(mean_btc)
        for exp, btc_e in exposures.items():
            for year, py in yw.items():
                dw = _dormancy_weights(int(year), st, snapshot_year)
                for vb, pv in vw.items():
                    for db, pd_ in dw.items():
                        btc = btc_e * py * pv * pd_ * rng.lognormal(0, 0.15)
                        if btc < 1e-3:
                            continue
                        n = max(1, int(round(btc / centers[vb])))
                        rows.append((st, exp, int(year), vb, db, n, btc))
    df = pd.DataFrame(
        rows,
        columns=[
            "script_type",
            "exposure",
            "created_year",
            "value_bucket",
            "dormancy_bucket",
            "n_utxo",
            "btc",
        ],
    )
    # Renormalise each (script, exposure) block so the published totals hold exactly.
    for st, (total, reused, *_rest) in _SCRIPT_MIX.items():
        targets = (
            {"always": total} if st in _ALWAYS else {"reused": reused, "hidden": total - reused}
        )
        for exp, tgt in targets.items():
            m = (df["script_type"] == st) & (df["exposure"] == exp)
            if m.any():
                df.loc[m, "btc"] *= tgt / df.loc[m, "btc"].sum()
    df.attrs["source"] = "synthetic (calibrated to DefiLlama, Dec 2026)"
    return df


# ---------------------------------------------------------------------------------------------
# Daily flows of old coins (what the canary watches)
# ---------------------------------------------------------------------------------------------

FLOW_SERIES = {
    # series name -> (median BTC/day, log-sd of daily noise, rate of big legit events per year)
    "p2pk_10y": (8.0, 1.1, 2.0),
    "p2pk_5_10y": (4.0, 1.0, 1.0),
    "hashed_10y": (430.0, 0.6, 6.0),
    "hashed_5_10y": (900.0, 0.5, 6.0),
    "taproot_1_5y": (60.0, 0.5, 2.0),
}


def synthetic_flows(days: int = 4 * 365, seed: int = 11, start: str = "2023-01-01") -> pd.DataFrame:
    """Wide frame: one row per day, one column per watched series (BTC moved that day)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=days, freq="D")
    weekday = np.where(idx.dayofweek >= 5, 0.75, 1.08)
    out = {}
    for name, (median, sd, events_per_year) in FLOW_SERIES.items():
        base = median * weekday * rng.lognormal(0, sd, days)
        # slow drift (market cycles wake up old holders)
        drift = np.exp(0.25 * np.sin(np.arange(days) / 365 * 2 * np.pi + rng.uniform(0, 6)))
        x = base * drift
        n_events = rng.poisson(events_per_year * days / 365)
        for d in rng.integers(0, days, n_events):  # legit whale wake-ups / exchange reshuffles
            x[d] += median * rng.lognormal(3.0, 0.8)
        out[name] = x
    df = pd.DataFrame(out, index=idx)
    df.index.name = "day"
    df.attrs["source"] = "synthetic"
    return df
