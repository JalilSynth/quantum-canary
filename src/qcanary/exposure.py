"""Quantum exposure of the UTXO set: classify, aggregate and summarise.

Two inputs are accepted, both as pandas frames:

* **UTXO level** (:data:`UTXO_COLUMNS`): one row per unspent output, e.g. from a Bitcoin Core
  ``dumptxoutset`` or a small BigQuery sample.
* **Cohort level** (:data:`COHORT_COLUMNS`): the UTXO set already grouped by script type,
  exposure, creation year, value bucket and dormancy. This is what ``sql/exposure_snapshot.sql``
  returns: a few thousand rows that summarise ~170M outputs and fit in a git repo.

:func:`to_cohorts` turns the first into the second, so every report below runs on cohorts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .taxonomy import LABELS, Exposure, canonical_type, classify

UTXO_COLUMNS = [
    "address",
    "script_type",
    "value_btc",
    "created_year",
    "address_has_spent",
    "dormant_years",  # years since the address last spent (or since creation, if never)
]
COHORT_COLUMNS = [
    "script_type",
    "exposure",
    "created_year",
    "value_bucket",
    "dormancy_bucket",
    "n_utxo",
    "btc",
]

VALUE_EDGES = [0, 0.01, 0.1, 1, 10, 100, 1_000, 10_000, np.inf]
VALUE_LABELS = ["<0.01", "0.01-0.1", "0.1-1", "1-10", "10-100", "100-1k", "1k-10k", ">=10k"]
DORMANCY_EDGES = [0, 1, 3, 5, 10, np.inf]
DORMANCY_LABELS = ["<1y", "1-3y", "3-5y", "5-10y", ">=10y"]


def value_bucket(btc: pd.Series) -> pd.Series:
    return pd.cut(btc, VALUE_EDGES, labels=VALUE_LABELS, right=False).astype(str)


def dormancy_bucket(years: pd.Series) -> pd.Series:
    return pd.cut(years, DORMANCY_EDGES, labels=DORMANCY_LABELS, right=False).astype(str)


def classify_utxos(utxos: pd.DataFrame) -> pd.DataFrame:
    missing = set(UTXO_COLUMNS) - set(utxos.columns)
    if missing:
        raise ValueError(f"UTXO frame is missing columns: {sorted(missing)}")
    out = utxos.copy()
    out["script_type"] = out["script_type"].map(canonical_type)
    out["exposure"] = [
        classify(t, bool(s))
        for t, s in zip(out["script_type"], out["address_has_spent"], strict=True)
    ]
    out["exposure"] = out["exposure"].astype(str)
    return out


def to_cohorts(utxos: pd.DataFrame) -> pd.DataFrame:
    df = classify_utxos(utxos)
    df["value_bucket"] = value_bucket(df["value_btc"])
    df["dormancy_bucket"] = dormancy_bucket(df["dormant_years"])
    keys = COHORT_COLUMNS[:5]
    return (
        df.groupby(keys, observed=True)
        .agg(n_utxo=("value_btc", "size"), btc=("value_btc", "sum"))
        .reset_index()
    )


def validate_cohorts(cohorts: pd.DataFrame) -> pd.DataFrame:
    missing = set(COHORT_COLUMNS) - set(cohorts.columns)
    if missing:
        raise ValueError(f"cohort frame is missing columns: {sorted(missing)}")
    out = cohorts.copy()
    out["script_type"] = out["script_type"].map(canonical_type)
    valid = {e.value for e in Exposure}
    bad = set(out["exposure"]) - valid
    if bad:
        raise ValueError(f"unknown exposure classes: {sorted(bad)}")
    return out


def is_exposed(exposure: pd.Series) -> pd.Series:
    return exposure.isin([Exposure.ALWAYS.value, Exposure.REUSED.value])


def headline(cohorts: pd.DataFrame) -> dict[str, float]:
    """The numbers people quote: exposed BTC, share of supply and the dormant part of it."""
    c = validate_cohorts(cohorts)
    exposed = is_exposed(c["exposure"])
    dormant = c["dormancy_bucket"].isin(["5-10y", ">=10y"])
    total = float(c["btc"].sum())
    exp_btc = float(c.loc[exposed, "btc"].sum())
    return {
        "supply_btc": total,
        "exposed_btc": exp_btc,
        "exposed_share": exp_btc / total if total else 0.0,
        "exposed_utxos": int(c.loc[exposed, "n_utxo"].sum()),
        "always_exposed_btc": float(c.loc[c["exposure"] == "always", "btc"].sum()),
        "reused_exposed_btc": float(c.loc[c["exposure"] == "reused", "btc"].sum()),
        "dormant_exposed_btc": float(c.loc[exposed & dormant, "btc"].sum()),
        "p2pk_btc": float(c.loc[c["script_type"] == "pubkey", "btc"].sum()),
        "taproot_btc": float(c.loc[c["script_type"] == "witness_v1_taproot", "btc"].sum()),
    }


def by_script_type(cohorts: pd.DataFrame) -> pd.DataFrame:
    c = validate_cohorts(cohorts)
    t = c.pivot_table(
        index="script_type", columns="exposure", values="btc", aggfunc="sum", fill_value=0.0
    )
    for col in [e.value for e in Exposure]:
        if col not in t:
            t[col] = 0.0
    t = t[[e.value for e in Exposure]]
    t["total"] = t.sum(axis=1)
    t["exposed"] = t["always"] + t["reused"]
    t["exposed_share"] = t["exposed"] / t["total"].where(t["total"] > 0, 1)
    t.index = [LABELS.get(i, i) for i in t.index]
    return t.sort_values("exposed", ascending=False)


def by_created_year(cohorts: pd.DataFrame) -> pd.DataFrame:
    c = validate_cohorts(cohorts)
    c["exposed_btc"] = np.where(is_exposed(c["exposure"]), c["btc"], 0.0)
    g = c.groupby("created_year").agg(btc=("btc", "sum"), exposed_btc=("exposed_btc", "sum"))
    g["exposed_share"] = g["exposed_btc"] / g["btc"].where(g["btc"] > 0, 1)
    return g


def by_value_bucket(cohorts: pd.DataFrame) -> pd.DataFrame:
    """Where the exposed value sits: a few whale UTXOs or many small ones?"""
    c = validate_cohorts(cohorts)
    c = c[is_exposed(c["exposure"])]
    g = c.groupby("value_bucket").agg(n_utxo=("n_utxo", "sum"), btc=("btc", "sum"))
    g = g.reindex([v for v in VALUE_LABELS if v in g.index])
    g["btc_share"] = g["btc"] / g["btc"].sum()
    return g


def attack_targets(cohorts: pd.DataFrame, min_value_bucket: str = "10-100") -> pd.DataFrame:
    """Cohorts a rational attacker would crack first: exposed, large and dormant.

    A cracked key is worth the whole UTXO, so the attacker's priority is value per key. Dormant
    coins are attractive because nobody is watching and nobody will race to move them.
    """
    c = validate_cohorts(cohorts)
    order = {v: i for i, v in enumerate(VALUE_LABELS)}
    big = c["value_bucket"].map(order) >= order[min_value_bucket]
    sel = c[is_exposed(c["exposure"]) & big].copy()
    sel["btc_per_utxo"] = sel["btc"] / sel["n_utxo"].clip(lower=1)
    sel["label"] = sel["script_type"].map(lambda t: LABELS.get(t, t))
    return sel.sort_values("btc_per_utxo", ascending=False).reset_index(drop=True)
