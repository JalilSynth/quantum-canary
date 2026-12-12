"""One object that holds the data and answers every analytical question.

The CLI, the Streamlit console, the LangGraph agent and the MCP server all call the same methods,
so a number shown in the demo, quoted by the agent or returned over MCP is computed once, here.
Every answer carries ``source`` so nobody mistakes synthetic numbers for chain data.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import exposure, migration, qday
from .canary import RobustZDetector, explain_alarm
from .synthetic import synthetic_cohorts, synthetic_flows
from .taxonomy import LABELS, SCHEMES, classify


def _r(x: float, nd: int = 0) -> float:
    return float(round(x, nd)) if nd else float(round(x))


@dataclass
class Observatory:
    cohorts: pd.DataFrame
    flows: pd.DataFrame
    source: str = "synthetic"
    train_days: int = 730
    detector: RobustZDetector = field(default_factory=RobustZDetector)

    def __post_init__(self) -> None:
        self.detector.calibrate(self.flows.iloc[: self.train_days])

    # ------------------------------------------------------------------ constructors
    @classmethod
    def synthetic(cls) -> Observatory:
        return cls(synthetic_cohorts(), synthetic_flows(), "synthetic (calibrated, not chain data)")

    @classmethod
    def from_files(cls, cohorts: Path, flows: Path | None = None) -> Observatory:
        """``cohorts``: output of exposure_snapshot.sql. ``flows``: wide daily frame
        (see :func:`flows_from_long` for dormant_flows.sql output)."""
        c = pd.read_parquet(cohorts)
        f = flows_from_long(pd.read_parquet(flows)) if flows else synthetic_flows()
        src = "BigQuery crypto_bitcoin" + ("" if flows else " (flows synthetic)")
        return cls(c, f, src, train_days=min(730, len(f) // 2))

    # ------------------------------------------------------------------ exposure
    def exposure_headline(self) -> dict:
        h = exposure.headline(self.cohorts)
        return {
            "source": self.source,
            "supply_btc": _r(h["supply_btc"]),
            "exposed_btc": _r(h["exposed_btc"]),
            "exposed_share_pct": _r(100 * h["exposed_share"], 1),
            "p2pk_btc": _r(h["p2pk_btc"]),
            "reused_exposed_btc": _r(h["reused_exposed_btc"]),
            "taproot_btc": _r(h["taproot_btc"]),
            "dormant_exposed_btc": _r(h["dormant_exposed_btc"]),
            "exposed_utxos": h["exposed_utxos"],
        }

    def exposure_by_type(self) -> dict:
        t = exposure.by_script_type(self.cohorts)
        return {
            "source": self.source,
            "rows": [
                {
                    "script_type": i,
                    "total_btc": _r(r["total"]),
                    "exposed_btc": _r(r["exposed"]),
                    "exposed_share_pct": _r(100 * r["exposed_share"], 1),
                }
                for i, r in t.iterrows()
            ],
        }

    def attack_targets(self, top: int = 5) -> dict:
        t = exposure.attack_targets(self.cohorts).head(top)
        return {
            "source": self.source,
            "rows": [
                {
                    "script_type": r["label"],
                    "created_year": int(r["created_year"]),
                    "value_bucket": r["value_bucket"],
                    "dormancy": r["dormancy_bucket"],
                    "utxos": int(r["n_utxo"]),
                    "btc": _r(r["btc"]),
                }
                for _, r in t.iterrows()
            ],
        }

    @staticmethod
    def classify_output(script_type: str, address_has_spent: bool = False) -> dict:
        e = classify(script_type, address_has_spent)
        return {
            "script_type": LABELS.get(script_type, script_type),
            "address_has_spent": address_has_spent,
            "exposure": e.value,
            "long_range_attack_possible": e.value in ("always", "reused"),
            "short_range_attack_possible": e.value != "none",
        }

    # ------------------------------------------------------------------ migration
    def migration_estimate(
        self, blockspace_share: float = 0.25, inputs_per_tx: int = 1, only_exposed: bool = True
    ) -> dict:
        plan = migration.MigrationPlan(blockspace_share, inputs_per_tx, only_exposed)
        m = migration.migration_days(self.cohorts, plan)
        return {
            "source": self.source,
            "blockspace_share_pct": _r(100 * blockspace_share, 1),
            "inputs_per_tx": inputs_per_tx,
            "utxos_to_migrate": m["utxos"],
            "btc_to_migrate": _r(m["btc"]),
            "days_all": _r(m["days_all"], 1),
            "days_90pct_value": _r(m["days_90pct_value"], 1),
        }

    @staticmethod
    def pq_capacity() -> dict:
        t = migration.capacity_table()
        return {
            "rows": [
                {
                    "scheme": r["scheme"],
                    "standard": r["standard"],
                    "quantum_safe": bool(r["quantum_safe"]),
                    "tx_vbytes": _r(r["tx_vbytes"]),
                    "tps": _r(r["tps"], 2),
                    "capacity_vs_ecdsa_pct": _r(100 * r["vs_ecdsa"], 1),
                }
                for _, r in t.iterrows()
            ],
            "schemes": list(SCHEMES),
        }

    # ------------------------------------------------------------------ Q-day
    def qday_forecast(self, **overrides) -> dict:
        a = replace(qday.QDayAssumptions(), **overrides)
        s = qday.summary(qday.simulate(a))
        return {
            "assumptions": qday.assumptions_dict(a),
            "p_by_2030_pct": _r(100 * s["p_by_2030"], 1),
            "p_by_2035_pct": _r(100 * s["p_by_2035"], 1),
            "p_by_2040_pct": _r(100 * s["p_by_2040"], 1),
            "median_year": s["median_year"],
            "p10_year": s["p10_year"],
            "p_not_by_2050_pct": _r(100 * s["p_never_by_horizon"], 1),
        }

    def value_at_risk(
        self, migration_start_year: int = 2029, yearly_migration_rate: float = 0.35
    ) -> dict:
        h = exposure.headline(self.cohorts)
        q = qday.simulate()
        m = qday.MigrationScenario(migration_start_year, yearly_migration_rate)
        v = qday.value_at_risk(q, h["exposed_btc"], h["dormant_exposed_btc"], m)["btc_at_risk"]
        v = v.dropna()
        return {
            "source": self.source,
            "migration_start_year": migration_start_year,
            "yearly_migration_rate_pct": _r(100 * yearly_migration_rate, 1),
            "median_btc_at_risk_at_qday": _r(v.median()),
            "p90_btc_at_risk_at_qday": _r(v.quantile(0.9)),
            "floor_lost_coins_btc": _r(h["dormant_exposed_btc"] * m.lost_share_of_dormant),
        }

    # ------------------------------------------------------------------ canary
    def canary_status(self, last_days: int = 30) -> dict:
        s = self.detector.score(self.flows).iloc[-last_days:]
        alarms = (s["spike"] > self.detector.z_threshold) | (s["cusum"] > self.detector.h_threshold)
        return {
            "source": self.source,
            "window_days": last_days,
            "alarm_days": [str(d.date()) for d in s.index[alarms]],
            "max_spike_z": _r(s["spike"].max(), 2),
            "spike_threshold": _r(self.detector.z_threshold, 2),
            "max_cusum": _r(s["cusum"].max(), 2),
            "cusum_threshold": _r(self.detector.h_threshold, 2),
            "status": "ALARM" if alarms.any() else "quiet",
        }

    def explain_alarm(self, day: str) -> dict:
        d = pd.Timestamp(day)
        if d not in self.flows.index:
            return {
                "error": f"{day} is outside the data ({self.flows.index[0].date()} to "
                f"{self.flows.index[-1].date()})"
            }
        return {"source": self.source, **explain_alarm(self.flows, d)}

    def with_flows(self, flows: pd.DataFrame) -> Observatory:
        """Same cohorts, new flows (used to replay an injected attack in the demo)."""
        return Observatory(self.cohorts, flows, self.source, self.train_days)


def flows_from_long(long: pd.DataFrame) -> pd.DataFrame:
    """Pivot dormant_flows.sql output (day, script_type, age_bucket, btc) into canary series."""
    df = long.copy()
    df["day"] = pd.to_datetime(df["day"])
    st, age = df["script_type"], df["age_bucket"]
    hashed = st.isin(["pubkeyhash", "witness_v0_keyhash", "scripthash", "witness_v0_scripthash"])
    series = np.select(
        [
            (st == "pubkey") & (age == ">=10y"),
            (st == "pubkey") & (age == "5-10y"),
            hashed & (age == ">=10y"),
            hashed & (age == "5-10y"),
            (st == "witness_v1_taproot") & (age == "1-5y"),
        ],
        ["p2pk_10y", "p2pk_5_10y", "hashed_10y", "hashed_5_10y", "taproot_1_5y"],
        default="other",
    )
    df["series"] = series
    wide = df[df["series"] != "other"].pivot_table(
        index="day", columns="series", values="btc", aggfunc="sum", fill_value=0.0
    )
    full = pd.date_range(wide.index.min(), wide.index.max(), freq="D")
    return wide.reindex(full, fill_value=0.0).rename_axis("day")
