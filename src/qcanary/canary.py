"""The canary: detect the on-chain fingerprint of a quantum attacker.

A machine that can run Shor's algorithm would not announce itself. Its first visible effect would
be coins with exposed keys moving that "should not" move: Satoshi-era P2PK outputs, long-dormant
reused addresses. Old coins do wake up for legitimate reasons too (inheritances, exchange cold
wallet rotations, the 2020 moves of 2009-mined coins), so the task is anomaly detection with a
strict false-alarm budget.

Detectors work on a wide daily frame (one column per watched series, BTC moved per day):

* :class:`RobustZDetector`: per-series robust z-score of ``log1p`` flow against a trailing
  median/MAD window (no look-ahead), plus a CUSUM on the same z-scores for slow drains.
* :class:`IsolationForestDetector`: multivariate Isolation Forest on log flows and 7-day sums.

Both are calibrated on a clean period to a target number of false alarms per year.
:func:`benchmark` (CanaryBench) injects simulated attacks with known start dates and measures
detection rate, days to detect and BTC lost before the alarm, the same "evaluate against a known
truth" pattern used in Lever.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def _rolling_robust_z(x: pd.DataFrame, window: int) -> pd.DataFrame:
    lx = np.log1p(x.clip(lower=0))
    past = lx.shift(1).rolling(window, min_periods=window // 2)
    med = past.median()
    mad = (lx.shift(1) - med).abs().rolling(window, min_periods=window // 2).median()
    z = (lx - med) / (1.4826 * mad.clip(lower=0.05))
    return z.fillna(0.0)


@dataclass
class RobustZDetector:
    window: int = 90
    cusum_k: float = 1.5  # slack: only z above k accumulates
    z_threshold: float = 6.0
    h_threshold: float = 15.0
    name: str = "robust-z + CUSUM"

    def score(self, flows: pd.DataFrame) -> pd.DataFrame:
        z = _rolling_robust_z(flows, self.window)
        spike = z.max(axis=1)
        cusum = np.zeros(len(z))
        s = np.zeros(z.shape[1])
        for t, row in enumerate(z.to_numpy()):
            s = np.maximum(0.0, s + row - self.cusum_k)
            cusum[t] = s.max()
        return pd.DataFrame(
            {"spike": spike.to_numpy(), "cusum": cusum, "driver": z.idxmax(axis=1).to_numpy()},
            index=flows.index,
        )

    def alarms(self, flows: pd.DataFrame) -> pd.Series:
        s = self.score(flows)
        return (s["spike"] > self.z_threshold) | (s["cusum"] > self.h_threshold)

    def calibrate(self, clean: pd.DataFrame, alarms_per_year: float = 2.0) -> RobustZDetector:
        s = self.score(clean).iloc[self.window :]
        q = 1 - alarms_per_year / 365
        self.z_threshold = float(np.quantile(s["spike"], q))
        self.h_threshold = float(np.quantile(s["cusum"], q))
        return self


@dataclass
class IsolationForestDetector:
    threshold: float = 0.0
    seed: int = 0
    name: str = "isolation forest"
    model: IsolationForest | None = field(default=None, repr=False)

    @staticmethod
    def features(flows: pd.DataFrame) -> pd.DataFrame:
        lx = np.log1p(flows.clip(lower=0))
        roll = np.log1p(flows.clip(lower=0).rolling(7, min_periods=1).sum())
        return pd.concat([lx.add_suffix("_d"), roll.add_suffix("_7d")], axis=1)

    def fit(self, clean: pd.DataFrame) -> IsolationForestDetector:
        self.model = IsolationForest(n_estimators=300, random_state=self.seed)
        self.model.fit(self.features(clean))
        return self

    def score(self, flows: pd.DataFrame) -> pd.Series:
        assert self.model is not None, "fit() first"
        return pd.Series(-self.model.score_samples(self.features(flows)), index=flows.index)

    def calibrate(self, clean: pd.DataFrame, alarms_per_year: float = 2.0):
        self.fit(clean)
        self.threshold = float(np.quantile(self.score(clean), 1 - alarms_per_year / 365))
        return self

    def alarms(self, flows: pd.DataFrame) -> pd.Series:
        return self.score(flows) > self.threshold


# ---------------------------------------------------------------------------------------------
# Attack scenarios
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Attack:
    name: str
    description: str
    # series -> BTC per day added while the attack runs
    per_day: dict[str, float]
    days: int

    def total_btc(self) -> float:
        return sum(self.per_day.values()) * self.days


SCENARIOS: list[Attack] = [
    Attack(
        "smash-and-grab",
        "Sweep the largest Satoshi-era P2PK outputs as fast as possible.",
        {"p2pk_10y": 15_000.0},
        2,
    ),
    Attack(
        "slow-drain",
        "Crack P2PK keys one by one and move ~2 coinbase rewards a day for three months.",
        {"p2pk_10y": 100.0},
        90,
    ),
    Attack(
        "stealth-drain",
        "Stay near the noise floor: ~1.5x the median daily P2PK flow for six months.",
        {"p2pk_10y": 12.0},
        180,
    ),
    Attack(
        "reused-whale",
        "Target one dormant reused-address whale (no P2PK involved). Flow data cannot tell a "
        "reused address from a fresh one, so it lands in the hashed-script series.",
        {"hashed_10y": 6_000.0},
        1,
    ),
    Attack(
        "mimicry",
        "Spread thefts across every old-coin series in proportion to normal traffic.",
        {"p2pk_10y": 6.0, "hashed_10y": 215.0, "hashed_5_10y": 450.0},
        120,
    ),
]


def inject(flows: pd.DataFrame, attack: Attack, start: int) -> pd.DataFrame:
    out = flows.copy()
    end = min(start + attack.days, len(out))
    for series, btc in attack.per_day.items():
        if series not in out.columns:
            continue
        out.iloc[start:end, out.columns.get_loc(series)] += btc
    return out


def alarm_episodes(alarms: pd.Series) -> int:
    """Runs of consecutive alarm days count once: an analyst opens one incident, not five."""
    a = alarms.to_numpy().astype(bool)
    return int(a[0] + (a[1:] & ~a[:-1]).sum()) if len(a) else 0


def benchmark(
    flows: pd.DataFrame,
    detectors: list,
    train_days: int = 730,
    trials: int = 20,
    horizon: int = 60,
    alarms_per_year: float = 2.0,
    seed: int = 0,
) -> pd.DataFrame:
    """CanaryBench: calibrate on the first ``train_days`` clean days, then inject each scenario
    at ``trials`` random start dates in the rest and record whether, and when, it is caught."""
    rng = np.random.default_rng(seed)
    clean, test = flows.iloc[:train_days], flows
    rows = []
    for det in detectors:
        det.calibrate(clean, alarms_per_year)
        base_alarms = det.alarms(test).iloc[train_days:]
        fa_per_year = alarm_episodes(base_alarms) / (len(base_alarms) / 365)
        starts = rng.integers(train_days + 30, len(flows) - horizon, trials)
        for atk in SCENARIOS:
            delays, lost = [], []
            for s in starts:
                hit = det.alarms(inject(test, atk, int(s))).iloc[s : s + horizon]
                # an alarm that was already there without the attack does not count
                hit = hit & ~base_alarms.reindex(hit.index, fill_value=False)
                if hit.any():
                    d = int(np.argmax(hit.to_numpy()))
                    delays.append(d)
                    lost.append(sum(atk.per_day.values()) * min(d + 1, atk.days))
                else:
                    lost.append(atk.total_btc() if atk.days <= horizon else np.nan)
            rows.append(
                {
                    "detector": det.name,
                    "scenario": atk.name,
                    "detection_rate": len(delays) / trials,
                    "median_days_to_detect": float(np.median(delays)) if delays else np.nan,
                    "median_btc_lost_before_alarm": float(np.nanmedian(lost))
                    if not np.all(np.isnan(lost))
                    else np.nan,
                    "attack_btc": atk.total_btc(),
                    "false_alarms_per_year": fa_per_year,
                }
            )
    return pd.DataFrame(rows)


def explain_alarm(flows: pd.DataFrame, day: pd.Timestamp, window: int = 90) -> dict:
    """Evidence for one day: which series moved, by how much versus its normal level."""
    z = _rolling_robust_z(flows, window).loc[day]
    past = flows.loc[:day].iloc[-window - 1 : -1]
    return {
        "day": str(pd.Timestamp(day).date()),
        "series": {
            c: {
                "btc": round(float(flows.at[day, c]), 2),
                "median_btc": round(float(past[c].median()), 2),
                "robust_z": round(float(z[c]), 2),
            }
            for c in flows.columns
        },
        "driver": str(z.idxmax()),
    }
