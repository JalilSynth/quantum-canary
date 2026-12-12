"""Monte Carlo of "Q-day": the year a quantum computer breaks secp256k1, and what is exposed then.

The model is deliberately small and every assumption is a parameter you can change in the demo:

* **Requirement.** Physical qubits needed to run Shor on 256-bit ECDLP in hours or less. The 2026
  Google estimate (Babbush, Gidney, Boneh et al., arXiv:2603.28846) is under 500k physical
  qubits at a 1e-3 error rate; the default is a log-normal around that, wide on both sides.
* **Algorithmic progress.** Requirements keep falling (RSA-2048 went from 20M to under 1M physical
  qubits between 2019 and 2025). Each path draws a yearly reduction rate.
* **Hardware.** Today's best fast-clock machine and its doubling time, both uncertain, plus a
  chance that scaling stalls for good.

Q-day for one path is the first year in which hardware meets the requirement. This is a
scenario tool, not a prediction: the point is to show how the answer moves with the inputs.

P vs NP is not part of it. Breaking ECDSA needs Shor's algorithm (in BQP); a proof that P = NP is
neither expected nor required, and the hash functions Bitcoin uses would be the bigger worry if it
came.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class QDayAssumptions:
    start_year: int = 2026
    horizon_year: int = 2050
    requirement_median: float = 500_000  # physical qubits, 2026 estimate
    requirement_spread: float = 1.0  # log-sd (natural log)
    algo_gain_low: float = 0.0  # yearly fractional reduction of the requirement
    algo_gain_high: float = 0.20
    hw_qubits_median: float = 1_500  # best fast-clock machine today, physical qubits
    hw_qubits_spread: float = 0.6
    doubling_years_low: float = 0.9
    doubling_years_high: float = 3.0
    stall_probability: float = 0.15  # scaling stops for good on this path
    samples: int = 20_000
    seed: int = 0


def simulate(a: QDayAssumptions | None = None) -> np.ndarray:
    """Q-day year per sample; ``np.inf`` when it does not happen by the horizon."""
    a = a or QDayAssumptions()
    rng = np.random.default_rng(a.seed)
    n = a.samples
    req0 = a.requirement_median * rng.lognormal(0, a.requirement_spread, n)
    gain = rng.uniform(a.algo_gain_low, a.algo_gain_high, n)
    hw0 = a.hw_qubits_median * rng.lognormal(0, a.hw_qubits_spread, n)
    doubling = rng.uniform(a.doubling_years_low, a.doubling_years_high, n)
    stall_year = np.where(
        rng.random(n) < a.stall_probability,
        rng.uniform(a.start_year, a.horizon_year, n),
        np.inf,
    )
    years = np.arange(a.start_year, a.horizon_year + 1)
    t = years - a.start_year
    eff_t = np.minimum(years[None, :], stall_year[:, None]) - a.start_year
    hw = hw0[:, None] * 2.0 ** (eff_t / doubling[:, None])
    req = req0[:, None] * (1 - gain[:, None]) ** t[None, :]
    ok = hw >= req
    first = np.where(ok.any(axis=1), years[np.argmax(ok, axis=1)], np.inf)
    return first


def cdf(qday: np.ndarray, a: QDayAssumptions | None = None) -> pd.DataFrame:
    a = a or QDayAssumptions()
    years = np.arange(a.start_year, a.horizon_year + 1)
    p = [(qday <= y).mean() for y in years]
    return pd.DataFrame({"year": years, "p_qday_by_year": p})


def summary(qday: np.ndarray) -> dict[str, float]:
    finite = qday[np.isfinite(qday)]

    def q(p: float) -> float:
        # quantile over all paths, treating "never" as +inf
        v = np.quantile(np.where(np.isfinite(qday), qday, 9999), p)
        return float(v) if v < 9999 else float("inf")

    return {
        "p_by_2030": float((qday <= 2030).mean()),
        "p_by_2035": float((qday <= 2035).mean()),
        "p_by_2040": float((qday <= 2040).mean()),
        "p_never_by_horizon": float(1 - len(finite) / len(qday)),
        "median_year": q(0.5),
        "p10_year": q(0.1),
    }


@dataclass(frozen=True)
class MigrationScenario:
    start_year: int = 2029  # soft fork (e.g. BIP-360 P2MR) activates
    yearly_migration_rate: float = 0.35  # share of still-exposed, *active* coins moved per year
    lost_share_of_dormant: float = 0.8  # dormant >= 10y coins whose keys are probably lost


def value_at_risk(
    qday: np.ndarray, exposed_btc: float, dormant_exposed_btc: float, m: MigrationScenario
) -> pd.DataFrame:
    """BTC still exposed at Q-day under a migration scenario, as a distribution over paths.

    Lost coins never migrate, so ``dormant_exposed_btc * lost_share_of_dormant`` is a floor that
    only a freeze (BIP-361 style) or a "digital salvage" policy can remove.
    """
    stuck = dormant_exposed_btc * m.lost_share_of_dormant
    active = exposed_btc - stuck
    years_migrating = np.clip(np.where(np.isfinite(qday), qday, np.nan) - m.start_year, 0, None)
    remaining_active = active * (1 - m.yearly_migration_rate) ** years_migrating
    at_risk = stuck + remaining_active
    return pd.DataFrame({"qday": qday, "btc_at_risk": at_risk})


def assumptions_dict(a: QDayAssumptions) -> dict:
    return asdict(a)
