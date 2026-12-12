import numpy as np
import pandas as pd
import pytest

from qcanary.canary import (
    SCENARIOS,
    IsolationForestDetector,
    RobustZDetector,
    alarm_episodes,
    benchmark,
    inject,
)
from qcanary.migration import MigrationPlan, capacity_table, migration_days
from qcanary.observatory import flows_from_long
from qcanary.qday import QDayAssumptions, cdf, simulate, summary
from qcanary.synthetic import synthetic_cohorts, synthetic_flows


@pytest.fixture(scope="module")
def flows():
    return synthetic_flows(days=3 * 365)


def test_detector_has_no_lookahead(flows):
    det = RobustZDetector().calibrate(flows.iloc[:500])
    full = det.score(flows)
    cut = det.score(flows.iloc[:800])
    pd.testing.assert_frame_equal(full.iloc[:800], cut)


def test_smash_and_grab_is_caught_same_day(flows):
    det = RobustZDetector().calibrate(flows.iloc[:730])
    atk = next(a for a in SCENARIOS if a.name == "smash-and-grab")
    hit = det.alarms(inject(flows, atk, 900))
    assert hit.iloc[900]


def test_benchmark_runs(flows):
    res = benchmark(flows, [RobustZDetector(), IsolationForestDetector()], trials=3)
    assert set(res["scenario"]) == {a.name for a in SCENARIOS}
    assert res["detection_rate"].between(0, 1).all()


def test_alarm_episodes():
    assert alarm_episodes(pd.Series([False, True, True, False, True])) == 2


def test_migration_more_blockspace_is_faster():
    c = synthetic_cohorts()
    slow = migration_days(c, MigrationPlan(blockspace_share=0.1))
    fast = migration_days(c, MigrationPlan(blockspace_share=1.0))
    assert fast["days_all"] == pytest.approx(slow["days_all"] / 10)
    assert fast["days_90pct_value"] < fast["days_all"]


def test_pq_signatures_cut_capacity():
    t = capacity_table().set_index("scheme")
    assert t.loc["ML-DSA-44", "vs_ecdsa"] < 0.3
    assert t.loc["SLH-DSA-128s", "tx_weight_wu"] > t.loc["ML-DSA-44", "tx_weight_wu"]


def test_qday_monotone_and_sensitive():
    base = simulate(QDayAssumptions(samples=4000))
    c = cdf(base)["p_qday_by_year"].to_numpy()
    assert np.all(np.diff(c) >= 0)
    harder = simulate(QDayAssumptions(samples=4000, requirement_median=5_000_000))
    assert summary(harder)["p_by_2035"] < summary(base)["p_by_2035"]


def test_flows_from_long():
    long = pd.DataFrame(
        {
            "day": ["2025-01-01", "2025-01-01", "2025-01-03"],
            "script_type": ["pubkey", "pubkeyhash", "pubkey"],
            "age_bucket": [">=10y", "5-10y", ">=10y"],
            "n_inputs": [1, 3, 2],
            "btc": [50.0, 10.0, 100.0],
        }
    )
    w = flows_from_long(long)
    assert len(w) == 3 and w.loc["2025-01-02", "p2pk_10y"] == 0
    assert w["hashed_5_10y"].sum() == 10
