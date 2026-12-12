import pandas as pd
import pytest

from qcanary.exposure import attack_targets, by_script_type, headline, to_cohorts
from qcanary.synthetic import synthetic_cohorts
from qcanary.taxonomy import Exposure, classify


@pytest.mark.parametrize(
    ("script", "spent", "expected"),
    [
        ("pubkey", False, Exposure.ALWAYS),
        ("p2tr", False, Exposure.ALWAYS),
        ("multisig", False, Exposure.ALWAYS),
        ("p2pkh", False, Exposure.HIDDEN),
        ("p2pkh", True, Exposure.REUSED),
        ("witness_v0_keyhash", True, Exposure.REUSED),
        ("p2wsh", False, Exposure.HIDDEN),
        ("nulldata", True, Exposure.NONE),
    ],
)
def test_classify(script, spent, expected):
    assert classify(script, spent) == expected


def test_to_cohorts_and_headline():
    utxos = pd.DataFrame(
        {
            "address": ["a", "b", "c", "d"],
            "script_type": ["p2pk", "p2pkh", "p2pkh", "p2tr"],
            "value_btc": [50.0, 1.0, 2.0, 0.5],
            "created_year": [2009, 2015, 2015, 2023],
            "address_has_spent": [False, True, False, False],
            "dormant_years": [17.0, 2.0, 9.0, 0.5],
        }
    )
    h = headline(to_cohorts(utxos))
    assert h["supply_btc"] == pytest.approx(53.5)
    assert h["exposed_btc"] == pytest.approx(51.5)  # p2pk + reused p2pkh + taproot
    assert h["dormant_exposed_btc"] == pytest.approx(50.0)


def test_synthetic_matches_published_aggregates():
    h = headline(synthetic_cohorts())
    assert h["exposed_btc"] == pytest.approx(6_556_500, rel=1e-6)
    assert h["p2pk_btc"] == pytest.approx(1_690_000, rel=1e-6)
    assert h["reused_exposed_btc"] == pytest.approx(4_690_000, rel=1e-6)
    assert 0.30 < h["exposed_share"] < 0.35


def test_reports_shape():
    c = synthetic_cohorts()
    t = by_script_type(c)
    assert t.loc["P2PK", "exposed_share"] == pytest.approx(1.0)
    targets = attack_targets(c)
    assert (targets["exposure"].isin(["always", "reused"])).all()
    assert targets["btc_per_utxo"].is_monotonic_decreasing


def test_validate_rejects_unknown_exposure():
    bad = synthetic_cohorts().head(3).assign(exposure="maybe")
    with pytest.raises(ValueError):
        headline(bad)
