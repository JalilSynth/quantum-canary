"""How long would it take Bitcoin to move exposed coins to post-quantum outputs, and what then?

Two questions, both answered from the cohort table and transaction weights (BIP-141: a block
holds 4,000,000 weight units, non-witness bytes weigh 4, witness bytes weigh 1):

1. **Migration throughput.** Every exposed UTXO must be spent once, with today's signatures, into a
   quantum-safe output (BIP-360 P2MR). How many days of block space does that need?
2. **Post-migration capacity.** Once everyone signs with ML-DSA, SLH-DSA or Falcon, transactions
   are much heavier. How many fewer payments fit in a block?

Weights are typical sizes, good to about 10%; they are parameters, not measurements.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .exposure import is_exposed, validate_cohorts
from .taxonomy import SCHEMES

BLOCK_WU = 4_000_000
BLOCKS_PER_DAY = 144
TX_OVERHEAD_WU = 42  # version, locktime, counts, segwit marker
P2MR_OUTPUT_WU = 172  # 43 non-witness bytes, same size as a Taproot output

# Weight of one input spending each script type with today's signatures (typical single-sig;
# multisig scripts assume 2-of-3).
INPUT_WU = {
    "pubkey": 4 * (41 + 73),
    "pubkeyhash": 4 * (41 + 107),
    "witness_v0_keyhash": 4 * 41 + 108,
    "scripthash": 4 * (41 + 253),
    "witness_v0_scripthash": 4 * 41 + 254,
    "witness_v1_taproot": 4 * 41 + 66,
    "multisig": 4 * (41 + 147),
}


@dataclass(frozen=True)
class MigrationPlan:
    blockspace_share: float = 0.25  # fraction of each block given to migration
    inputs_per_tx: int = 1  # batching: UTXOs of one owner consolidated per transaction
    only_exposed: bool = True  # migrate just exposed coins, or every UTXO
    min_value_btc: float = 0.0  # skip dust that is not worth migrating


def migration_weight(cohorts: pd.DataFrame, plan: MigrationPlan) -> pd.DataFrame:
    c = validate_cohorts(cohorts)
    if plan.only_exposed:
        c = c[is_exposed(c["exposure"])]
    c = c[c["script_type"].isin(INPUT_WU)]
    if plan.min_value_btc > 0:
        avg = c["btc"] / c["n_utxo"].clip(lower=1)
        c = c[avg >= plan.min_value_btc]
    per_tx_extra = (TX_OVERHEAD_WU + P2MR_OUTPUT_WU) / max(plan.inputs_per_tx, 1)
    w = c["script_type"].map(INPUT_WU) + per_tx_extra
    return c.assign(weight_wu=c["n_utxo"] * w)


def migration_days(cohorts: pd.DataFrame, plan: MigrationPlan | None = None) -> dict[str, float]:
    plan = plan or MigrationPlan()
    c = migration_weight(cohorts, plan)
    total = float(c["weight_wu"].sum())
    per_day = BLOCK_WU * BLOCKS_PER_DAY * plan.blockspace_share
    # value-first ordering: big UTXOs migrate first, so 90% of value moves well before the end
    c = c.assign(btc_per_wu=c["btc"] / c["weight_wu"]).sort_values("btc_per_wu", ascending=False)
    cum_btc = c["btc"].cumsum() / c["btc"].sum()
    cum_wu = c["weight_wu"].cumsum()
    wu_90 = float(cum_wu[cum_btc >= 0.9].iloc[0]) if len(c) else 0.0
    return {
        "utxos": int(c["n_utxo"].sum()),
        "btc": float(c["btc"].sum()),
        "weight_wu": total,
        "days_all": total / per_day,
        "days_90pct_value": wu_90 / per_day,
        "blockspace_share": plan.blockspace_share,
    }


def spend_weight(scheme: str, inputs: int = 1, outputs: int = 2) -> float:
    """Weight of a typical payment whose inputs are signed with ``scheme``."""
    s = SCHEMES[scheme]
    if s.name.startswith("ECDSA"):
        per_input = INPUT_WU["witness_v0_keyhash"]
    elif s.name.startswith("Schnorr"):
        per_input = INPUT_WU["witness_v1_taproot"]
    else:  # P2MR script-path spend: sig + pubkey + leaf script + control block in witness
        per_input = 4 * 41 + s.sig_bytes + s.pubkey_bytes + 40
    return TX_OVERHEAD_WU + inputs * per_input + outputs * P2MR_OUTPUT_WU


def capacity_table(inputs: int = 1, outputs: int = 2) -> pd.DataFrame:
    rows = []
    base = spend_weight("ECDSA (secp256k1)", inputs, outputs)
    for name, s in SCHEMES.items():
        w = spend_weight(name, inputs, outputs)
        rows.append(
            {
                "scheme": name,
                "family": s.family,
                "standard": s.standard,
                "quantum_safe": s.quantum_safe,
                "sig_bytes": s.sig_bytes,
                "pubkey_bytes": s.pubkey_bytes,
                "tx_weight_wu": w,
                "tx_vbytes": w / 4,
                "tx_per_block": BLOCK_WU / w,
                "tps": BLOCK_WU / w / 600,
                "vs_ecdsa": base / w,
            }
        )
    return pd.DataFrame(rows)
