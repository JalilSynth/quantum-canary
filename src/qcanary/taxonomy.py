"""Which Bitcoin outputs a quantum computer can attack, and what post-quantum signatures cost.

Shor's algorithm recovers a private key from its *public* key. A coin is therefore exposed to a
"long-range" (at-rest) attack as soon as its public key is visible on chain:

==================  ==========================================================  =========
Script type         When is the public key visible?                             Exposure
==================  ==========================================================  =========
P2PK (``pubkey``)   Always: the key *is* the locking script (Satoshi era).      always
Bare multisig       Always: every key is in the locking script.                 always
P2TR (Taproot)      Always: the output commits to a tweaked, spendable key.     always
P2PKH / P2WPKH      After the address has spent once (key goes in the input).   if reused
P2SH / P2WSH        After a spend from that address revealed the script.        if reused
OP_RETURN, unknown  No spendable key.                                           never
==================  ==========================================================  =========

Every other coin is still exposed to a "short-range" attack: while a spend waits in the mempool its
key is public, and a fast enough machine could race the real transaction. That risk is modelled
in :mod:`qcanary.qday`, not here.

BigQuery's ``crypto_bitcoin`` dataset names the types as below; :data:`TYPE_ALIASES` maps other
spellings (Dune, Bitcoin Core ``scriptPubKey.type``) onto them.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Exposure(StrEnum):
    ALWAYS = "always"  # key in the output itself
    REUSED = "reused"  # hashed key, but the address already revealed it by spending
    HIDDEN = "hidden"  # hashed key, never revealed
    NONE = "none"  # no key at all (OP_RETURN) or unspendable


# Canonical script types (BigQuery crypto_bitcoin.outputs.type).
ALWAYS_EXPOSED = {"pubkey", "multisig", "witness_v1_taproot"}
HASHED = {"pubkeyhash", "witness_v0_keyhash", "scripthash", "witness_v0_scripthash"}
NO_KEY = {"nulldata", "nonstandard", "witness_unknown"}

TYPE_ALIASES = {
    # Bitcoin Core scriptPubKey.type
    "pubkeyhash": "pubkeyhash",
    "witness_v0_keyhash": "witness_v0_keyhash",
    "witness_v0_scripthash": "witness_v0_scripthash",
    "witness_v1_taproot": "witness_v1_taproot",
    # short names used by Dune / mempool.space / papers
    "p2pk": "pubkey",
    "p2pkh": "pubkeyhash",
    "p2sh": "scripthash",
    "p2wpkh": "witness_v0_keyhash",
    "p2wsh": "witness_v0_scripthash",
    "p2tr": "witness_v1_taproot",
    "p2ms": "multisig",
    "op_return": "nulldata",
}

LABELS = {
    "pubkey": "P2PK",
    "multisig": "Bare multisig",
    "witness_v1_taproot": "P2TR (Taproot)",
    "pubkeyhash": "P2PKH",
    "witness_v0_keyhash": "P2WPKH",
    "scripthash": "P2SH",
    "witness_v0_scripthash": "P2WSH",
    "nulldata": "OP_RETURN",
    "nonstandard": "Non-standard",
    "witness_unknown": "Unknown witness",
}


def canonical_type(script_type: str) -> str:
    t = str(script_type).strip().lower()
    return TYPE_ALIASES.get(t, t)


def classify(script_type: str, address_has_spent: bool) -> Exposure:
    """Exposure class of one unspent output.

    ``address_has_spent`` is true when any earlier transaction spent *from the same address*,
    which puts the public key (or the redeem script) on chain.
    """
    t = canonical_type(script_type)
    if t in ALWAYS_EXPOSED:
        return Exposure.ALWAYS
    if t in HASHED:
        return Exposure.REUSED if address_has_spent else Exposure.HIDDEN
    return Exposure.NONE


# ---------------------------------------------------------------------------------------------
# Signature schemes. Sizes in bytes from the standards (FIPS 204 ML-DSA, FIPS 205 SLH-DSA,
# FN-DSA/Falcon draft FIPS 206) and BIP-340 / DER-encoded ECDSA for today's Bitcoin.
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SigScheme:
    name: str
    family: str
    pubkey_bytes: int
    sig_bytes: int
    quantum_safe: bool
    standard: str


SCHEMES: dict[str, SigScheme] = {
    s.name: s
    for s in [
        SigScheme("ECDSA (secp256k1)", "elliptic curve", 33, 72, False, "SEC 2 / DER"),
        SigScheme("Schnorr (BIP-340)", "elliptic curve", 32, 64, False, "BIP-340"),
        SigScheme("FN-DSA-512 (Falcon)", "lattice", 897, 666, True, "FIPS 206 (draft)"),
        SigScheme("ML-DSA-44", "lattice", 1312, 2420, True, "FIPS 204"),
        SigScheme("ML-DSA-65", "lattice", 1952, 3309, True, "FIPS 204"),
        SigScheme("SLH-DSA-128s", "hash-based", 32, 7856, True, "FIPS 205"),
        SigScheme("SLH-DSA-128f", "hash-based", 32, 17088, True, "FIPS 205"),
    ]
}
