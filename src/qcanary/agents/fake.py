"""Deterministic stand-in for an LLM, so tests, CI and the keyless demo run offline at $0.

It routes questions to tools with keyword rules and fills the brief from tool results with
templates. Its output is a **rules baseline**: run with ``CANARY_LLM=ollama`` or ``groq`` for a
real model, and record it with ``--record`` to replay in the public demo.
"""

from __future__ import annotations

import re

from pydantic import BaseModel

from .llm import LLMResult
from .schemas import Brief, KeyNumber, Plan, ToolCall

_ROUTES = [
    (r"alarm|alert|canary|attack|moved|anomal|alarma|ataque", ["canary_status"]),
    (r"migrat|soft fork|bip-?360|p2mr|migra", ["migration_estimate", "pq_capacity"]),
    (r"when|q-?day|year|cuándo|cuando|forecast|timeline", ["qday_forecast"]),
    (r"risk|steal|lose|value at risk|riesgo|robar", ["value_at_risk", "attack_targets"]),
    (r"type|p2pk|taproot|p2tr|reused|script|tipo", ["exposure_by_type"]),
    (r"signature|ml-dsa|slh|falcon|dilithium|sphincs|firma|size|throughput", ["pq_capacity"]),
    (r"target|whale|first|objetivo", ["attack_targets"]),
]
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")


def plan_for(question: str) -> Plan:
    q = question.lower()
    calls: list[ToolCall] = [ToolCall(name="exposure_headline")]
    for pattern, tools in _ROUTES:
        if re.search(pattern, q):
            calls += [ToolCall(name=t) for t in tools if t not in {c.name for c in calls}]
    day = _DAY.search(question)
    if day:
        calls.append(ToolCall(name="explain_alarm", args={"day": day.group(0)}))
    return Plan(rationale="keyword routing (offline rules baseline)", calls=calls[:6])


def _numbers(results: list[dict]) -> list[KeyNumber]:
    out: list[KeyNumber] = []
    wanted = {
        "exposed_btc": ("Exposed BTC", "BTC"),
        "exposed_share_pct": ("Exposed share of supply", "%"),
        "p2pk_btc": ("BTC in P2PK", "BTC"),
        "days_90pct_value": ("Days to migrate 90% of exposed value", "days"),
        "days_all": ("Days to migrate every exposed UTXO", "days"),
        "median_year": ("Median Q-day year", ""),
        "p_by_2035_pct": ("P(Q-day by 2035)", "%"),
        "median_btc_at_risk_at_qday": ("Median BTC exposed at Q-day", "BTC"),
        "max_spike_z": ("Max anomaly z-score (window)", ""),
    }
    for r in results:
        res = r.get("result", {})
        for k, (label, unit) in wanted.items():
            v = res.get(k)
            if isinstance(v, int | float) and v != float("inf") and len(out) < 8:
                out.append(KeyNumber(label=label, value=float(v), unit=unit))
    return out


def brief_for(question: str, results: list[dict]) -> Brief:
    by_tool = {r["tool"]: r.get("result", {}) for r in results}
    nums = _numbers(results)
    verdict = "answer"
    caveats = []
    src = next((v.get("source") for v in by_tool.values() if "source" in v), None)
    if src and "synthetic" in src:
        caveats.append("Numbers come from calibrated synthetic data, not a chain snapshot.")
    actions = ["Re-run with the BigQuery snapshot for chain-accurate numbers."]
    if "explain_alarm" in by_tool and "series" in by_tool["explain_alarm"]:
        ev = by_tool["explain_alarm"]
        z = {k: v["robust_z"] for k, v in ev["series"].items()}
        hot = [k for k, v in z.items() if v > 4]
        status = by_tool.get("canary_status", {})
        sustained = status.get("max_cusum", 0) > status.get("cusum_threshold", float("inf"))
        if sustained and ev["driver"].startswith("p2pk"):
            hot.append(ev["driver"])
        if "p2pk_10y" in hot or "p2pk_5_10y" in hot or len(hot) >= 2:
            verdict = "likely_quantum_attack"
            actions = [
                "Page the on-call analyst and open an incident.",
                "List the P2PK outputs spent today and check if keys share a pattern.",
                "Notify exchanges to watch deposits from the destination addresses.",
            ]
        elif hot:
            verdict = "likely_legitimate_wakeup"
            actions = ["Check whether a known entity (exchange, fund) announced a wallet move."]
        else:
            verdict = "inconclusive"
        headline = f"Alarm on {ev['day']}: driver {ev['driver']}; verdict {verdict}."
    else:
        h = by_tool.get("exposure_headline", {})
        headline = (
            f"{h.get('exposed_btc', 0):,.0f} BTC ({h.get('exposed_share_pct', 0)}% of supply) "
            "have public keys a quantum computer could attack."
        )
    expl = (
        "Coins are exposed when their public key is on chain: P2PK and Taproot always, hashed "
        "scripts once the address has spent. Tools used: " + ", ".join(by_tool) + "."
    )
    return Brief(
        verdict=verdict,
        headline=headline,
        key_numbers=nums,
        explanation=expl,
        recommended_actions=actions,
        caveats=caveats or ["Model assumptions are scenario inputs, not predictions."],
        confidence=0.6,
    )


class FakeLLM:
    name = "fake:rules"

    def generate(self, messages, schema: type[BaseModel], *, role="", context=None) -> LLMResult:
        ctx = context or {}
        if schema is Plan:
            parsed = plan_for(ctx.get("question", ""))
        elif schema is Brief:
            parsed = brief_for(ctx.get("question", ""), ctx.get("results", []))
        else:  # pragma: no cover
            raise ValueError(f"FakeLLM cannot produce {schema.__name__}")
        return LLMResult(parsed, parsed.model_dump_json(), "fake", "rules")
