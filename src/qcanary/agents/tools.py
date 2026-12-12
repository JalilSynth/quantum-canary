"""The tools the agent (and the MCP server) can call. Each one is a thin wrapper over
:class:`qcanary.observatory.Observatory`, with a description the model reads."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass

from qcanary.observatory import Observatory


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    fn: Callable[..., dict]

    def signature(self) -> str:
        params = inspect.signature(self.fn).parameters
        args = ", ".join(
            f"{n}={p.default!r}" if p.default is not inspect.Parameter.empty else n
            for n, p in params.items()
        )
        return f"{self.name}({args})"


def make_tools(obs: Observatory) -> dict[str, Tool]:
    tools = [
        Tool(
            "exposure_headline",
            "Exposed BTC, share of supply, P2PK, reused, Taproot, dormant.",
            obs.exposure_headline,
        ),
        Tool(
            "exposure_by_type",
            "Exposed BTC by script type (P2PK, P2PKH, P2TR, ...).",
            obs.exposure_by_type,
        ),
        Tool(
            "attack_targets",
            "Cohorts a quantum attacker would crack first (large, exposed, dormant).",
            obs.attack_targets,
        ),
        Tool(
            "classify_output",
            "Is an output of this script type exposed? script_type uses "
            "BigQuery names or p2pk/p2pkh/p2wpkh/p2sh/p2wsh/p2tr.",
            obs.classify_output,
        ),
        Tool(
            "migration_estimate",
            "Days of block space to move exposed coins to post-quantum "
            "outputs. blockspace_share in (0,1].",
            obs.migration_estimate,
        ),
        Tool(
            "pq_capacity",
            "Transaction size and throughput with each post-quantum signature scheme versus ECDSA.",
            obs.pq_capacity,
        ),
        Tool(
            "qday_forecast",
            "Monte Carlo of the year a quantum computer breaks secp256k1. "
            "Optional overrides: requirement_median, doubling_years_low, doubling_years_high, "
            "stall_probability.",
            obs.qday_forecast,
        ),
        Tool(
            "value_at_risk",
            "BTC still exposed when Q-day arrives, given when migration starts "
            "and how fast it goes.",
            obs.value_at_risk,
        ),
        Tool(
            "canary_status",
            "Is the canary alarmed? Anomaly scores of old-coin flows over the last N days.",
            obs.canary_status,
        ),
        Tool(
            "explain_alarm",
            "Per-series evidence for one day (YYYY-MM-DD): BTC moved vs normal.",
            obs.explain_alarm,
        ),
    ]
    return {t.name: t for t in tools}


def run_tool(tools: dict[str, Tool], name: str, args: dict) -> dict:
    if name not in tools:
        return {"error": f"unknown tool {name!r}"}
    fn = tools[name].fn
    allowed = set(inspect.signature(fn).parameters)
    kwargs = {k: v for k, v in (args or {}).items() if k in allowed}
    try:
        return fn(**kwargs)
    except Exception as e:  # a bad argument should not crash the graph
        return {"error": f"{type(e).__name__}: {e}"}


def tool_menu(tools: dict[str, Tool]) -> str:
    return "\n".join(f"- {t.signature()}: {t.description}" for t in tools.values())


def dump(results: list[dict]) -> str:
    return json.dumps(results, indent=1, default=str)
