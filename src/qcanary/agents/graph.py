"""The analyst as a LangGraph state machine: plan -> act -> brief -> check (-> brief).

``check`` is a deterministic grounding test: every key number in the brief must appear in some
tool result (to within rounding). A brief that invents a number goes back to the model once with
the offending values listed; if it still fails, the numbers are dropped and the brief is flagged.
Small free models do invent numbers; this is the guard rail.
"""

from __future__ import annotations

import json
import math
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from qcanary.observatory import Observatory

from . import prompts
from .llm import LLM, llm_from_env
from .schemas import Brief, Plan
from .tools import dump, make_tools, run_tool, tool_menu


class State(TypedDict, total=False):
    question: str
    plan: dict
    results: list[dict]
    brief: dict
    feedback: str
    attempts: int
    grounded: bool
    ungrounded: list[float]
    usage: list[dict]


def _all_numbers(obj: Any) -> list[float]:
    out: list[float] = []
    if isinstance(obj, bool):
        return out
    if isinstance(obj, int | float):
        if math.isfinite(obj):
            out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            out += _all_numbers(v)
    elif isinstance(obj, list | tuple):
        for v in obj:
            out += _all_numbers(v)
    return out


def grounded(value: float, pool: list[float]) -> bool:
    for p in pool:
        tol = max(abs(p) * 0.005, 0.051)  # 0.5% or rounding to one decimal
        if abs(value - p) <= tol:
            return True
    return False


def build_graph(obs: Observatory, llm: LLM | None = None):
    llm = llm or llm_from_env()
    tools = make_tools(obs)
    menu = tool_menu(tools)

    def plan(state: State) -> State:
        msg = prompts.PLAN.format(question=state["question"], menu=menu)
        res = llm.generate(
            [{"role": "system", "content": prompts.SYSTEM}, {"role": "user", "content": msg}],
            Plan,
            role="plan",
            context={"question": state["question"]},
        )
        return {"plan": res.parsed.model_dump(), "usage": [res.usage("plan")]}

    def act(state: State) -> State:
        results = [
            {
                "tool": c["name"],
                "args": c.get("args", {}),
                "result": run_tool(tools, c["name"], c.get("args", {})),
            }
            for c in state["plan"]["calls"]
        ]
        return {"results": results}

    def brief(state: State) -> State:
        msg = prompts.BRIEF.format(
            question=state["question"],
            results=dump(state["results"]),
            feedback=state.get("feedback", ""),
        )
        res = llm.generate(
            [{"role": "system", "content": prompts.SYSTEM}, {"role": "user", "content": msg}],
            Brief,
            role="brief",
            context={"question": state["question"], "results": state["results"]},
        )
        return {
            "brief": res.parsed.model_dump(),
            "attempts": state.get("attempts", 0) + 1,
            "usage": [*state.get("usage", []), res.usage("brief")],
        }

    def check(state: State) -> State:
        pool = _all_numbers([r["result"] for r in state["results"]])
        bad = [k["value"] for k in state["brief"]["key_numbers"] if not grounded(k["value"], pool)]
        if not bad:
            return {"grounded": True, "ungrounded": []}
        if state.get("attempts", 0) < 2:
            return {
                "grounded": False,
                "ungrounded": bad,
                "feedback": f"These numbers are not in the tool results: {bad}. Use only "
                "numbers that appear in the results.",
            }
        b = dict(state["brief"])
        b["key_numbers"] = [k for k in b["key_numbers"] if grounded(k["value"], pool)]
        b["caveats"] = [*b["caveats"], f"Removed ungrounded numbers: {bad}"]
        return {"brief": b, "grounded": False, "ungrounded": bad}

    def route(state: State) -> str:
        if state.get("grounded") or state.get("attempts", 0) >= 2:
            return END
        return "brief"

    g = StateGraph(State)
    g.add_node("plan", plan)
    g.add_node("act", act)
    g.add_node("brief", brief)
    g.add_node("check", check)
    g.add_edge(START, "plan")
    g.add_edge("plan", "act")
    g.add_edge("act", "brief")
    g.add_edge("brief", "check")
    g.add_conditional_edges("check", route, {"brief": "brief", END: END})
    return g.compile()


def ask(question: str, obs: Observatory | None = None, llm: LLM | None = None) -> State:
    obs = obs or Observatory.synthetic()
    return build_graph(obs, llm).invoke({"question": question})


def fmt_number(v: float) -> str:
    """Years print as years, everything else with thousands separators."""
    if 1900 < v < 2200 and float(v).is_integer():
        return f"{v:.0f}"
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:,.1f}"


def render(state: State) -> str:
    b = state["brief"]
    lines = [f"[{b['verdict']}] {b['headline']}", ""]

    lines += [
        f"- {k['label']}: {fmt_number(k['value'])} {k['unit']}".rstrip() for k in b["key_numbers"]
    ]
    lines += ["", b["explanation"], "", "Actions:"]
    lines += [f"  * {a}" for a in b["recommended_actions"]]
    lines += ["Caveats:"] + [f"  * {c}" for c in b["caveats"]]
    lines += [
        "",
        f"tools: {', '.join(r['tool'] for r in state['results'])}"
        f" | grounded: {state.get('grounded')}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    print(json.dumps(ask("How much BTC is exposed?")["brief"], indent=1))
