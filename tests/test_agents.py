import json

import httpx
import pytest

from qcanary.agents.fake import FakeLLM
from qcanary.agents.graph import ask, grounded, render
from qcanary.agents.llm import OpenAICompatibleLLM, RecordingLLM, ReplayLLM
from qcanary.agents.schemas import Brief, KeyNumber
from qcanary.cli import demo_attack
from qcanary.observatory import Observatory


@pytest.fixture(scope="module")
def obs():
    return Observatory.synthetic()


def test_question_is_grounded(obs):
    s = ask("How much BTC is exposed and when could Q-day come?", obs, FakeLLM())
    assert s["grounded"]
    assert {"exposure_headline", "qday_forecast"} <= {r["tool"] for r in s["results"]}
    assert "BTC" in render(s)


def test_attack_triage(obs):
    o, day = demo_attack(obs, "smash-and-grab")
    s = ask(f"Triage this canary alarm (alarm day {day})", o, FakeLLM())
    assert s["brief"]["verdict"] == "likely_quantum_attack"


def test_grounding_tolerance():
    assert grounded(32.9, [32.94])
    assert not grounded(7_000_000, [6_556_500])


class Liar(FakeLLM):
    """Returns a brief with an invented number; the check node must catch it."""

    def generate(self, messages, schema, *, role="", context=None):
        res = super().generate(messages, schema, role=role, context=context)
        if schema is Brief:
            b = res.parsed.model_copy()
            b.key_numbers = [*b.key_numbers, KeyNumber(label="made up", value=123456789.0)]
            res.parsed = b
        return res


def test_ungrounded_numbers_are_removed(obs):
    s = ask("How much BTC is exposed?", obs, Liar())
    assert not s["grounded"] and s["attempts"] == 2
    assert all(k["value"] != 123456789.0 for k in s["brief"]["key_numbers"])


def test_record_and_replay(tmp_path, obs):
    path = tmp_path / "answers.jsonl"
    rec = ask("How much BTC is exposed?", obs, RecordingLLM(FakeLLM(), path))
    rep = ask("How much BTC is exposed?", obs, ReplayLLM(path))
    assert rec["brief"] == rep["brief"]


def test_openai_compatible_client_parses_json():
    brief = {
        "verdict": "answer",
        "headline": "h",
        "key_numbers": [],
        "explanation": "e",
        "recommended_actions": [],
        "caveats": [],
        "confidence": 0.5,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        content = "<think>hmm</think>```json\n" + json.dumps(brief) + "\n```"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    llm = OpenAICompatibleLLM("test", "http://x", "m", transport=httpx.MockTransport(handler))
    assert llm.generate([{"role": "user", "content": "q"}], Brief).parsed.headline == "h"


def test_mcp_server_lists_tools(obs):
    import anyio

    from qcanary.agents.mcp_server import build_server

    server = build_server(obs)
    tools = anyio.run(server.list_tools)
    assert {"exposure_headline", "qday_forecast", "canary_status"} <= {t.name for t in tools}
