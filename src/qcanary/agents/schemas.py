"""Structured outputs the models must return (validated with Pydantic)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    name: str = Field(description="One of the tool names listed in the prompt")
    args: dict[str, Any] = Field(default_factory=dict)


class Plan(BaseModel):
    rationale: str = Field(description="One sentence: why these tools answer the question")
    calls: list[ToolCall] = Field(min_length=1, max_length=6)


class KeyNumber(BaseModel):
    label: str
    value: float = Field(description="Copied exactly from a tool result")
    unit: str = ""


class Brief(BaseModel):
    verdict: Literal[
        "answer", "likely_quantum_attack", "likely_legitimate_wakeup", "inconclusive"
    ] = Field(description="'answer' for questions; the other three only when triaging an alarm")
    headline: str = Field(description="One sentence a busy reader can act on")
    key_numbers: list[KeyNumber] = Field(max_length=8)
    explanation: str = Field(description="Three to six sentences, plain English")
    recommended_actions: list[str] = Field(max_length=5)
    caveats: list[str] = Field(max_length=4)
    confidence: float = Field(ge=0, le=1)
