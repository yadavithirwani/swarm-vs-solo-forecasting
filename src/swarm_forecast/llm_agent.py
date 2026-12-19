"""Plug an LLM into the swarm (`pip install swarm-forecast[llm]`).

The LLM doesn't output numbers directly. It reasons over the series summary and
the board, then *chooses*: which method to run, and how much weight to give each
teammate's answer. Its cost is counted in tokens instead of model fits.

    from pydantic_ai.models.test import TestModel        # offline
    agent = LLMAgent("L", model=TestModel())
    agent = LLMAgent("L", model="anthropic:claude-sonnet-5-5")   # real
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from pydantic_ai import Agent

from .agents import Board, Post
from .forecasters import SKILLS, wape

Method = Literal[tuple(SKILLS)]  # type: ignore[valid-type]


class MethodChoice(BaseModel):
    method: Method
    reason: str = Field(description="one sentence on what in the series drove the choice")


class Weights(BaseModel):
    weights: list[float] = Field(description="one non-negative weight per answer, in the order given (yours first)")
    reason: str


def describe(y: np.ndarray) -> str:
    last = np.round(y[-56:]).astype(int).tolist()
    yoy = y[-13:].mean() / max(y[-65:-52].mean(), 1e-9) - 1
    return (f"{len(y)} weekly points. Last 56 weeks: {last}. "
            f"Mean last 13w vs same period last year: {yoy:+.1%}. CV last 26w: {y[-26:].std() / max(y[-26:].mean(), 1e-9):.2f}.")


@dataclass
class LLMAgent:
    name: str
    model: object = None
    cost: int = 0                    # tokens used
    _picker: Agent = field(init=False, repr=False)
    _weigher: Agent = field(init=False, repr=False)

    def __post_init__(self):
        self._picker = Agent(self.model, output_type=MethodChoice, system_prompt=(
            "You are a demand forecaster on a team. Pick the single method most likely to forecast the next weeks well. "
            "seasonal methods need clear yearly patterns; holt_damped/drift suit trends; moving_average/ses suit noisy flat series."))
        self._weigher = Agent(self.model, output_type=Weights, system_prompt=(
            "You combine forecasts from teammates. Share early, verify independently, never agree blindly: "
            "the verified error is what YOU measured on your own holdout, trust it over the claimed error."))

    def _spend(self, result) -> None:
        u = result.usage
        self.cost += (u.input_tokens or 0) + (u.output_tokens or 0)

    async def solve(self, y: np.ndarray, h: int) -> Post:
        r = await self._picker.run(describe(y))
        self._spend(r)
        m = r.output.method
        claimed = wape(y[-h:], SKILLS[m](y[:-h], h))
        return Post(self.name, m, SKILLS[m](y, h), claimed, r.output.reason)

    async def revise(self, y: np.ndarray, h: int, own: Post, board: Board) -> Post:
        peers = board.others(self.name)
        if not peers:
            return own
        answers = [own] + peers
        lines = []
        for k, p in enumerate(answers):
            verified = wape(y[-h:], SKILLS[p.method](y[:-h], h))
            lines.append(f"{k}. {p.agent}: method={p.method}, claimed={p.claimed_error:.3f}, verified={verified:.3f}")
        r = await self._weigher.run("Answers:\n" + "\n".join(lines))
        self._spend(r)
        w = np.clip(np.array((r.output.weights + [0.0] * len(answers))[:len(answers)]), 0, None)
        if w.sum() == 0:
            w = np.ones(len(answers))
        return Post(self.name, own.method, np.average(np.vstack([p.forecast for p in answers]), axis=0, weights=w),
                    own.claimed_error, r.output.reason)
