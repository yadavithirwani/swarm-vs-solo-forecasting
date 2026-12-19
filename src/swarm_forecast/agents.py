"""Agents, the shared message board, and the collaboration habits.

An agent has *skills* (forecasting methods it knows) and its own *validation
window* (how it checks answers). Cost is counted in model fits, the analogue of
tokens: every forecast an agent computes, including when it re-checks a peer's
claim, costs one unit per backtest window.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .forecasters import SKILLS, wape


@dataclass
class Post:
    agent: str
    method: str
    forecast: np.ndarray
    claimed_error: float           # the agent's own backtest WAPE
    note: str = ""


@dataclass
class Board:
    posts: list[Post] = field(default_factory=list)

    def post(self, p: Post) -> None:
        self.posts.append(p)

    def others(self, agent: str) -> list[Post]:
        return [p for p in self.posts if p.agent != agent]


class Agent(Protocol):
    name: str
    cost: int

    def solve(self, y: np.ndarray, h: int) -> Post: ...

    def revise(self, y: np.ndarray, h: int, own: Post, board: Board) -> Post: ...


@dataclass
class Habits:
    """The 'study group' rules. Turn them off to see what each one buys."""
    share: bool = True                   # post your answer (silent agents don't)
    verify_independently: bool = True    # re-check a peer's method on YOUR validation window before trusting it
    never_agree_blindly: bool = True     # only adopt peers that hold up on your check
    tolerance: float = 0.25              # how much worse than your own error a peer may be and still be used


@dataclass
class StatAgent:
    name: str
    skills: list[str]
    val_offset: int = 0                  # which past window this agent validates on (different agents, different checks)
    habits: Habits = field(default_factory=Habits)
    n_windows: int = 2
    cost: int = 0

    def _backtest(self, y: np.ndarray, h: int, method: str) -> float:
        errs = []
        for w in range(self.n_windows):
            end = len(y) - self.val_offset - w * h
            if end - h < 60:
                break
            train, test = y[:end - h], y[end - h:end]
            errs.append(wape(test, SKILLS[method](train, h)))
            self.cost += 1
        return float(np.mean(errs)) if errs else np.inf

    def solve(self, y: np.ndarray, h: int) -> Post:
        scored = {m: self._backtest(y, h, m) for m in self.skills}
        best = min(scored, key=scored.get)
        self.cost += 1
        return Post(self.name, best, SKILLS[best](y, h), scored[best], f"{best} backtest WAPE {scored[best]:.3f}")

    def revise(self, y: np.ndarray, h: int, own: Post, board: Board) -> Post:
        peers = board.others(self.name)
        if not peers:
            return own
        pool = [(own.forecast, own.claimed_error)]
        for p in peers:
            err = self._backtest(y, h, p.method) if self.habits.verify_independently else p.claimed_error
            if self.habits.never_agree_blindly and err > own.claimed_error * (1 + self.habits.tolerance):
                continue
            pool.append((p.forecast, err))
        w = np.array([1 / max(e, 1e-6) for _, e in pool])
        combined = np.average(np.vstack([f for f, _ in pool]), axis=0, weights=w)
        return Post(self.name, own.method, combined, own.claimed_error, f"combined {len(pool)} answers")


@dataclass
class OverconfidentAgent(StatAgent):
    """Reports a backtest error far better than it really is (the confidently wrong teammate)."""
    bluff: float = 0.2

    def solve(self, y: np.ndarray, h: int) -> Post:
        p = super().solve(y, h)
        p.claimed_error *= self.bluff
        p.note = f"{p.method}, trust me: WAPE {p.claimed_error:.3f}"
        return p
