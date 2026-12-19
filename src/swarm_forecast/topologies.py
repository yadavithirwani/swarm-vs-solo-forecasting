"""Ways to organise agents: solo, serial solo, majority vote, and a swarm on a shared board."""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from .agents import Board, StatAgent


@dataclass
class Result:
    forecast: np.ndarray
    cost: int
    members: list[np.ndarray] | None = None   # individual answers, for solo-vs-team comparisons
    silent: int = 0


def _fresh(agents):
    out = copy.deepcopy(agents)
    for a in out:
        a.cost = 0
    return out


def solo(agent: StatAgent, y, h) -> Result:
    a = _fresh([agent])[0]
    p = a.solve(y, h)
    return Result(p.forecast, a.cost, [p.forecast])


def vote(agents: list[StatAgent], y, h) -> Result:
    """Independent answers, no communication, element-wise median (forecasting's 'majority vote')."""
    ags = _fresh(agents)
    posts = [a.solve(y, h) for a in ags]
    return Result(np.median([p.forecast for p in posts], axis=0), sum(a.cost for a in ags), [p.forecast for p in posts])


def swarm(agents: list[StatAgent], y, h, p_silent: float = 0.0, rng: np.random.Generator | None = None) -> Result:
    """Round 1: everyone solves and (maybe) posts. Round 2: everyone reads the board, checks, revises.
    Team answer: median of the revised answers."""
    rng = rng or np.random.default_rng(0)
    ags = _fresh(agents)
    board = Board()
    own = []
    silent = 0
    for a in ags:
        p = a.solve(y, h)
        own.append(p)
        if a.habits.share and rng.random() >= p_silent:
            board.post(p)
        else:
            silent += 1
    revised = [a.revise(y, h, p, board) for a, p in zip(ags, own)]
    return Result(np.median([p.forecast for p in revised], axis=0), sum(a.cost for a in ags),
                  [p.forecast for p in own], silent)
