import asyncio

import numpy as np
import pytest

from swarm_forecast.agents import Board, Habits, OverconfidentAgent, StatAgent
from swarm_forecast.data import make_series
from swarm_forecast.experiment import TEAM4, main
from swarm_forecast.forecasters import SKILLS, seasonal_naive, wape
from swarm_forecast.topologies import solo, swarm, vote

H = 8


def test_every_skill_returns_h_finite_values():
    y = make_series(1, seed=3)[0]
    for name, f in SKILLS.items():
        out = f(y, H)
        assert out.shape == (H,) and np.isfinite(out).all(), name


def test_seasonal_naive_is_exact_on_pure_seasonality():
    t = np.arange(156)
    y = 100 + 10 * np.sin(2 * np.pi * t / 52)
    assert wape(y[-H:], seasonal_naive(y[:-H], H)) < 1e-9


def test_swarm_costs_more_than_vote_and_both_beat_worst_member():
    y = make_series(1, seed=5)[0]
    train, test = y[:-H], y[-H:]
    v, s = vote(TEAM4, train, H), swarm(TEAM4, train, H)
    assert s.cost > v.cost
    worst = max(wape(test, m) for m in v.members)
    assert wape(test, v.forecast) <= worst and wape(test, s.forecast) <= worst


def test_cost_is_reset_between_runs():
    y = make_series(1, seed=1)[0]
    assert solo(TEAM4[0], y, H).cost == solo(TEAM4[0], y, H).cost


def test_verification_filters_a_bluffer():
    y = make_series(1, seed=2)[0]
    honest = StatAgent("A", ["holt_winters", "fourier"])
    bluffer = OverconfidentAgent("E", ["naive"])
    own = honest.solve(y, H)
    board = Board()
    board.post(own)
    board.post(bluffer.solve(y, H))
    checked = honest.revise(y, H, own, board)
    assert checked.note == "combined 1 answers"           # bluffer rejected after re-checking
    trusting = StatAgent("A", ["holt_winters", "fourier"], habits=Habits(verify_independently=False))
    fooled = trusting.revise(y, H, trusting.solve(y, H), board)
    assert fooled.note == "combined 2 answers"


def test_all_silent_swarm_equals_independent_answers():
    y = make_series(1, seed=4)[0]
    s = swarm(TEAM4, y, H, p_silent=1.0)
    assert s.silent == 4
    assert np.allclose(s.forecast, np.median(s.members, axis=0))


def test_quick_experiment_writes_results(tmp_path):
    out = tmp_path / "r.md"
    main(["--quick", "--out", str(out)])
    text = out.read_text()
    assert "Topologies" in text and "confidently wrong" in text


def test_llm_agent_offline():
    pytest.importorskip("pydantic_ai")
    from pydantic_ai.models.test import TestModel

    from swarm_forecast.llm_agent import LLMAgent

    y = make_series(1, seed=6)[0]
    a = LLMAgent("L", model=TestModel())
    own = asyncio.run(a.solve(y, H))
    assert own.method in SKILLS and own.forecast.shape == (H,)
    board = Board()
    board.post(own)
    board.post(TEAM4[0].solve(y, H))
    rev = asyncio.run(a.revise(y, H, own, board))
    assert rev.forecast.shape == (H,) and a.cost > 0
