"""Run the three studies and write results/RESULTS.md.

    python -m swarm_forecast.experiment            # 60 series, ~1 minute
    python -m swarm_forecast.experiment --quick    # 15 series
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from .agents import Habits, OverconfidentAgent, StatAgent
from .data import make_series
from .forecasters import SKILLS, wape
from .topologies import solo, swarm, vote

H = 8  # forecast 8 weeks ahead

# Four agents with different skills and different validation windows.
TEAM4 = [
    StatAgent("A", ["seasonal_naive", "holt_winters"], val_offset=0),
    StatAgent("B", ["fourier", "ses"], val_offset=4),
    StatAgent("C", ["holt_damped", "moving_average"], val_offset=8),
    StatAgent("D", ["holt_winters", "fourier", "drift"], val_offset=12),
]
TEAM8 = TEAM4 + [replace(a, name=a.name + "2", val_offset=a.val_offset + 2) for a in TEAM4]
GENERALIST = StatAgent("solo", list(SKILLS), val_offset=0)                  # knows every method
SERIAL = StatAgent("serial", list(SKILLS), val_offset=0, n_windows=4)       # spends extra budget on deeper self-checking


def evaluate(series, run):
    errs, costs, extra = [], [], []
    for y in series:
        train, test = y[:-H], y[-H:]
        r = run(train)
        errs.append(wape(test, r.forecast))
        costs.append(r.cost)
        extra.append(r)
    return float(np.mean(errs)), float(np.mean(costs)), extra


def study_topologies(series):
    rows = []
    for name, run in [
        ("Solo generalist (picks best method)", lambda y: solo(GENERALIST, y, H)),
        ("Solo serial (checks 4 windows instead of 2)", lambda y: solo(SERIAL, y, H)),
        ("Vote@4 (independent, median)", lambda y: vote(TEAM4, y, H)),
        ("Swarm@4 (shared board)", lambda y: swarm(TEAM4, y, H)),
        ("Vote@8", lambda y: vote(TEAM8, y, H)),
        ("Swarm@8", lambda y: swarm(TEAM8, y, H)),
    ]:
        e, c, _ = evaluate(series, run)
        rows.append((name, e, c))
    return rows


def study_silence(series):
    rows = []
    for p in (0.0, 0.37, 0.84):
        rng = np.random.default_rng(1)
        e, c, ex = evaluate(series, lambda y: swarm(TEAM4, y, H, p_silent=p, rng=rng))
        rows.append((p, e, np.mean([r.silent for r in ex]) / len(TEAM4)))
    return rows


def study_habits(series):
    rows = []
    for label, habits in [
        ("All habits on", Habits()),
        ("No independent verification (trust claimed errors)", Habits(verify_independently=False)),
        ("Agree blindly (average everyone)", Habits(never_agree_blindly=False)),
    ]:
        team = [replace(a, habits=habits) for a in TEAM4]
        e, c, _ = evaluate(series, lambda y: swarm(team, y, H))
        rows.append((label, e, c))
    return rows


def study_bluffer(series):
    """Add one agent with a weak method that claims a tiny error. Which setups get fooled?"""
    bluffer = OverconfidentAgent("E", ["naive"], val_offset=0)
    rows = []
    for label, run in [
        ("Vote@5 (median)", lambda y: vote(TEAM4 + [bluffer], y, H)),
        ("Swarm@5, all habits", lambda y: swarm(TEAM4 + [bluffer], y, H)),
        ("Swarm@5, trust claimed errors", lambda y: swarm([replace(a, habits=Habits(verify_independently=False))
                                                           for a in TEAM4 + [bluffer]], y, H)),
    ]:
        e, c, _ = evaluate(series, run)
        rows.append((label, e, c))
    return rows


def study_paradox(series):
    """Clones of the best individual vs a diverse team: individual skill vs teamwork."""
    best_solo = min(TEAM4, key=lambda a: evaluate(series, lambda y: solo(a, y, H))[0])
    clones = [replace(best_solo, name=f"clone{i}") for i in range(4)]
    rows = []
    for label, team in [("Diverse team (A, B, C, D)", TEAM4), (f"4 clones of the best individual ({best_solo.name})", clones)]:
        member_err = np.mean([evaluate(series, lambda y, a=a: solo(a, y, H))[0] for a in team])
        team_err, _, _ = evaluate(series, lambda y: swarm(team, y, H))
        rows.append((label, member_err, team_err))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results/RESULTS.md")
    a = ap.parse_args(argv)
    series = make_series(15 if a.quick else 60, seed=0)
    md = [f"# Results ({len(series)} synthetic weekly series, {H}-week horizon, metric: WAPE, lower is better)", ""]

    t = study_topologies(series)
    base = t[0][1]
    md += ["## 1. Topologies", "", "| Setup | WAPE | vs solo | Cost (fits / series) |", "|---|---|---|---|"]
    md += [f"| {n} | {e:.3f} | {100 * (e - base) / base:+.1f}% | {c:.0f} |" for n, e, c in t]

    s = study_silence(series)
    md += ["", "## 2. Silent agents (Swarm@4)", "", "| P(agent stays silent) | Silent share observed | WAPE |", "|---|---|---|"]
    md += [f"| {p:.0%} | {obs:.0%} | {e:.3f} |" for p, e, obs in s]

    hb = study_habits(series)
    md += ["", "## 3. Which study-group habits matter (Swarm@4)", "", "| Habits | WAPE | Cost |", "|---|---|---|"]
    md += [f"| {n} | {e:.3f} | {c:.0f} |" for n, e, c in hb]

    bl = study_bluffer(series)
    md += ["", "## 4. A confidently wrong teammate", "",
           "Agent E only knows the naive method but reports a backtest error 5x better than its real one.", "",
           "| Setup | WAPE | Cost |", "|---|---|---|"]
    md += [f"| {n} | {e:.3f} | {c:.0f} |" for n, e, c in bl]

    px = study_paradox(series)
    md += ["", "## 5. Better individuals ≠ better team", "", "| Team | Avg member WAPE (alone) | Team WAPE (swarm) |", "|---|---|---|"]
    md += [f"| {n} | {m:.3f} | {e:.3f} |" for n, m, e in px]

    text = "\n".join(md) + "\n"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
