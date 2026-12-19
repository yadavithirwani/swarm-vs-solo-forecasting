"""Synthetic weekly demand: trend, yearly seasonality, promos, level shifts, outliers, noise.

Difficulty varies by series so that no single method wins everywhere, which is
the realistic case (and the one where teamwork can matter).
"""
from __future__ import annotations

import numpy as np


def make_series(n_series: int = 60, n_weeks: int = 160, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    t = np.arange(n_weeks)
    for _ in range(n_series):
        base = rng.uniform(50, 500)
        trend = rng.choice([0, 1, -1], p=[0.4, 0.4, 0.2]) * rng.uniform(0, 0.004) * base * t
        season = rng.uniform(0, 0.35) * base * np.sin(2 * np.pi * t / 52 + rng.uniform(0, 2 * np.pi))
        y = base + trend + season
        if rng.random() < 0.35:                                  # level shift (new competitor, listing change)
            k = rng.integers(n_weeks // 2, n_weeks - 12)
            y[k:] *= rng.uniform(0.7, 1.3)
        promos = rng.random(n_weeks) < rng.uniform(0, 0.06)      # promo spikes
        y = y + promos * rng.uniform(0.2, 0.8) * base
        noise_sd = rng.uniform(0.03, 0.2) * base
        y = y + rng.normal(0, noise_sd, n_weeks)
        out.append(np.clip(y, 0, None))
    return out
