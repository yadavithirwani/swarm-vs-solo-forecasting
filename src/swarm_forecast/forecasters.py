"""Small numpy forecasters. Each is `f(y, h) -> np.ndarray of length h`.

They are deliberately simple: the experiment is about how agents *collaborate*,
so each "skill" just has to be cheap, deterministic and different from the others.
"""
from __future__ import annotations

import numpy as np

M = 52  # weekly data, yearly season


def seasonal_naive(y: np.ndarray, h: int) -> np.ndarray:
    if len(y) < M:
        return naive(y, h)
    last = y[-M:]
    return np.array([last[i % M] for i in range(h)], dtype=float)


def naive(y: np.ndarray, h: int) -> np.ndarray:
    return np.full(h, float(y[-1]))


def drift(y: np.ndarray, h: int) -> np.ndarray:
    slope = (y[-1] - y[0]) / max(len(y) - 1, 1)
    return y[-1] + slope * np.arange(1, h + 1)


def moving_average(y: np.ndarray, h: int, k: int = 8) -> np.ndarray:
    return np.full(h, float(np.mean(y[-k:])))


def ses(y: np.ndarray, h: int) -> np.ndarray:
    best, best_sse = None, np.inf
    for a in (0.1, 0.3, 0.5, 0.8):
        lvl, sse = y[0], 0.0
        for v in y[1:]:
            sse += (v - lvl) ** 2
            lvl = a * v + (1 - a) * lvl
        if sse < best_sse:
            best, best_sse = lvl, sse
    return np.full(h, float(best))


def holt_damped(y: np.ndarray, h: int, phi: float = 0.9) -> np.ndarray:
    best, best_sse = None, np.inf
    for a in (0.2, 0.5, 0.8):
        for b in (0.05, 0.2):
            lvl, tr, sse = y[0], y[1] - y[0], 0.0
            for v in y[1:]:
                pred = lvl + phi * tr
                sse += (v - pred) ** 2
                new = a * v + (1 - a) * pred
                tr = b * (new - lvl) + (1 - b) * phi * tr
                lvl = new
            if sse < best_sse:
                best, best_sse = (lvl, tr), sse
    lvl, tr = best
    damp = np.cumsum(phi ** np.arange(1, h + 1))
    return lvl + damp * tr


def holt_winters(y: np.ndarray, h: int) -> np.ndarray:
    """Additive Holt-Winters with a tiny parameter grid; needs two seasons."""
    if len(y) < 2 * M:
        return seasonal_naive(y, h)
    season0 = y[:M] - y[:M].mean()
    best, best_sse = None, np.inf
    for a in (0.1, 0.4):
        for g in (0.1, 0.3):
            lvl, tr, s = y[:M].mean(), (y[M:2 * M].mean() - y[:M].mean()) / M, season0.copy()
            sse = 0.0
            for t in range(M, len(y)):
                pred = lvl + tr + s[t % M]
                sse += (y[t] - pred) ** 2
                new = a * (y[t] - s[t % M]) + (1 - a) * (lvl + tr)
                tr = 0.05 * (new - lvl) + 0.95 * tr
                s[t % M] = g * (y[t] - new) + (1 - g) * s[t % M]
                lvl = new
            if sse < best_sse:
                best, best_sse = (lvl, tr, s.copy(), len(y)), sse
    lvl, tr, s, n = best
    return np.array([lvl + (i + 1) * tr + s[(n + i) % M] for i in range(h)])


def fourier_regression(y: np.ndarray, h: int, k: int = 3) -> np.ndarray:
    n = len(y)
    t = np.arange(n + h)
    cols = [np.ones(n + h), t / n]
    for j in range(1, k + 1):
        cols += [np.sin(2 * np.pi * j * t / M), np.cos(2 * np.pi * j * t / M)]
    X = np.column_stack(cols)
    w = np.linalg.lstsq(X[:n][-3 * M:], y[-3 * M:], rcond=None)[0]
    return X[n:] @ w


SKILLS = {
    "seasonal_naive": seasonal_naive,
    "naive": naive,
    "drift": drift,
    "moving_average": moving_average,
    "ses": ses,
    "holt_damped": holt_damped,
    "holt_winters": holt_winters,
    "fourier": fourier_regression,
}


def wape(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.abs(actual - pred).sum() / max(np.abs(actual).sum(), 1e-9))


def mase(actual: np.ndarray, pred: np.ndarray, history: np.ndarray) -> float:
    scale = np.mean(np.abs(history[M:] - history[:-M])) if len(history) > M else np.mean(np.abs(np.diff(history)))
    return float(np.mean(np.abs(actual - pred)) / max(scale, 1e-9))
