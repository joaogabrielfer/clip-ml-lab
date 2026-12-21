"""Shared pure-NumPy ML & evaluation metrics (zero cross-script chain imports)."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    if isinstance(x, np.ndarray):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
    xc = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + math.exp(-xc))


def zscore_safe(x: np.ndarray, mean: np.ndarray, std: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    s = np.where(np.abs(std) < eps, 1.0, std)
    return (x - mean) / s


def _average_ranks(arr: np.ndarray) -> np.ndarray:
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    n = len(arr)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> float:
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.size < 3 or ay.size != ax.size:
        return 0.0
    rx = _average_ranks(ax)
    ry = _average_ranks(ay)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(rx, ry) / denom)


def pairwise_accuracy(
    scores: Sequence[float] | np.ndarray,
    targets: Sequence[float] | np.ndarray,
    *,
    min_gap: float = 0.0,
) -> float:
    s = np.asarray(scores, dtype=np.float64)
    t = np.asarray(targets, dtype=np.float64)
    n = len(s)
    if n < 2 or len(t) != n:
        return 0.0
    correct = 0.0
    total = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            dt = t[i] - t[j]
            if abs(dt) <= min_gap:
                continue
            ds = s[i] - s[j]
            total += 1.0
            if ds == 0.0:
                correct += 0.5
            elif (ds > 0.0) == (dt > 0.0):
                correct += 1.0
    return float(correct / total) if total > 0.0 else 0.0


def roc_auc(scores: Sequence[float] | np.ndarray, labels: Sequence[int | float] | np.ndarray) -> float:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64) > 0.5
    n_pos = int(np.sum(y))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = _average_ranks(s)
    sum_pos = float(np.sum(ranks[y]))
    return float((sum_pos - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg))
