
from __future__ import annotations

import random
from typing import Callable, List, Sequence, Tuple

import numpy as np
from scipy import stats

from . import common as cm

N_BIN = cm.N_BIN
CONSUMPTION_RATE = cm.CONSUMPTION_RATE
D_K = (N_BIN - 1) / N_BIN
FILL_VALUE = 0.994
JITTER = 0.01


def bin_index(values) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    return np.minimum(np.rint(v * N_BIN).astype(np.int64), N_BIN - 1)


def histogram(values) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    return np.bincount(bin_index(v), minlength=N_BIN).astype(np.float64) / len(v)


def wasserstein(p, q) -> float:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    assert p.ndim == 1 and p.shape == q.shape and p.size >= 2
    for v in (p, q):
        assert np.isfinite(v).all() and v.min() >= -1e-12
        assert abs(v.sum() - 1.0) <= 1e-9
    return float(np.abs(np.cumsum(p - q)[:-1]).sum() / p.size)


def greedy_match(sorted_vals: List[float], sorted_ids: List[int],
                 targets: Sequence[float]) -> Tuple[List[int], float]:
    m = len(targets)
    order = sorted(range(m), key=targets.__getitem__)
    matched = [-1] * m
    cost = 0.0
    i = 0
    for j in order:
        tgt = targets[j]
        if i >= len(sorted_vals):
            i = len(sorted_vals) - 1
        min_diff = abs(sorted_vals[i] - tgt)
        while i + 1 < len(sorted_vals) and abs(sorted_vals[i + 1] - tgt) <= min_diff:
            min_diff = abs(sorted_vals[i + 1] - tgt)
            i += 1
        while i >= 1 and abs(sorted_vals[i - 1] - tgt) <= min_diff + 1e-6:
            i -= 1
            min_diff = abs(sorted_vals[i] - tgt)
        matched[j] = sorted_ids[i]
        cost += min_diff
        del sorted_vals[i]
        del sorted_ids[i]
    return matched, cost


def sort_entries(vals: List[float], ids: List[int]) -> Tuple[List[float], List[int]]:
    order = sorted(range(len(vals)), key=vals.__getitem__)
    return [vals[i] for i in order], [ids[i] for i in order]


def labelled_forward_step(vals: List[float], ids: List[int],
                          rec_pre: Sequence[float], rec_post: Sequence[float],
                          uniform: Callable[[float, float], float] = random.uniform):
    sv, si = sort_entries(vals, ids)
    matched, cost = greedy_match(sv, si, rec_pre)
    new_vals = [max(0, s - CONSUMPTION_RATE - uniform(-JITTER, JITTER)) for s in sv]
    new_vals += list(rec_post)
    new_ids = si + matched
    return new_vals, new_ids, matched, cost


def fill_or_cut(vals: List[float], origins: List[int], n: int):
    order = sorted(range(len(vals)), key=vals.__getitem__)
    sv = [vals[i] for i in order]
    so = [origins[i] for i in order]
    n_raw = len(sv)
    if n_raw < n:
        n_added = n - n_raw
        sv = sv + [FILL_VALUE] * n_added
        so = so + [-1] * n_added
        cut_idx: List[int] = []
    else:
        n_added = 0
        cut_idx = order[n:]
        sv = sv[:n]
        so = so[:n]
    return sv, so, n_added, cut_idx


def mean_ci(values, level: float = 0.95):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=np.float64)
    j = len(v)
    if j == 0:
        return float("nan"), float("nan"), 0
    mean = float(v.mean())
    if j == 1:
        return mean, float("nan"), 1
    sd = float(v.std(ddof=1))
    half = float(stats.t.ppf(0.5 + level / 2, j - 1) * sd / np.sqrt(j))
    return mean, half, j
