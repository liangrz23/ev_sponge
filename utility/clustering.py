from __future__ import annotations

from multiprocessing import get_context

import numpy as np


def wasserstein_distances(X, centers, chunk: int = 2000) -> np.ndarray:
    K = X.shape[1]
    cx, cc = np.cumsum(X, axis=1), np.cumsum(centers, axis=1)
    out = np.empty((len(X), len(centers)))
    for s in range(0, len(X), chunk):
        out[s:s + chunk] = np.abs(cx[s:s + chunk, None, :] - cc[None]).sum(axis=2) / K
    return out


def _barycenter(args):
    import ot
    members, cost, reg = args
    return ot.bregman.barycenter(members.T, cost, reg=reg)


def _random_init(X, n_center):
    return X[np.random.choice(len(X), n_center, replace=False)].copy()


def wasserstein_clustering(history, n_center: int, reg: float = 5e-3, max_iter: int = 1000,
                           workers: int = 4, log=print):
    X = np.asarray(history, dtype=np.float64)
    K = X.shape[1]
    cost = np.abs(np.arange(K)[:, None] - np.arange(K)[None, :]) / K
    centers = _random_init(X, n_center)
    assign = None
    for it in range(max_iter):
        new = np.argmin(wasserstein_distances(X, centers), axis=1)
        n_changed = len(X) if assign is None else int(np.sum(new != assign))
        log(f"clustering iteration {it}: {n_changed} assignments changed")
        if n_changed == 0:
            break
        assign = new
        members = {c: X[assign == c] for c in np.unique(assign)}
        with get_context("fork").Pool(workers) as pool:
            bary = pool.map(_barycenter, [(m, cost, reg) for m in members.values()])
        for c, b in zip(members, bary):
            centers[c] = b
    return centers, assign


def l2_kmeans(history, n_center: int, max_iter: int = 1000, log=print):
    X = np.asarray(history, dtype=np.float64)
    centers = _random_init(X, n_center)
    assign = None
    for it in range(max_iter):
        sq = np.sum(X ** 2, 1, keepdims=True) + np.sum(centers ** 2, 1)[None] - 2 * X @ centers.T
        new = np.argmin(sq, axis=1)
        n_changed = len(X) if assign is None else int(np.sum(new != assign))
        log(f"K-means iteration {it}: {n_changed} assignments changed")
        if n_changed == 0:
            break
        assign = new
        for c in np.unique(assign):
            centers[c] = X[assign == c].mean(axis=0)
    return centers, assign
