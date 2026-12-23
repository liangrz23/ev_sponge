from __future__ import annotations

from multiprocessing import get_context

import numpy as np

from .config import SimConfig
from .offline_stats import soc_index
from .reward import reward_with_uncertainty
from .state_estimation import nearest_state, nearest_state_l2

_ARGS = None


def _state_row(i):
    centers, center_q, soc_transition, soc_charging, n_bin, N, lookup = _ARGS
    rows = [soc_index(k, n_bin) for k in range(n_bin)]
    J = soc_transition.shape[1]
    nxt = np.zeros((J, n_bin))
    chg = np.zeros((J, soc_charging.shape[2]))
    for k, frac in enumerate(centers[i]):
        nxt += frac * soc_transition[rows[k]]
        chg += frac * soc_charging[rows[k]]
    if lookup == "l2":
        F = [nearest_state_l2(nxt[j], centers) for j in range(J)]
    else:
        F = [nearest_state(nxt[j], centers, center_q) for j in range(J)]
    return i, np.array(F), chg * N


def state_transitions(cfg: SimConfig, centers, center_q, soc_transition, soc_charging,
                      lookup: str = "wasserstein", workers: int = 4):
    global _ARGS
    _ARGS = (centers, center_q, soc_transition, soc_charging, cfg.n_bin, cfg.N, lookup)
    S, J = len(centers), soc_transition.shape[1]
    F = np.zeros((S, J), dtype=np.int64)
    C = np.zeros((S, J, cfg.M))
    with get_context("fork").Pool(workers) as pool:
        for i, f, c in pool.imap_unordered(_state_row, range(S)):
            F[i], C[i] = f, c
    return F, C


def reward_matrix(cfg: SimConfig, C, demand_set):
    S, J, _ = C.shape
    G = np.zeros((S, J, len(demand_set)))
    for i in range(S):
        for k, d in enumerate(demand_set):
            G[i, :, k] = reward_with_uncertainty(cfg, cfg.lambda_array, C[i], d, cfg.uncertainty_train)
    return G


def value_iteration(F, G, H, gamma: float, n_iter: int = 500, tol: float = None, V=None, log=print):
    V = np.zeros(F.shape[0]) if V is None else V
    for it in range(n_iter):
        future = gamma * V[F]
        Q = G + np.repeat(future[:, :, np.newaxis], G.shape[2], axis=2)
        V_new = np.dot(np.max(Q, axis=1), H)
        dV = np.linalg.norm(V_new - V, ord=2)
        if it % 50 == 0:
            log(f"value iteration {it}: |dV| = {dV:.4f}")
        V = V_new
        if tol is not None and dV < tol:
            log(f"value iteration converged after {it + 1} sweeps")
            break
    return V
