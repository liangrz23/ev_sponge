from __future__ import annotations

import numpy as np

from utility.state_estimation import find_approximate_closest_vector

HORIZON = 4
N_TRAJ = 10
MAX_SPREAD_LEVELS = 2


def valid_action_indices(cfg, max_spread_levels: int = MAX_SPREAD_LEVELS) -> np.ndarray:
    step = float(cfg.lambda_set[1] - cfg.lambda_set[0])
    threshold = max_spread_levels * step + 1e-6
    return np.array([j for j, lc in enumerate(cfg.lambda_combinations) if max(lc) - min(lc) <= threshold],
                    dtype=np.int64)


class MPCPolicy:
    state_input = "estimated"

    def __init__(self, data, mode: str):
        assert mode in ("stochastic", "robust")
        self.name = "pi_stoch_mpc" if mode == "stochastic" else "pi_robust_mpc"
        self.mode = mode
        self.cfg, self.d, self.s = data.cfg, data, data.sponge
        valid = valid_action_indices(self.cfg)
        self.lam = self.cfg.lambda_array[valid]
        self.F = self.s.F[:, valid]
        self.chg = np.ascontiguousarray(data.state_charging[:, valid])
        self.revenue = np.einsum("sjm,jm->sj", self.chg, self.lam - self.cfg.fix_price)

    def _reward(self, demand):
        lo = np.array([demand[m][0] for m in range(self.cfg.M)])
        hi = np.array([demand[m][1] for m in range(self.cfg.M)])
        pf = self.cfg.punishment_factor
        below = np.maximum(0.0, lo[None, None] - self.chg) * pf
        above = np.maximum(0.0, self.chg - hi[None, None]) * pf
        return self.revenue - (below + above).sum(axis=2)

    def _q0(self, trajectory):
        V = np.zeros(self.F.shape[0])
        for t in range(HORIZON - 1, -1, -1):
            Q = self._reward(trajectory[t]) + V[self.F]
            V = Q.max(axis=1)
        return Q

    def act(self, h, distribution, demand):
        state = find_approximate_closest_vector(distribution, self.s.centers, self.s.center_quantiles)[2]
        dense = self.d.dense_demand_set
        future = np.random.choice(len(dense), size=(N_TRAJ, HORIZON - 1), p=self.s.H_dense)
        Q = np.empty((N_TRAJ, len(self.lam)))
        for i in range(N_TRAJ):
            Q[i] = self._q0([demand] + [dense[idx] for idx in future[i]])[state]
        agg = Q.mean(axis=0) if self.mode == "stochastic" else Q.min(axis=0)
        return self.lam[int(np.argmax(agg))].copy()
