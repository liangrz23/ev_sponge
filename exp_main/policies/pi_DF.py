from __future__ import annotations

import numpy as np

LOW_PRICE = 25.0


class DemandFollowingPolicy:
    name = "pi_demand_follow"
    state_input = "none"

    def __init__(self, data):
        self.cfg = data.cfg
        self.avg = np.asarray(data.average_station_charging, dtype=np.float64)

    def act(self, h, distribution, demand):
        cfg = self.cfg
        lam = np.empty(cfg.M)
        for m in range(cfg.M):
            lo, hi = demand[m]
            mid = (lo + hi) * 0.5
            avg = float(self.avg[m])
            mid_min, span = 0.8 * avg, 1.2 * avg - 0.8 * avg
            alpha = float(np.clip((mid - mid_min) / span, 0.0, 1.0)) if span > 1e-8 else 0.5
            raw = cfg.lambda_max - alpha * (cfg.lambda_max - LOW_PRICE)
            lam[m] = cfg.lambda_set[int(np.argmin(np.abs(cfg.lambda_set - raw)))]
        return lam
