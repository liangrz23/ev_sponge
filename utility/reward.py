from __future__ import annotations

import numpy as np

from .config import SimConfig


def calculate_reward(cfg: SimConfig, lambda_vector, station_charging, demand):
    total_revenue, total_punishment = 0.0, 0.0
    for m in range(cfg.M):
        lo, hi = demand[m]
        charging = station_charging[m]
        if charging < lo:
            punishment = (lo - charging) * cfg.punishment_factor
        elif charging > hi:
            punishment = (charging - hi) * cfg.punishment_factor
        else:
            punishment = 0.0
        total_revenue += charging * (lambda_vector[m] - cfg.fix_price)
        total_punishment += punishment
    return total_revenue - total_punishment, total_revenue, total_punishment


def reward_with_uncertainty(cfg: SimConfig, lambda_array, station_charging, demand, uncertainty_total):
    u = uncertainty_total / cfg.M
    pf = cfg.punishment_factor
    lam = np.asarray(lambda_array, dtype=np.float64).reshape(-1, cfg.M)
    sc = np.asarray(station_charging, dtype=np.float64).reshape(-1, cfg.M)
    tot_rev = np.zeros(len(lam))
    tot_pun = np.zeros(len(lam))
    for m in range(cfg.M):
        lo, hi = demand[m]
        ch = sc[:, m]
        c1, c2 = ch - u, ch + u
        p1 = np.where(c1 < lo, (lo - c1) * pf, np.where(c1 > hi, (c1 - hi) * pf, 0.0))
        p2 = np.where(c2 < lo, (lo - c2) * pf, np.where(c2 > hi, (c2 - hi) * pf, 0.0))
        tot_rev = tot_rev + ch * (lam[:, m] - cfg.fix_price)
        tot_pun = tot_pun + (p1 + p2) / 2
    return tot_rev - tot_pun


def hour_violation(cfg: SimConfig, station_charging, demand):
    total_charging, net_revenue, total_violation, n_violation = 0.0, 0.0, 0.0, 0
    for m in range(cfg.M):
        lo, hi = demand[m]
        charging = station_charging[m]
        total_charging += charging
        net_revenue += charging * cfg.fix_price
        if charging < lo:
            penalty = (lo - charging) * cfg.punishment_factor
            total_violation += lo - charging
            n_violation += 1
        elif charging > hi:
            penalty = (charging - hi) * cfg.punishment_factor
            total_violation += charging - hi
            n_violation += 1
        else:
            penalty = 0.0
        net_revenue -= penalty
    return total_charging, net_revenue, total_violation, n_violation


class EpisodeMetrics:
    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.total_reward = self.total_revenue = self.total_punishment = 0.0
        self.total_charging, self.net_revenue, self.violation = [], [], []
        self.violation_count = 0

    def add(self, lambda_vector, station_charging, demand):
        reward, revenue, punishment = calculate_reward(self.cfg, lambda_vector, station_charging, demand)
        self.total_reward += reward
        self.total_revenue += revenue
        self.total_punishment += punishment
        tc, nr, tv, nv = hour_violation(self.cfg, station_charging, demand)
        self.total_charging.append(tc)
        self.net_revenue.append(nr)
        self.violation.append(tv)
        self.violation_count += nv

    def result(self, n_hour: int) -> dict:
        ratios = [v / c if c > 0 else 0.0 for v, c in zip(self.violation, self.total_charging)]
        return {
            "average_profit": self.total_reward / n_hour,
            "average_revenue": self.total_revenue / n_hour,
            "average_punishment": self.total_punishment / n_hour,
            "average_net_revenue": float(np.mean(self.net_revenue)),
            "out_of_limit_power_ratio": float(np.mean(ratios)),
            "out_of_limit_frequency": self.violation_count / (self.cfg.M * n_hour),
            "violation_count": float(self.violation_count),
        }
