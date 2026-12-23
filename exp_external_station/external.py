from __future__ import annotations

import copy
import random
from collections import defaultdict

import numpy as np

from utility.offline_stats import soc_index
from utility.reward import EpisodeMetrics
from utility.state_estimation import StateEstimator, distribution_from_taxis


def q_of_price(price):
    return np.clip((np.asarray(price, dtype=np.float64) - 30) / 25, 0, 1)


def outflow_probability(price, rho_max: float):
    return rho_max * q_of_price(price)


def outflow_factor(cfg, rho_max: float) -> np.ndarray:
    return 1.0 - outflow_probability(cfg.lambda_array, rho_max)


class StateEstimatorExt(StateEstimator):
    def __init__(self, cfg, soc_charging, rho_max: float):
        super().__init__(cfg.lookahead, cfg.consumption_rate, cfg.n_bin, cfg.N)
        self.M = cfg.M
        self.soc_charging = soc_charging
        self.rho_max = rho_max
        self.price_records = {}

    def record(self, t, charging_current_socs, charging_next_socs, price_index, prices):
        self.record_charging(t, charging_current_socs, charging_next_socs)
        self.price_records[t] = (price_index, prices)

    def _external_ratio(self, b: int, price_index: int, prices) -> float:
        soc = round(b / self.n_bin, 2)
        p = self.soc_charging[soc_index(b, self.n_bin), price_index] / (1.0 - soc)
        p0 = max(0.0, 1.0 - float(np.sum(p)))
        p_ext = 0.0
        for j in range(self.M):
            p_ext += float(outflow_probability(prices[j], self.rho_max)) * p[j]
        return p_ext / (p0 + p_ext) if p0 + p_ext > 0.0 else 0.0

    def _decay(self, soc):
        return max(0.0, soc - self.consumption_rate - random.uniform(-0.01, 0.01))

    def step_forward(self, socs, t):
        record = self.charging_records[t]
        price_index, prices = self.price_records[t]
        non_charging = self.remove_second_from_first(socs, record["current_socs"])
        n_ctrl = len(record["current_socs"])
        n_ext = 0.0
        for j in range(self.M):
            rho = float(outflow_probability(prices[j], self.rho_max))
            if 1e-9 < rho < 1 - 1e-9:
                n_ext += (n_ctrl / self.M) * rho / (1.0 - rho)
        n_ext = min(n_ext, len(non_charging))
        if n_ext < 0.5 or not non_charging:
            return [self._decay(s) for s in non_charging] + list(record["next_socs"])

        groups = defaultdict(list)
        for s in non_charging:
            groups[min(int(round(s * self.n_bin)), self.n_bin - 1)].append(s)
        weight = {b: self._external_ratio(b, price_index, prices) * len(g) for b, g in groups.items()}
        total_weight = sum(weight.values())
        lo, hi = 1.0 - self.consumption_rate, 0.994
        decayed, external = [], []
        for b, group in groups.items():
            n_b = min(int(round(n_ext * weight[b] / total_weight)) if total_weight > 1e-9 else 0, len(group))
            for i, s in enumerate(group):
                if i < n_b:
                    external.append(0.5 * (lo + hi) if n_b <= 1 else lo + (hi - lo) * i / (n_b - 1))
                else:
                    decayed.append(self._decay(s))
        return decayed + external + list(record["next_socs"])


def run_episode_ext(policy, cfg, fleet_template, demand_array, seed: int, rho_max: float,
                    base_soc_charging, n_hour: int = None) -> dict:
    n_hour = n_hour or cfg.n_hour
    random.seed(seed)
    np.random.seed(seed)
    taxis = copy.deepcopy(fleet_template)
    estimated = policy.state_input == "estimated"
    if rho_max > 0:
        estimator = StateEstimatorExt(cfg, base_soc_charging, rho_max)
    else:
        estimator = StateEstimator(cfg.lookahead, cfg.consumption_rate, cfg.n_bin, cfg.N)
    metrics = EpisodeMetrics(cfg)
    controlled_total = external_total = 0.0

    for h in range(n_hour):
        if policy.state_input == "exact" or (estimated and h < cfg.lookahead):
            distribution = distribution_from_taxis(taxis, cfg.n_bin, cfg.N)
        else:
            distribution = estimator.predict_distribution(h)
        lambda_vector = policy.act(h, distribution, demand_array[h])
        rho = outflow_probability(lambda_vector, rho_max)

        station_charging = np.zeros(cfg.M)
        charging_socs, next_socs = [], []
        for taxi in taxis:
            init_soc = taxi.soc
            charging, station, soc, _, _ = taxi.step_evenly_charging_with_round(lambda_vector, with_random=True)
            if not charging:
                continue
            if rho[station] > 0 and np.random.random() < rho[station]:
                external_total += 1 - init_soc
                continue
            station_charging[station] += 1 - init_soc
            controlled_total += 1 - init_soc
            charging_socs.append(init_soc)
            next_socs.append(soc)
        if estimated:
            if rho_max > 0:
                price_index = int(np.flatnonzero((cfg.lambda_array == lambda_vector).all(axis=1))[0])
                estimator.record(h, charging_socs, next_socs, price_index, lambda_vector)
            else:
                estimator.record_charging(h, charging_socs, next_socs)
        metrics.add(lambda_vector, station_charging, demand_array[h])

    total = controlled_total + external_total
    return {"policy": policy.name, "rho_max": rho_max, "seed": seed, **metrics.result(n_hour),
            "external_share": external_total / total if total > 0 else 0.0}
