from __future__ import annotations

import copy
import random

import numpy as np

from .config import SimConfig
from .reward import EpisodeMetrics
from .state_estimation import StateEstimator, distribution_from_taxis


def run_episode(policy, cfg: SimConfig, fleet_template, demand_array, seed: int, n_hour: int = None) -> dict:
    n_hour = n_hour or cfg.n_hour
    random.seed(seed)
    np.random.seed(seed)
    taxis = copy.deepcopy(fleet_template)
    estimator = StateEstimator(cfg.lookahead, cfg.consumption_rate, cfg.n_bin, cfg.N)
    metrics = EpisodeMetrics(cfg)

    for h in range(n_hour):
        if policy.state_input == "exact" or (policy.state_input == "estimated" and h < cfg.lookahead):
            distribution = distribution_from_taxis(taxis, cfg.n_bin, cfg.N)
        elif policy.state_input == "estimated":
            distribution = estimator.predict_distribution(h)
        else:
            distribution = None
        lambda_vector = policy.act(h, distribution, demand_array[h])

        station_charging = np.zeros(cfg.M)
        charging_socs, next_socs = [], []
        for taxi in taxis:
            init_soc = taxi.soc
            charging, station, soc, _, _ = taxi.step_evenly_charging_with_round(lambda_vector, with_random=True)
            if charging:
                station_charging[station] += 1 - init_soc
                charging_socs.append(init_soc)
                next_socs.append(soc)
        if policy.state_input == "estimated":
            estimator.record_charging(h, charging_socs, next_socs)
        metrics.add(lambda_vector, station_charging, demand_array[h])

    return {"policy": policy.name, "seed": seed, **metrics.result(n_hour)}
