from __future__ import annotations

import numpy as np

from utility.demand import demand_combination_distance, find_closest_demand_combination
from utility.offline_stats import soc_index
from utility.reward import reward_with_uncertainty
from utility.state_estimation import find_approximate_closest_vector


def fleet_charging_all_actions(cfg, distribution, soc_charging) -> np.ndarray:
    sc = np.zeros((soc_charging.shape[1], cfg.M))
    for k, fraction in enumerate(distribution):
        sc += fraction * soc_charging[soc_index(k, cfg.n_bin)]
    sc *= cfg.N
    return sc


def bellman_action(cfg, state, distribution, demand, demand_set, soc_charging, F, G, V) -> np.ndarray:
    k = find_closest_demand_combination(demand, demand_set)
    if demand_combination_distance(demand, demand_set[k]) < cfg.exact_demand_radius:
        immediate = G[state, :, k]
    else:
        sc = fleet_charging_all_actions(cfg, distribution, soc_charging)
        immediate = reward_with_uncertainty(cfg, cfg.lambda_array, sc, demand, cfg.uncertainty_test)
    total = immediate + cfg.gamma * V[F[state]]
    return cfg.lambda_array[int(np.argmax(total))].copy()


class SpongePolicy:
    def __init__(self, data, exact_state: bool = False):
        self.name = "pi_S_dagger" if exact_state else "pi_S"
        self.state_input = "exact" if exact_state else "estimated"
        self.cfg, self.d, self.s = data.cfg, data, data.sponge

    def act(self, h, distribution, demand):
        state = find_approximate_closest_vector(distribution, self.s.centers, self.s.center_quantiles)[2]
        return bellman_action(self.cfg, state, distribution, demand, self.d.demand_set,
                              self.d.soc_charging, self.s.F, self.s.G, self.s.V)
