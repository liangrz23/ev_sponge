from __future__ import annotations

import numpy as np

from utility.demand import find_closest_demand_combination
from utility.state_estimation import find_approximate_closest_vector


class GreedyPolicy:
    name = "pi_G"
    state_input = "estimated"

    def __init__(self, data):
        self.cfg, self.d, self.s = data.cfg, data, data.sponge

    def act(self, h, distribution, demand):
        state = find_approximate_closest_vector(distribution, self.s.centers, self.s.center_quantiles)[2]
        k = find_closest_demand_combination(demand, self.d.demand_set)
        return self.cfg.lambda_array[int(np.argmax(self.s.G[state, :, k]))].copy()
