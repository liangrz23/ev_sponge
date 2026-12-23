from __future__ import annotations

from utility.state_estimation import nearest_state_l2

from .pi_S import bellman_action


class KMeansPolicy:
    name = "pi_kmeans"
    state_input = "estimated"

    def __init__(self, data):
        self.cfg, self.d, self.k = data.cfg, data, data.kmeans

    def act(self, h, distribution, demand):
        state = nearest_state_l2(distribution, self.k.centers)
        return bellman_action(self.cfg, state, distribution, demand, self.d.demand_set,
                              self.d.soc_charging, self.k.F, self.k.G, self.k.V)
