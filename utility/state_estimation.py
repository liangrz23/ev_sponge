from __future__ import annotations

import random

import numpy as np
from scipy.stats import wasserstein_distance

QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def distribution_from_taxis(taxis, n_bin: int, fleet_size: int) -> np.ndarray:
    count = np.zeros(n_bin)
    for taxi in taxis:
        count[min(round(taxi.soc * n_bin), n_bin - 1)] += 1
    return count / fleet_size


def find_quantile(v, quantiles=QUANTILES) -> np.ndarray:
    x_values = np.linspace(0, 0.99, len(v))
    cdf = np.cumsum(v)
    cdf /= cdf[-1]
    return np.array([x_values[np.searchsorted(cdf, q)] for q in quantiles])


def find_approximate_closest_vector(query, candidates, candidate_quantiles, screen_div: int = 1000):
    n_screen = max(2, len(candidates) // screen_div)
    q = find_quantile(query)
    distances = np.array([np.linalg.norm(q - cq) for cq in candidate_quantiles])
    closest = np.argsort(distances)[:n_screen]
    u = np.linspace(0, 0.99, len(query))
    w = [wasserstein_distance(u, u, query, candidates[i]) for i in closest]
    best = int(np.argmin(w))
    idx = int(closest[best])
    return candidates[idx], w[best], idx


def nearest_state(query, candidates, candidate_quantiles) -> int:
    return find_approximate_closest_vector(query, candidates, candidate_quantiles)[2]


def nearest_state_l2(query, centers: np.ndarray) -> int:
    return int(np.argmin(np.sum((centers - query) ** 2, axis=1)))


class StateEstimator:
    def __init__(self, lookahead: int, consumption_rate: float, n_bin: int, fleet_size: int):
        self.lookahead = lookahead
        self.consumption_rate = consumption_rate
        self.n_bin = n_bin
        self.N = fleet_size
        self.charging_records = {}

    def record_charging(self, t, charging_current_socs, charging_next_socs):
        self.charging_records[t] = {"current_socs": charging_current_socs.copy(),
                                    "next_socs": charging_next_socs.copy()}

    @staticmethod
    def remove_second_from_first(first_array, second_array):
        first_sorted = sorted(first_array)
        second_sorted = sorted(second_array)
        i, j = 0, 0
        while j < len(second_sorted):
            if i >= len(first_sorted):
                i = len(first_sorted) - 1
            closest_val = first_sorted[i]
            min_diff = abs(closest_val - second_sorted[j])
            while i + 1 < len(first_sorted) and abs(first_sorted[i + 1] - second_sorted[j]) <= min_diff:
                closest_val = first_sorted[i + 1]
                min_diff = abs(first_sorted[i + 1] - second_sorted[j])
                i += 1
            while i >= 1 and abs(first_sorted[i - 1] - second_sorted[j]) <= min_diff + 1e-6:
                i -= 1
                closest_val = first_sorted[i]
                min_diff = abs(first_sorted[i] - second_sorted[j])
            first_sorted.remove(closest_val)
            j += 1
        return first_sorted

    def estimate_soc_of_next_timestep(self, current_socs, charging_current_socs, charging_next_socs):
        non_charging = self.remove_second_from_first(current_socs, charging_current_socs)
        next_non_charging = [max(0, soc - self.consumption_rate - random.uniform(-0.01, 0.01))
                             for soc in non_charging]
        return next_non_charging + charging_next_socs

    def predict_socs(self, t):
        if t < self.lookahead:
            raise ValueError(f"Cannot predict SOCs for t={t} when lookahead={self.lookahead}")
        base_t = t - self.lookahead
        initial_socs = []
        if base_t in self.charging_records:
            initial_socs.extend(self.charging_records[base_t]["current_socs"])
        for delta_t in range(1, self.lookahead + 1):
            if base_t + delta_t in self.charging_records:
                for soc in self.charging_records[base_t + delta_t]["current_socs"]:
                    soc_in_base_t = soc + self.consumption_rate * delta_t
                    if soc_in_base_t <= 1:
                        initial_socs.append(soc_in_base_t)
        initial_socs = sorted(initial_socs)
        if len(initial_socs) < self.N:
            initial_socs = initial_socs + [0.994] * (self.N - len(initial_socs))
        else:
            initial_socs = initial_socs[: self.N]
        predicted = initial_socs
        for delta_t in range(self.lookahead):
            current_t = base_t + delta_t
            if current_t in self.charging_records:
                predicted = self.step_forward(predicted, current_t)
        return predicted

    def step_forward(self, socs, t):
        record = self.charging_records[t]
        return self.estimate_soc_of_next_timestep(socs, record["current_socs"], record["next_socs"])

    def socs_to_distribution(self, socs) -> np.ndarray:
        count = np.zeros(self.n_bin)
        for soc in socs:
            count[min(round(soc * self.n_bin), self.n_bin - 1)] += 1
        return count / len(socs)

    def predict_distribution(self, t) -> np.ndarray:
        return self.socs_to_distribution(self.predict_socs(t))
