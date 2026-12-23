
from __future__ import annotations

import copy
import math
import os
import random
from dataclasses import dataclass
from itertools import product
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import wasserstein_distance

from .data.data_loader import load_data

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

N = 10000
M = 3
N_BIN = 30
N_CENTER = 800
GAMMA = 0.95
PUNISHMENT_FACTOR = 1500
FIX_PRICE = 15
N_HOUR_DEFAULT = 1000

CAPACITY = 60
CONSUMPTION_RATE = 8 / CAPACITY
CHARGING_RATE = 60 / CAPACITY
LAMBDA_MIN = 5
LAMBDA_MAX = 55
A_THRESH = 0.15
B_THRESH = 0.7

DISTANCE_MATRIX = np.array([
    [0.2, 2, 4],
    [2, 0.2, 3],
    [4, 3, 0.2],
])
POSITION_TRANSITION_PROB = np.array([0.5, 0.3, 0.2])

LAMBDA_SET_PER_STATION = np.linspace(LAMBDA_MIN, LAMBDA_MAX, 11)
LAMBDA_COMBINATIONS = list(product(LAMBDA_SET_PER_STATION, repeat=M))

DATA_DIR = os.path.join(REPO_ROOT, "data")


def find_quantile(v, quantiles=None):
    if quantiles is None:
        quantiles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    x_values = np.linspace(0, 0.99, len(v))
    cdf = np.cumsum(v)
    cdf /= cdf[-1]
    quantile_values = []
    for q in quantiles:
        idx = np.searchsorted(cdf, q)
        quantile_values.append(x_values[idx])
    return np.array(quantile_values)


def find_approximate_closest_vector(query_vector, candidate_vectors, candidate_quantiles,
                                    quantiles=None):
    if quantiles is None:
        quantiles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    n_candidates = max(2, len(candidate_vectors) // 1000)
    query_quantile = find_quantile(query_vector, quantiles)
    distances = np.array([np.linalg.norm(query_quantile - cq) for cq in candidate_quantiles])
    closest_indices = np.argsort(distances)[:n_candidates]

    u_values = np.linspace(0, 0.99, len(query_vector))
    closest_distances = [
        wasserstein_distance(u_values, u_values, query_vector, candidate_vectors[i])
        for i in closest_indices
    ]
    closest_idx_in_subset = int(np.argmin(closest_distances))
    closest_original_idx = int(closest_indices[closest_idx_in_subset])
    closest_vector = candidate_vectors[closest_original_idx]
    return closest_vector, closest_distances[closest_idx_in_subset], closest_original_idx


class StateEstimator:
    def __init__(self, lookahead, consumption_rate, n_bin, fleet_size):
        self.lookahead = lookahead
        self.consumption_rate = consumption_rate
        self.n_bin = n_bin
        self.N = fleet_size
        self.charging_records = {}

    def record_charging(self, t, charging_current_socs, charging_next_socs):
        self.charging_records[t] = {
            "current_socs": charging_current_socs.copy(),
            "next_socs": charging_next_socs.copy(),
        }

    def remove_second_from_first(self, first_array, second_array):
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
        non_charging_socs = self.remove_second_from_first(current_socs, charging_current_socs)
        next_non_charging_socs = [
            max(0, soc - self.consumption_rate - random.uniform(-0.01, 0.01))
            for soc in non_charging_socs
        ]
        return next_non_charging_socs + charging_next_socs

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

        predicted_socs = initial_socs
        for delta_t in range(self.lookahead):
            current_t = base_t + delta_t
            if current_t in self.charging_records:
                predicted_socs = self.estimate_soc_of_next_timestep(
                    predicted_socs,
                    self.charging_records[current_t]["current_socs"],
                    self.charging_records[current_t]["next_socs"],
                )
        return predicted_socs

    def socs_to_distribution(self, socs):
        count_each_bin = np.zeros(self.n_bin)
        for soc in socs:
            bin_idx = min(round(soc * self.n_bin), self.n_bin - 1)
            count_each_bin[bin_idx] += 1
        return count_each_bin / len(socs)

    def predict_distribution(self, t):
        return self.socs_to_distribution(self.predict_socs(t))


def distribution_from_taxis(taxis, n_bin, fleet_size):
    count_each_bin = np.zeros(n_bin)
    for taxi in taxis:
        count_each_bin[min(round(taxi.soc * n_bin), n_bin - 1)] += 1
    return count_each_bin / fleet_size


def calculate_reward(lambda_vector, station_charging, demand_combination, punishment_factor):
    total_revenue = 0.0
    total_punishment = 0.0
    for station in range(M):
        demand_low, demand_high = demand_combination[station]
        charging = station_charging[station]
        if charging < demand_low:
            punishment = (demand_low - charging) * punishment_factor
        elif charging > demand_high:
            punishment = (charging - demand_high) * punishment_factor
        else:
            punishment = 0.0
        revenue = charging * (lambda_vector[station] - FIX_PRICE)
        total_revenue += revenue
        total_punishment += punishment
    return total_revenue - total_punishment, total_revenue, total_punishment


def calculate_reward_with_uncertainty(lambda_vector, station_charging, demand_combination,
                                      punishment_factor, in_test=False):
    total_revenue = 0.0
    total_punishment = 0.0
    uncertainty = (80 / M) if in_test else (40 / M)
    for station in range(M):
        demand_low, demand_high = demand_combination[station]
        charging = station_charging[station]
        charging1 = charging - uncertainty
        charging2 = charging + uncertainty
        punishment1 = 0.0
        punishment2 = 0.0
        if charging1 < demand_low:
            punishment1 = (demand_low - charging1) * punishment_factor
        elif charging1 > demand_high:
            punishment1 = (charging1 - demand_high) * punishment_factor
        if charging2 < demand_low:
            punishment2 = (demand_low - charging2) * punishment_factor
        elif charging2 > demand_high:
            punishment2 = (charging2 - demand_high) * punishment_factor
        punishment = (punishment1 + punishment2) / 2
        revenue = charging * (lambda_vector[station] - FIX_PRICE)
        total_revenue += revenue
        total_punishment += punishment
    return total_revenue - total_punishment


def find_closest_demand_combination(demand_combination, demand_set):
    min_distance = float("inf")
    best_idx = 0
    for idx, demand_comb in enumerate(demand_set):
        distance = 0.0
        for station in range(M):
            a1, b1 = demand_combination[station]
            a2, b2 = demand_comb[station]
            distance += abs(a1 - a2) + abs(b1 - b2)
        if distance < min_distance:
            min_distance = distance
            best_idx = idx
    return best_idx


def demand_combination_distance(demand_combination1, demand_combination2):
    distance = 0.0
    for station in range(M):
        a1, b1 = demand_combination1[station]
        a2, b2 = demand_combination2[station]
        distance += abs(a1 - a2) + abs(b1 - b2)
    return distance


def calc_net_revenue_and_violation(station_charging, demand, punishment_factor):
    total_charging = 0.0
    net_revenue = 0.0
    total_violation = 0.0
    hour_n_violation = 0
    for m in range(M):
        demand_low, demand_high = demand[m]
        charging = station_charging[m]
        total_charging += charging
        net_revenue += charging * FIX_PRICE
        if charging < demand_low:
            penalty = (demand_low - charging) * punishment_factor
            total_violation += (demand_low - charging)
            hour_n_violation += 1
        elif charging > demand_high:
            penalty = (charging - demand_high) * punishment_factor
            total_violation += (charging - demand_high)
            hour_n_violation += 1
        else:
            penalty = 0.0
        net_revenue -= penalty
    return total_charging, net_revenue, total_violation, hour_n_violation


def bellman_policy_with_G_and_statistics(ctx, current_distribution, current_demand_combination):
    current_state = find_approximate_closest_vector(
        current_distribution, ctx.possible_distributions, ctx.possible_quantiles
    )[2]
    current_demand_index = find_closest_demand_combination(current_demand_combination, ctx.demand_set)
    demand_distance = demand_combination_distance(
        current_demand_combination, ctx.demand_set[current_demand_index]
    )

    best_reward = float("-inf")
    best_lambda_index = 0
    for j, lambda_comb in enumerate(LAMBDA_COMBINATIONS):
        station_charging = np.zeros(M)
        for k, fraction in enumerate(current_distribution):
            soc = round(k / N_BIN, 2)
            if soc in ctx.soc_lambda_to_station_charging and lambda_comb in ctx.soc_lambda_to_station_charging[soc]:
                station_charging += fraction * ctx.soc_lambda_to_station_charging[soc][lambda_comb]
        station_charging *= N

        if demand_distance < 30:
            immediate_reward = ctx.G[current_state, j, current_demand_index]
        else:
            immediate_reward = calculate_reward_with_uncertainty(
                np.array(lambda_comb), station_charging, current_demand_combination,
                PUNISHMENT_FACTOR, in_test=True
            )
        next_state = ctx.F[current_state, j]
        future_value = GAMMA * ctx.V[next_state]
        total_reward = immediate_reward + future_value
        if total_reward > best_reward:
            best_reward = total_reward
            best_lambda_index = j

    return np.array(LAMBDA_COMBINATIONS[best_lambda_index])


@dataclass
class ExperimentContext:
    all_taxis_template: Any
    soc_lambda_to_station_charging: Dict
    possible_distributions: List
    possible_quantiles: List
    demand_set: List
    F: np.ndarray
    G: np.ndarray
    V: np.ndarray
    H: np.ndarray


def load_artifacts(seed: Optional[int] = None) -> ExperimentContext:
    data = load_data(SimpleNamespace(seed=seed))
    charging = {}
    for s in range(data.soc_charging.shape[0]):
        charging[round(s / (data.soc_charging.shape[0] - 1), 2)] = {
            lam: data.soc_charging[s, j] for j, lam in enumerate(LAMBDA_COMBINATIONS)}
    ctx = ExperimentContext(
        all_taxis_template=data.fleet,
        soc_lambda_to_station_charging=charging,
        possible_distributions=list(data.centers),
        possible_quantiles=list(data.center_quantiles),
        demand_set=data.demand_set,
        F=data.F, G=data.G, V=data.V, H=data.H,
    )
    ctx.demand_array = getattr(data, "demand_array", None)
    return ctx

