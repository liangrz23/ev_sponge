from __future__ import annotations

import copy

import numpy as np

from .config import SimConfig

PARAMS = ("alpha_0", "alpha_1", "beta_0", "beta_1", "beta_2", "beta_3")
# utility parameter ranges used to draw a fleet in the original price space (40-50)
PARAM_RANGES = {"alpha_0": (-3.6, -3.4), "alpha_1": (9.5, 10.5), "beta_0": (3.65, 3.85),
                "beta_1": (9.5, 10.5), "beta_2": (0.9 / 8, 1.1 / 8), "beta_3": (0.14, 0.16)}


class TaxiMultiStation:
    def __init__(self, capacity, consumption_rate, charging_rate, lambda_min, lambda_max,
                 a, b, init_soc, init_position, M, distance_matrix, position_transition_prob,
                 alpha_0, alpha_1, beta_0, beta_1, beta_2, beta_3):
        self.capacity = capacity
        self.consumption_rate = consumption_rate
        self.charging_rate = charging_rate
        self.lambda_min = lambda_min
        self.lambda_max = lambda_max
        self.a = a
        self.b = b
        self.soc = init_soc
        self.position = init_position
        self.M = M
        self.distance_matrix = distance_matrix
        self.position_transition_prob = position_transition_prob
        self.alpha_0 = alpha_0
        self.alpha_1 = alpha_1
        self.beta_0 = beta_0
        self.beta_1 = beta_1
        self.beta_2 = beta_2
        self.beta_3 = beta_3

    def calculate_utilities(self, lambda_vector):
        utilities = np.zeros(self.M + 1)
        utilities[0] = self.alpha_0 + self.alpha_1 * self.soc
        for j in range(self.M):
            distance = self.distance_matrix[self.position][j]
            utilities[j + 1] = (self.beta_0 + self.beta_1 * (1 - self.soc)
                                - self.beta_2 * distance - self.beta_3 * lambda_vector[j])
        return utilities

    def choose_action(self, lambda_vector):
        exp_utilities = np.exp(self.calculate_utilities(lambda_vector))
        probabilities = exp_utilities / np.sum(exp_utilities)
        return np.random.choice(self.M + 1, p=probabilities)

    def step_evenly_charging_with_round(self, lambda_vector, with_random=False):
        origin_soc = self.soc
        if self.soc > self.b:
            charging, charging_station = False, -1
        elif self.soc <= self.a:
            charging = True
            exp_utilities = np.exp(self.calculate_utilities(lambda_vector)[1:])
            charging_station = np.random.choice(self.M, p=exp_utilities / np.sum(exp_utilities))
        else:
            action = self.choose_action(lambda_vector)
            charging, charging_station = action != 0, action - 1 if action != 0 else -1

        if charging:
            self.soc = round(np.random.uniform(1 - self.consumption_rate, 0.994), 2)
            self.position = charging_station
        else:
            consumption = self.consumption_rate + (np.random.uniform(-0.01, 0.01) if with_random else 0.0)
            self.soc -= consumption
            if self.soc < 0:
                self.soc = round(np.random.uniform(1 - self.consumption_rate, 0.994), 2)
                charging = True
                charging_station = np.argmin(self.distance_matrix[self.position])
                self.position = charging_station
            else:
                self.position = np.random.choice(self.M, p=self.position_transition_prob)
        return charging, charging_station, self.soc, origin_soc, self.position


def generate_fleet(cfg: SimConfig, lambda_min: float, lambda_max: float) -> list:
    dm, tp = np.array(cfg.distance_matrix), np.array(cfg.position_transition_prob)
    fleet = []
    for _ in range(cfg.N):
        p = {k: np.random.uniform(*PARAM_RANGES[k]) for k in PARAMS}
        init_soc = np.random.uniform(cfg.a, 0.994)
        init_position = np.random.choice(cfg.M, p=tp)
        fleet.append(TaxiMultiStation(cfg.capacity, cfg.consumption_rate, cfg.charging_rate, lambda_min, lambda_max,
                                      cfg.a, cfg.b, init_soc, init_position, cfg.M, dm, tp, **p))
    return fleet


def convert_fleet_price(fleet: list, c: float = 5, d_lambda: float = -185, d_beta: float = -195) -> list:
    """Map a fleet from the original price space (lambda_old) to lambda_new = c * lambda_old + d_lambda,
    keeping the charging utilities (beta_0' = beta_0 + beta_3 d_beta / c, beta_3' = beta_3 / c)."""
    out = []
    for t in fleet:
        new = copy.copy(t)
        new.lambda_min = t.lambda_min * c + d_lambda
        new.lambda_max = t.lambda_max * c + d_lambda
        new.beta_0 = t.beta_0 + t.beta_3 * d_beta / c
        new.beta_3 = t.beta_3 / c
        out.append(new)
    return out


def save_fleet(path: str, fleet: list):
    t0 = fleet[0]
    np.savez(path,
             soc=np.array([t.soc for t in fleet], dtype=np.float64),
             position=np.array([t.position for t in fleet], dtype=np.int64),
             **{k: np.array([getattr(t, k) for t in fleet], dtype=np.float64) for k in PARAMS},
             scalars=np.array([t0.capacity, t0.consumption_rate, t0.charging_rate, t0.lambda_min, t0.lambda_max,
                               t0.a, t0.b, t0.M], dtype=np.float64),
             distance_matrix=t0.distance_matrix, position_transition_prob=t0.position_transition_prob)


def load_fleet(path: str) -> list:
    z = np.load(path)
    cap, cons, chg, lmin, lmax, a, b, M = z["scalars"].tolist()
    dm, tp = z["distance_matrix"], z["position_transition_prob"]
    cols = {k: z[k].tolist() for k in PARAMS}
    return [TaxiMultiStation(int(cap), cons, chg, lmin, lmax, a, b, soc, pos, int(M), dm, tp,
                             **{k: cols[k][i] for k in PARAMS})
            for i, (soc, pos) in enumerate(zip(z["soc"].tolist(), z["position"].tolist()))]
