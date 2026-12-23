from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property
from itertools import product

import numpy as np


@dataclass(frozen=True)
class SimConfig:
    N: int = 10000
    M: int = 3
    n_bin: int = 30
    gamma: float = 0.95
    punishment_factor: float = 1500
    fix_price: float = 15
    n_hour: int = 1000
    capacity: int = 60
    consumption_kwh: float = 8
    charging_kwh: float = 60
    lambda_min: float = 5
    lambda_max: float = 55
    n_lambda: int = 11
    a: float = 0.15
    b: float = 0.7
    distance_matrix: tuple = ((1.6, 16, 32), (16, 1.6, 24), (32, 24, 1.6))
    position_transition_prob: tuple = (0.5, 0.3, 0.2)
    demand_low_range: tuple = (0.7, 1.1)
    demand_width: float = 0.2
    n_demand_coarse: int = 5
    n_demand_dense: int = 50
    uncertainty_train: float = 40
    uncertainty_test: float = 80
    exact_demand_radius: float = 30
    extra: dict = field(default_factory=dict, compare=False)

    @property
    def consumption_rate(self) -> float:
        return self.consumption_kwh / self.capacity

    @property
    def charging_rate(self) -> float:
        return self.charging_kwh / self.capacity

    @property
    def usd_per_reward_unit(self) -> float:
        return self.capacity / 100

    @property
    def lookahead(self) -> int:
        return math.ceil(1 / self.consumption_rate)

    @cached_property
    def lambda_set(self) -> np.ndarray:
        return np.linspace(self.lambda_min, self.lambda_max, self.n_lambda)

    @cached_property
    def lambda_combinations(self) -> list:
        return list(product(self.lambda_set, repeat=self.M))

    @cached_property
    def lambda_array(self) -> np.ndarray:
        return np.array(self.lambda_combinations, dtype=np.float64)
