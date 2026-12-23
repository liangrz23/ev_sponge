from __future__ import annotations

import copy
import random
from itertools import product
from types import SimpleNamespace

import numpy as np

M = 3
N_BIN = 30
LAMBDA_MIN = 40
LAMBDA_MAX = 50
LAMBDA_COMBINATIONS = list(product(np.linspace(LAMBDA_MIN, LAMBDA_MAX, 11), repeat=M))
MIN_POWER_FOR_RELATIVE_ERROR = 0.1
SEED = 5600
N_HOUR = 1000


def new_fleet(data):
    return copy.deepcopy(data.fleet)


def distribution_of(taxis) -> np.ndarray:
    counts = np.zeros(N_BIN)
    for taxi in taxis:
        counts[min(round(taxi.soc * N_BIN), N_BIN - 1)] += 1
    return counts / len(taxis)


def wasserstein(p, q) -> float:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    assert p.ndim == 1 and p.shape == q.shape and p.size >= 2
    for v in (p, q):
        assert np.isfinite(v).all() and v.min() >= -1e-12
        assert abs(v.sum() - 1.0) <= 1e-9
    return float(np.abs(np.cumsum(p - q)[:-1]).sum() / p.size)


def sampling_bound(fleet_size: int) -> float:
    return (N_BIN - 1) / N_BIN / (2.0 * np.sqrt(fleet_size))


def run_episode(data: SimpleNamespace, seed: int, n_hour: int) -> dict:
    random.seed(seed)
    np.random.seed(seed)

    taxis = new_fleet(data)
    n = data.fleet_size

    S_true = np.zeros((n_hour + 1, N_BIN))
    S_pred = np.zeros((n_hour, N_BIN))
    price_index = np.zeros(n_hour, dtype=np.int32)
    power_true = np.zeros((n_hour, M))
    power_pred = np.zeros((n_hour, M))
    w = np.zeros(n_hour)

    S_true[0] = distribution_of(taxis)
    for t in range(n_hour):
        a = random.randrange(len(LAMBDA_COMBINATIONS))
        price_index[t] = a
        lambda_vector = np.array(LAMBDA_COMBINATIONS[a])

        S_pred[t] = S_true[t] @ data.next_distribution[a]
        power_pred[t] = n * (S_true[t] @ data.station_charging[a])

        for taxi in taxis:
            init_soc = taxi.soc
            charging, charging_station, _, _, _ = taxi.step_evenly_charging_with_round(
                lambda_vector, with_random=True)
            if charging:
                power_true[t, charging_station] += (1 - init_soc)

        S_true[t + 1] = distribution_of(taxis)
        w[t] = wasserstein(S_true[t + 1], S_pred[t])

    total_true = power_true.sum(axis=1)
    total_pred = power_pred.sum(axis=1)
    valid = total_true > MIN_POWER_FOR_RELATIVE_ERROR
    rel_err = np.full(n_hour, np.nan)
    rel_err[valid] = np.abs(total_true[valid] - total_pred[valid]) / total_true[valid]

    return {"fleet_size": np.int64(n), "S_true": S_true, "S_pred": S_pred,
            "price_index": price_index, "power_true": power_true, "power_pred": power_pred,
            "power_rel_error": rel_err, "w": w}
