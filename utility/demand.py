from __future__ import annotations

import json
import os
from itertools import product

import numpy as np

from .config import SimConfig


def station_intervals(cfg: SimConfig, average_station_charging, n_low: int) -> list:
    out = []
    for m in range(cfg.M):
        avg = average_station_charging[m]
        if avg < 0.1:
            avg = 0.1
        lows = np.linspace(cfg.demand_low_range[0] * avg, cfg.demand_low_range[1] * avg, n_low)
        out.append([(lo, lo + cfg.demand_width * avg) for lo in lows])
    return out


def build_demand_sets(cfg: SimConfig, average_station_charging):
    coarse = list(product(*station_intervals(cfg, average_station_charging, cfg.n_demand_coarse)))
    dense = list(product(*station_intervals(cfg, average_station_charging, cfg.n_demand_dense)))
    return coarse, dense


def _as_array(demands) -> np.ndarray:
    return np.asarray(demands, dtype=np.float64).reshape(len(demands), -1, 2)


def demand_combination_distance(d1, d2) -> float:
    distance = 0.0
    for (a1, b1), (a2, b2) in zip(d1, d2):
        distance += abs(a1 - a2) + abs(b1 - b2)
    return distance


def find_closest_demand_combination(demand, demand_set) -> int:
    min_distance, best_idx = float("inf"), 0
    for idx, d in enumerate(demand_set):
        distance = demand_combination_distance(demand, d)
        if distance < min_distance:
            min_distance, best_idx = distance, idx
    return best_idx


def closest_indices(demands, demand_set) -> np.ndarray:
    q, s = _as_array(demands), _as_array(demand_set)
    dist = np.zeros((len(q), len(s)))
    for m in range(q.shape[1]):
        dist += np.abs(q[:, None, m, 0] - s[None, :, m, 0]) + np.abs(q[:, None, m, 1] - s[None, :, m, 1])
    return np.argmin(dist, axis=1)


def coarse_probabilities(cfg: SimConfig, demand_set, average_station_charging) -> np.ndarray:
    H = np.zeros(len(demand_set))
    for k, d in enumerate(demand_set):
        prob = 1.0
        for m in range(cfg.M):
            lo, hi = d[m]
            mu = (lo + hi) / 2
            avg = average_station_charging[m]
            prob *= 1 / (0.1 * avg + abs(avg - mu))
        H[k] = prob
    return H / np.sum(H)


def build_H_dense(dense_demand_set, demand_set, H) -> np.ndarray:
    H_dense = np.asarray(H)[closest_indices(dense_demand_set, demand_set)].astype(np.float64)
    H_dense /= np.sum(H_dense)
    return H_dense


def sample_demand_array(dense_demand_set, H_dense, n_hour: int) -> list:
    idx = np.random.choice(
        len(dense_demand_set),
        size=n_hour,
        p=np.asarray(H_dense, dtype=np.float64),
    )
    return [dense_demand_set[i] for i in idx]


def save_demand_array(path: str, demand_array):
    with open(path, "w") as f:
        json.dump([[[float(lo), float(hi)] for (lo, hi) in entry] for entry in demand_array], f)


def load_demand_array(path: str) -> list:
    with open(path) as f:
        return [tuple(tuple(pair) for pair in entry) for entry in json.load(f)]


def demand_path(demand_dir: str, index: int) -> str:
    return os.path.join(demand_dir, f"demand{index}.json")


if __name__ == "__main__":
    import argparse

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(root, "exp_main", "data")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_hour", type=int, default=1000)
    ap.add_argument("--data_dir", default=data_dir)
    ap.add_argument("--out", default="demand.json")
    args = ap.parse_args()
    cfg = SimConfig()
    avg = np.load(os.path.join(args.data_dir, "ET_data", "average_station_charging.npy"))
    demand_set, dense_demand_set = build_demand_sets(cfg, avg)
    H = np.load(os.path.join(args.data_dir, "sponge", "H.npy"))
    H_dense = build_H_dense(dense_demand_set, demand_set, H)
    save_demand_array(args.out, sample_demand_array(dense_demand_set, H_dense, args.n_hour + 10))
    print(f"wrote {args.out}")
