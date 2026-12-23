#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import time

import numpy as np

from .clustering import wasserstein_clustering
from .config import SimConfig
from .demand import build_demand_sets, coarse_probabilities
from .offline_stats import action_probabilities, collect_statistics, soc_tables
from .state_estimation import find_quantile
from .taxi import load_fleet
from .value_iteration import reward_matrix, state_transitions, value_iteration

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=os.path.join(ROOT, "exp_main", "data"))
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "exp_main", "results", "sponge_build"))
    ap.add_argument("--n_history", type=int, default=10000)
    ap.add_argument("--n_center", type=int, default=800)
    ap.add_argument("--vi_iters", type=int, default=500)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    path = lambda name: os.path.join(args.out_dir, f"{name}.npy")
    have = lambda *names: all(os.path.exists(path(n)) for n in names)
    cfg = SimConfig()
    fleet = load_fleet(os.path.join(args.data_dir, "ET_data", "fleet.npz"))
    t0 = time.time()
    log = lambda msg: print(f"[{(time.time() - t0) / 60:6.1f} min] {msg}", flush=True)

    if not have("action_count", "average_station_charging", "history_states"):
        stats = collect_statistics(cfg, fleet, cfg.lambda_combinations, args.n_history, log=log)
        for k, v in stats.items():
            np.save(path(k), v)
    if not have("soc_charging", "soc_transition"):
        prob = action_probabilities(cfg, np.load(path("action_count")))
        soc_charging, soc_transition = soc_tables(cfg, prob)
        np.save(path("soc_charging"), soc_charging)
        np.save(path("soc_transition"), soc_transition)

    if not have("centers", "center_quantiles"):
        centers, _ = wasserstein_clustering(np.load(path("history_states")), args.n_center,
                                            workers=args.workers, log=log)
        np.save(path("centers"), centers)
        np.save(path("center_quantiles"), np.array([find_quantile(c) for c in centers]))

    if not have("F", "state_charging"):
        log("state transitions")
        F, C = state_transitions(cfg, np.load(path("centers")), np.load(path("center_quantiles")),
                                 np.load(path("soc_transition")), np.load(path("soc_charging")), workers=args.workers)
        np.save(path("F"), F)
        np.save(path("state_charging"), C)

    avg = np.load(path("average_station_charging"))
    demand_set, _ = build_demand_sets(cfg, avg)
    if not have("G", "H"):
        log("reward matrix")
        np.save(path("G"), reward_matrix(cfg, np.load(path("state_charging")), demand_set))
        np.save(path("H"), coarse_probabilities(cfg, demand_set, avg))
    if not have("V"):
        V = value_iteration(np.load(path("F")), np.load(path("G")), np.load(path("H")), cfg.gamma, args.vi_iters, log=log)
        np.save(path("V"), V)
    log(f"done: {args.out_dir}")


if __name__ == "__main__":
    main()
