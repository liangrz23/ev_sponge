#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import time

import numpy as np

from utility.clustering import l2_kmeans
from utility.config import SimConfig
from utility.demand import build_demand_sets, coarse_probabilities
from utility.value_iteration import reward_matrix, state_transitions, value_iteration

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats_dir", default=os.path.join(RESULTS, "sponge_build"))
    ap.add_argument("--out_dir", default=os.path.join(RESULTS, "kmeans_build"))
    ap.add_argument("--n_center", type=int, default=800)
    ap.add_argument("--vi_iters", type=int, default=500)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    cfg = SimConfig()
    stat = lambda name: np.load(os.path.join(args.stats_dir, f"{name}.npy"))
    out = lambda name: os.path.join(args.out_dir, f"{name}.npy")
    t0 = time.time()
    log = lambda msg: print(f"[{(time.time() - t0) / 60:6.1f} min] {msg}", flush=True)

    centers, _ = l2_kmeans(stat("history_states"), args.n_center, log=log)
    np.save(out("centers"), centers)
    F, C = state_transitions(cfg, centers, None, stat("soc_transition"), stat("soc_charging"),
                             lookup="l2", workers=args.workers)
    avg = stat("average_station_charging")
    demand_set, _ = build_demand_sets(cfg, avg)
    G = reward_matrix(cfg, C, demand_set)
    H = coarse_probabilities(cfg, demand_set, avg)
    V = value_iteration(F, G, H, cfg.gamma, args.vi_iters, log=log)
    for name, arr in (("F", F), ("G", G), ("H", H), ("V", V)):
        np.save(out(name), arr)
    log(f"done: {args.out_dir}")


if __name__ == "__main__":
    main()
