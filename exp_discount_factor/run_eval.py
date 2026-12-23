#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import time
from multiprocessing import get_context
from types import SimpleNamespace

from utility.simulator import run_episode

from .data.data_loader import GAMMAS, load_data
from .policies.pi_S import SpongePolicy

HERE = os.path.dirname(os.path.abspath(__file__))
COLUMNS = ["gamma", "average_profit", "average_revenue", "average_punishment", "average_net_revenue",
           "out_of_limit_power_ratio", "out_of_limit_frequency", "violation_count"]


def evaluate(task):
    gamma, seed, n_hour = task
    data = load_data(SimpleNamespace(gamma=gamma, seed=seed))
    t0 = time.time()
    row = run_episode(SpongePolicy(data), data.cfg, data.fleet, data.demand_array, seed, n_hour)
    row.update(gamma=f"{gamma:.2f}", time_s=round(time.time() - t0, 1))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gammas", default=",".join(f"{g:.2f}" for g in GAMMAS if g != 0.95))
    ap.add_argument("--seeds", default="75")
    ap.add_argument("--n_hour", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "raw_results.csv"))
    args = ap.parse_args()
    gammas = [float(g) for g in args.gammas.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {r["gamma"] for r in csv.DictReader(f)}
    tasks = [(g, s, args.n_hour) for g in gammas for s in seeds if f"{g:.2f}" not in done]
    print(f"{len(tasks)} episodes to run ({len(done)} already in {args.out})")
    if not tasks:
        return

    load_data(SimpleNamespace())
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    new_file = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as f, get_context("fork").Pool(min(args.workers, len(tasks))) as pool:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        for row in pool.imap_unordered(evaluate, tasks):
            writer.writerow(row)
            f.flush()
            print(f"gamma={row['gamma']} profit={row['average_profit']:.3f} "
                  f"freq={row['out_of_limit_frequency']:.4f} ({row['time_s']}s)", flush=True)


if __name__ == "__main__":
    main()
