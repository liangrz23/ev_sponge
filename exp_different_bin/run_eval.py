#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import time
from multiprocessing import get_context
from types import SimpleNamespace

from utility.simulator import run_episode

from .data.data_loader import N_BINS, load_data
from .policies.pi_S import SpongePolicy

HERE = os.path.dirname(os.path.abspath(__file__))
COLUMNS = ["n_bin", "average_profit", "average_revenue", "average_punishment", "average_net_revenue",
           "out_of_limit_power_ratio", "out_of_limit_frequency", "violation_count"]


def evaluate(task):
    n_bin, seed, n_hour = task
    data = load_data(SimpleNamespace(n_bin=n_bin, seed=seed))
    t0 = time.time()
    row = run_episode(SpongePolicy(data), data.cfg, data.fleet, data.demand_array, seed, n_hour)
    row.update(n_bin=n_bin, time_s=round(time.time() - t0, 1))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_bins", default=",".join(str(n) for n in N_BINS if n != 30))
    ap.add_argument("--seeds", default="34")
    ap.add_argument("--n_hour", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "raw_results.csv"))
    args = ap.parse_args()
    n_bins = [int(n) for n in args.n_bins.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {int(r["n_bin"]) for r in csv.DictReader(f)}
    tasks = [(n, s, args.n_hour) for n in n_bins for s in seeds if n not in done]
    print(f"{len(tasks)} episodes to run ({len(done)} already in {args.out})")
    if not tasks:
        return

    for n in {t[0] for t in tasks}:
        load_data(SimpleNamespace(n_bin=n))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    new_file = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as f, get_context("fork").Pool(min(args.workers, len(tasks))) as pool:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        for row in pool.imap_unordered(evaluate, tasks):
            writer.writerow(row)
            f.flush()
            print(f"n_bin={row['n_bin']} profit={row['average_profit']:.3f} "
                  f"freq={row['out_of_limit_frequency']:.4f} ({row['time_s']}s)", flush=True)


if __name__ == "__main__":
    main()
