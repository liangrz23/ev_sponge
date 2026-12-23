#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import time
from multiprocessing import get_context
from types import SimpleNamespace

from .data.data_loader import DELTA_NS, load_data
from .fleet import run_episode_active
from .policies.pi_S import SpongePolicy

HERE = os.path.dirname(os.path.abspath(__file__))
COLUMNS = ["delta_n", "average_profit", "average_revenue", "average_punishment", "average_net_revenue",
           "out_of_limit_power_ratio", "out_of_limit_frequency", "violation_count"]


def evaluate(task):
    delta_n, seed, n_hour = task
    data = load_data(SimpleNamespace(delta_n=delta_n, seed=seed))
    t0 = time.time()
    row = run_episode_active(SpongePolicy(data), data.cfg, data.pool, data.active, data.demand_array, seed, n_hour)
    row["delta_n"] = delta_n
    row["time_s"] = round(time.time() - t0, 1)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta_ns", default=",".join(str(n) for n in DELTA_NS if n != 0))
    ap.add_argument("--seeds", default="6037")
    ap.add_argument("--n_hour", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "raw_results.csv"))
    args = ap.parse_args()
    delta_ns = [int(n) for n in args.delta_ns.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {int(r["delta_n"]) for r in csv.DictReader(f)}
    tasks = [(n, s, args.n_hour) for n in delta_ns for s in seeds if n not in done]
    print(f"{len(tasks)} episodes to run ({len(done)} already in {args.out})")
    if not tasks:
        return

    for n in {t[0] for t in tasks}:
        load_data(SimpleNamespace(delta_n=n))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    new_file = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as f, get_context("fork").Pool(min(args.workers, len(tasks))) as pool:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        for row in pool.imap_unordered(evaluate, tasks):
            writer.writerow(row)
            f.flush()
            print(f"delta_n={row['delta_n']} profit={row['average_profit']:.3f} "
                  f"freq={row['out_of_limit_frequency']:.4f} ({row['time_s']}s)", flush=True)


if __name__ == "__main__":
    main()
