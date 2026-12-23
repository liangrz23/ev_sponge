#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import time
from multiprocessing import get_context
from types import SimpleNamespace

from utility.simulator import run_episode

from .data.data_loader import load_data
from .policies import ALL_POLICIES, make_policy

HERE = os.path.dirname(os.path.abspath(__file__))
COLUMNS = ["policy", "average_profit", "average_revenue", "average_punishment", "average_net_revenue",
           "out_of_limit_power_ratio", "out_of_limit_frequency", "violation_count"]


def parse_seeds(s: str):
    if ".." in s:
        a, b = s.split("..")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def evaluate(task):
    policy_name, seed, n_hour = task
    data = load_data(SimpleNamespace(seed=seed, policies=[policy_name]))
    policy = make_policy(policy_name, data)
    t0 = time.time()
    row = run_episode(policy, data.cfg, data.fleet, data.demand_array, seed, n_hour)
    row["time_s"] = round(time.time() - t0, 1)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", default=",".join(ALL_POLICIES))
    ap.add_argument("--seeds", default="1..20")
    ap.add_argument("--n_hour", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "raw_results.csv"))
    args = ap.parse_args()
    policies = args.policies.split(",")
    seeds = parse_seeds(args.seeds)

    done = {}
    if os.path.exists(args.out):
        with open(args.out) as f:
            for r in csv.DictReader(f):
                done[r["policy"]] = done.get(r["policy"], 0) + 1
    tasks = []
    for p in policies:
        have = done.get(p, 0)
        if have >= len(seeds):
            continue
        tasks.extend((p, s, args.n_hour) for s in seeds[have:])
    print(f"{len(tasks)} episodes to run ({sum(done.values())} already in {args.out})")
    if not tasks:
        return

    load_data(SimpleNamespace(seed=None, policies=[p for p in policies if p != "pi_ppo"]))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    new_file = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as f, get_context("fork").Pool(min(args.workers, len(tasks))) as pool:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        for row in pool.imap_unordered(evaluate, tasks):
            writer.writerow(row)
            f.flush()
            print(f"{row['policy']:>16s} profit={row['average_profit']:.3f} "
                  f"freq={row['out_of_limit_frequency']:.4f} ({row['time_s']}s)", flush=True)


if __name__ == "__main__":
    main()
