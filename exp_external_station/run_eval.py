#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import time
from multiprocessing import get_context
from types import SimpleNamespace

from .data.data_loader import RHOS, load_data
from .external import run_episode_ext
from .policies.pi_S import SpongePolicy

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 0
POLICIES = ("pi_S", "pi_S_dagger")
COLUMNS = ["policy", "rho_max", "average_profit", "average_revenue", "average_punishment",
           "average_net_revenue", "out_of_limit_power_ratio", "out_of_limit_frequency", "violation_count",
           "external_share"]


def evaluate(task):
    policy_name, rho_max, seed, n_hour = task
    data = load_data(SimpleNamespace(rho_max=rho_max, seed=seed))
    policy = SpongePolicy(data, exact_state=policy_name == "pi_S_dagger")
    t0 = time.time()
    row = run_episode_ext(policy, data.cfg, data.fleet, data.demand_array, seed, rho_max,
                          data.base_soc_charging, n_hour)
    row.update(rho_max=f"{rho_max:.1f}", time_s=round(time.time() - t0, 1))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--rhos", default=",".join(f"{r:.1f}" for r in RHOS if r != 0.0))
    ap.add_argument("--seeds", default=str(SEED))
    ap.add_argument("--n_hour", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "raw_results.csv"))
    args = ap.parse_args()
    policies = args.policies.split(",")
    rhos = [float(r) for r in args.rhos.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {(r["policy"], r["rho_max"]) for r in csv.DictReader(f)}
    tasks = [(p, r, s, args.n_hour) for r in rhos for p in policies for s in seeds
             if (p, f"{r:.1f}") not in done]
    print(f"{len(tasks)} episodes to run ({len(done)} already in {args.out})")
    if not tasks:
        return

    for r in {t[1] for t in tasks}:
        load_data(SimpleNamespace(rho_max=r))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    new_file = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as f, get_context("fork").Pool(min(args.workers, len(tasks))) as pool:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        for row in pool.imap_unordered(evaluate, tasks):
            writer.writerow(row)
            f.flush()
            print(f"{row['policy']:>12s} rho={row['rho_max']} profit={row['average_profit']:.3f} "
                  f"freq={row['out_of_limit_frequency']:.4f} ({row['time_s']}s)", flush=True)


if __name__ == "__main__":
    main()
