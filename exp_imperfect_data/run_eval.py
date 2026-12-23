#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import time
from multiprocessing import get_context
from types import SimpleNamespace

from .data.data_loader import SETTINGS, load_data
from .policies.pi_S import SpongePolicy
from .records import make_estimator, run_episode_imperfect

HERE = os.path.dirname(os.path.abspath(__file__))
COLUMNS = ["defect", "level", "average_profit", "average_revenue", "average_punishment",
           "average_net_revenue", "out_of_limit_power_ratio", "out_of_limit_frequency", "violation_count"]


def evaluate(task):
    defect, level, seed, n_hour = task
    data = load_data(SimpleNamespace(seed=seed, defect=defect, level=level))
    estimator = make_estimator(defect, data.cfg, level, data.inject, data.impute, data.soc_charging)
    t0 = time.time()
    draw = None if defect == "noisy" else (data.dense_demand_set, data.H_dense)
    row = run_episode_imperfect(SpongePolicy(data), data.cfg, data.fleet, data.demand_array, seed, estimator, n_hour,
                                demand_draw=draw)
    row.update(defect=defect, level=level, time_s=round(time.time() - t0, 1))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--defects", default=",".join(SETTINGS))
    ap.add_argument("--levels", default="", help="subset of levels (default: non-zero levels of each table)")
    ap.add_argument("--n_hour", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "raw_results.csv"))
    args = ap.parse_args()
    subset = {float(x) for x in args.levels.split(",")} if args.levels else None

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {(r["defect"], float(r["level"])) for r in csv.DictReader(f)}
    tasks = [(d, lv, SETTINGS[d][0], args.n_hour) for d in args.defects.split(",")
             for lv in SETTINGS[d][2]
             if (float(lv) in subset if subset is not None else float(lv) != 0.0)
             and (d, float(lv)) not in done]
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
            print(f"{row['defect']:>10s} level={row['level']} profit={row['average_profit']:.3f} "
                  f"freq={row['out_of_limit_frequency']:.4f} ({row['time_s']}s)", flush=True)


if __name__ == "__main__":
    main()
