from __future__ import annotations

import argparse
import multiprocessing as mp
import os

from . import absence, replay, simulate
from .data.data_loader import TABLE_OF_SEED

RESULTS_DIR = simulate.RESULTS_DIR
RAW_DIR = simulate.RAW_DIR
INTERMEDIATE_DIR = os.path.join(RESULTS_DIR, "intermediate")

RUNS = [("base", s) for s in sorted(TABLE_OF_SEED)] + [("away500", 5500), ("noise0.1_corr1", 5000)]
REPLAYS = [("base", s) for s in sorted(TABLE_OF_SEED)] + [("noise0.1_corr1", 5000)]


def scenario(tag):
    if tag == "base":
        return simulate.Scenario("base")
    if tag == "away500":
        return simulate.Scenario("away", n_away=500)
    return simulate.Scenario("noise", sigma=0.1, correction=True)


def _simulate(task):
    tag, seed, n_hour = task
    summary = simulate.run_episode(scenario(tag), seed, simulate.cm.load_artifacts(seed), n_hour,
                                   simulate.LOOKAHEAD, "per_vehicle", RAW_DIR, 0, True)
    return tag, seed, summary["mean_w_distance_online"], summary["runtime_sec"]


def _replay(task):
    tag, seed = task
    res = replay.replay_run(tag, seed, RAW_DIR, INTERMEDIATE_DIR)
    return tag, seed, res["screen_equal"], res["n_windows"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_hour", type=int, default=simulate.cm.N_HOUR_DEFAULT)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(INTERMEDIATE_DIR, exist_ok=True)
    with mp.get_context("fork").Pool(args.workers) as pool:
        for tag, seed, w, sec in pool.imap_unordered(_simulate, [(t, s, args.n_hour) for t, s in RUNS]):
            print(f"simulate {tag} W={w:.6f} ({sec / 60:.1f} min)", flush=True)
        for tag, seed, same, n in pool.imap_unordered(_replay, REPLAYS):
            print(f"replay {tag} identical={same}/{n}", flush=True)

    rows, checks = absence.analyse_seed(5500, 500, RAW_DIR)
    import csv
    for name, data in (("absence_slots.csv", rows), ("absence_checks.csv", [checks])):
        with open(os.path.join(INTERMEDIATE_DIR, name), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            wr.writeheader()
            wr.writerows(data)
    print("absence done", flush=True)


if __name__ == "__main__":
    main()
