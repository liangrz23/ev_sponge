from __future__ import annotations

import argparse
import multiprocessing as mp
import os
from types import SimpleNamespace

import numpy as np

from . import common as cm
from .data.data_loader import FLEET_SIZES, load_data

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
RAW_DIR = os.path.join(RESULTS_DIR, "raw")


def _run_one(task):
    fleet_size, seed, n_hour = task
    data = load_data(SimpleNamespace(fleet_size=fleet_size))
    res = cm.run_episode(data, seed, n_hour)
    np.savez_compressed(os.path.join(RAW_DIR, f"slots_N{fleet_size}.npz"), **res)
    return fleet_size, float(res["w"].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=cm.SEED)
    ap.add_argument("--n_hour", type=int, default=cm.N_HOUR)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    os.makedirs(RAW_DIR, exist_ok=True)
    tasks = [(n, args.seed, args.n_hour) for n in sorted(FLEET_SIZES, reverse=True)]
    if args.workers > 1:
        with mp.get_context("fork").Pool(args.workers) as pool:
            results = pool.map(_run_one, tasks)
    else:
        results = [_run_one(t) for t in tasks]
    for n, mean_w in results:
        print(f"N={n} mean_W={mean_w:.5f}", flush=True)


if __name__ == "__main__":
    main()
