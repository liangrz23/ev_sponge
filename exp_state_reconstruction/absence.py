
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

from . import core
from .simulate import RAW_DIR, RESULTS_DIR

INTERMEDIATE_DIR = os.path.join(RESULTS_DIR, "intermediate")
N = core.cm.N
K = core.N_BIN
PHASES = ("first_away", "last_away", "return", "after_return")


def phase_of(h: int, h_off: int, h_return: int, L: int) -> str:
    if h_off <= h < h_off + L:
        return PHASES[0]
    if h_off + L <= h < h_return:
        return PHASES[1]
    if h == h_return:
        return PHASES[2]
    if h_return < h <= h_return + L:
        return PHASES[3]
    raise ValueError(h)


def load(tag: str, seed: int, raw_dir: str):
    from .simulate import result_stem
    base = os.path.join(raw_dir, result_stem(tag, seed))
    with open(base + ".json") as f:
        meta = json.load(f)
    return meta, np.load(base + ".npz")


def analyse_seed(seed: int, n_away: int, raw_dir: str):
    meta_b, base = load("base", seed, raw_dir)
    meta_a, away = load(f"away{n_away}", seed, raw_dir)
    for key in ("n_hour", "n_warmup", "lookahead", "rng_mode", "reset_after_demand"):
        assert meta_b.get(key) == meta_a.get(key), f"paired runs differ ({key})"
    L, n_warmup = meta_a["lookahead"], meta_a["n_warmup"]
    h_off, h_return = meta_a["h_off"], meta_a["h_return"]
    away_ids = away["away_ids"]
    in_group = np.zeros(N, dtype=bool)
    in_group[away_ids] = True
    snap_hours = away["snap_hours"]
    soc_snap = away["soc_snap"]

    rows = []
    max_bound_excess = -np.inf
    max_truth_gap = 0.0
    for h in range(h_off, h_return + L + 1):
        phase = phase_of(h, h_off, h_return, L)
        for group, data in (("away", away), ("base", base)):
            off = data["ev_offset"]
            seen = np.zeros(N, dtype=bool)
            seen[data["ev_taxi"][off[h - L]:off[h]]] = True
            active = np.ones(N, dtype=bool)
            if group == "away" and h_off <= h < h_return:
                active[away_ids] = False
            n_active, n_window = int(active.sum()), int(seen.sum())
            assert n_active == int(data["n_active"][h])
            missing = active & ~seen
            off_in_window = seen & ~active
            q = missing.sum() / n_active
            a_off = off_in_window.sum() / n_window if n_window else float("nan")
            w = core.wasserstein(data["S_est"][h], data["S_true"][h])

            w_cov = bound = float("nan")
            if group == "away" and n_window:
                soc = soc_snap[int(np.searchsorted(snap_hours, h))]
                S_active = core.histogram(soc[active])
                max_truth_gap = max(max_truth_gap, float(np.abs(S_active - data["S_true"][h]).max()))
                w_cov = core.wasserstein(S_active, core.histogram(soc[seen]))
                bound = core.D_K * max(q, a_off)
                max_bound_excess = max(max_bound_excess, w_cov - bound)
            rows.append({
                "group": group, "t": h - n_warmup, "t0": h_return - n_warmup,
                "lookahead": L, "phase": phase,
                "N_active": n_active, "N_in_window": n_window,
                "N_overlap": int((active & seen).sum()),
                "N_missing": int(missing.sum()),
                "N_off_in_window": int(off_in_window.sum()),
                "N_missing_return_group": int((missing & in_group).sum()),
                "N_missing_other": int((missing & ~in_group).sum()),
                "q": repr(float(q)), "a_off": repr(float(a_off)), "w": repr(w),
                "w_coverage": repr(w_cov), "coverage_bound": repr(bound),
            })

    off_b, off_a = base["ev_offset"], away["ev_offset"]
    identical_before = bool(
        np.array_equal(base["lambdas"][:h_off], away["lambdas"][:h_off])
        and np.array_equal(base["S_true"][:h_off], away["S_true"][:h_off])
        and np.array_equal(base["S_est"][L:h_off + 1], away["S_est"][L:h_off + 1])
        and off_b[h_off] == off_a[h_off]
        and np.array_equal(base["ev_taxi"][:off_b[h_off]], away["ev_taxi"][:off_a[h_off]])
        and np.array_equal(base["ev_pre"][:off_b[h_off]], away["ev_pre"][:off_a[h_off]])
        and np.array_equal(base["ev_post"][:off_b[h_off]], away["ev_post"][:off_a[h_off]]))
    i_off = int(np.searchsorted(snap_hours, h_off))
    i_ret = int(np.searchsorted(snap_hours, h_return))
    drift = float(np.abs(soc_snap[i_off:i_ret + 1, away_ids] - soc_snap[i_off, away_ids]).max())
    ev_during = away["ev_taxi"][off_a[h_off]:off_a[h_return]]
    at_return = [r for r in rows if r["group"] == "away" and r["phase"] == "return"][0]
    checks = {
        "t0": h_return - n_warmup, "n_paired_hours": len(rows) // 2,
        "identical_before_interruption": int(identical_before),
        "max_level_change_while_away": repr(drift),
        "events_of_group_while_away": int(in_group[ev_during].sum()),
        "missing_return_group_at_return": at_return["N_missing_return_group"],
        "missing_other_at_return": at_return["N_missing_other"],
        "max_coverage_distance_minus_bound": repr(float(max_bound_excess)),
        "max_abs_gap_truth_vs_snapshot": repr(max_truth_gap),
    }
    return rows, checks


def main():
    ap = argparse.ArgumentParser(description="Coverage and error around an interruption")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--n_away", type=int, default=500)
    ap.add_argument("--raw_dir", type=str, default=RAW_DIR)
    ap.add_argument("--out_dir", type=str, default=INTERMEDIATE_DIR)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    all_rows, all_checks = [], []
    for seed in args.seeds:
        rows, checks = analyse_seed(seed, args.n_away, args.raw_dir)
        all_rows += rows
        all_checks.append(checks)
        print(f"[absence] seed={seed}: t0={checks['t0']} "
              f"identical_before={checks['identical_before_interruption']} "
              f"missing_at_return={checks['missing_return_group_at_return']}"
              f"+{checks['missing_other_at_return']}", flush=True)
    for name, data in (("absence_slots.csv", all_rows), ("absence_checks.csv", all_checks)):
        with open(os.path.join(args.out_dir, name), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            wr.writeheader()
            wr.writerows(data)


if __name__ == "__main__":
    main()
