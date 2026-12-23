
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import time
from collections import Counter

import numpy as np

from . import core
from .simulate import LowSocCorrector, RAW_DIR, RESULTS_DIR

INTERMEDIATE_DIR = os.path.join(RESULTS_DIR, "intermediate")

N = core.cm.N
K = core.N_BIN
CR = core.CONSUMPTION_RATE


def load_run(tag: str, seed: int, raw_dir: str):
    from .simulate import result_stem
    base = os.path.join(raw_dir, result_stem(tag, seed))
    with open(base + ".json") as f:
        meta = json.load(f)
    return meta, np.load(base + ".npz")


def replay_run(tag: str, seed: int, raw_dir: str, out_dir: str, max_windows: int = 0):
    meta, data = load_run(tag, seed, raw_dir)
    L = meta["lookahead"]
    total = meta["n_warmup"] + meta["n_hour"]
    hours = [h for h in range(meta["n_warmup"], total) if h >= L]
    if max_windows:
        hours = hours[:max_windows]
    n_win = len(hours)

    off = data["ev_offset"]
    ev_taxi, ev_pre, ev_post = data["ev_taxi"], data["ev_pre"], data["ev_post"]
    taxi_h = [ev_taxi[off[h]:off[h + 1]].tolist() for h in range(total)]
    pre_h = [ev_pre[off[h]:off[h + 1]].tolist() for h in range(total)]
    post_h = [ev_post[off[h]:off[h + 1]].tolist() for h in range(total)]
    rand_state = data["rand_state"]
    S_est_online = data["S_est"]
    corrector = (LowSocCorrector(meta["e_min"])
                 if meta["correction"] and meta["sigma"] > 0 else None)

    win = {name: np.zeros(n_win, dtype=np.int64) for name in (
        "N_total", "F", "R", "f", "u", "n_raw", "n_added", "n_cut", "cut_first", "cut_later",
        "first_added")}
    init_w = np.full(n_win, np.nan)
    init_bound = np.full(n_win, np.nan)
    S_screen = np.zeros((n_win, K))
    S_first = np.zeros((n_win, K))
    screen_equal = np.zeros(n_win, dtype=bool)

    sc = {name: np.zeros((n_win, L), dtype=np.int64) for name in (
        "m", "ver", "mis", "no_entry", "multiple")}
    sc_cost = np.zeros((n_win, L))
    fi = {name: np.zeros((n_win, L), dtype=np.int64) for name in ("m", "r", "missing")}
    fi_d = np.zeros((n_win, L))
    fi_cost_alg = np.zeros((n_win, L))
    fi_w = np.zeros((n_win, L))
    fi_U_count = np.zeros((n_win, L))
    fi_U_energy = np.zeros((n_win, L))

    for w_idx, h in enumerate(hours):
        base_t = h - L

        seen = set()
        scr_vals, scr_org, scr_first = [], [], []
        fid_vals, fid_org = [], []
        F = R = f = u = 0
        for delta in range(L):
            hour = base_t + delta
            for v, y in zip(taxi_h[hour], pre_h[hour]):
                is_first = v not in seen
                if delta == 0:
                    x, keep = y, True
                else:
                    x = y + CR * delta
                    keep = x <= 1
                if is_first:
                    seen.add(v)
                    F += 1
                    f += (not keep)
                    fid_vals.append(min(1.0, x))
                    fid_org.append(v)
                else:
                    R += 1
                    u += keep
                if keep:
                    scr_vals.append(x)
                    scr_org.append(v)
                    scr_first.append(is_first)
        n_raw = len(scr_vals)
        win["N_total"][w_idx], win["F"][w_idx], win["R"][w_idx] = F + R, F, R
        win["f"][w_idx], win["u"][w_idx], win["n_raw"][w_idx] = f, u, n_raw
        if F > 0 and n_raw > 0:
            init_w[w_idx] = core.wasserstein(core.histogram(scr_vals), core.histogram(fid_vals))
            init_bound[w_idx] = core.D_K * max(f / F, u / n_raw)

        vals, origin, n_added, cut_idx = core.fill_or_cut(scr_vals, scr_org, N)
        win["n_added"][w_idx] = n_added
        win["n_cut"][w_idx] = len(cut_idx)
        win["cut_first"][w_idx] = sum(scr_first[i] for i in cut_idx)
        win["cut_later"][w_idx] = len(cut_idx) - win["cut_first"][w_idx]
        ids = list(range(len(vals)))
        owned = Counter(o for o in origin if o >= 0)

        random.setstate((3, tuple(int(x) for x in rand_state[h]), None))
        for delta in range(L):
            hour = base_t + delta
            tx = taxi_h[hour]
            vals, ids, matched, cost = core.labelled_forward_step(
                vals, ids, pre_h[hour], post_h[hour])
            ver = mis = no_entry = multiple = 0
            for v, a in zip(tx, matched):
                c = owned.get(v, 0)
                if c == 1:
                    ver += 1
                    mis += (origin[a] != v)
                elif c == 0:
                    no_entry += 1
                else:
                    multiple += 1
            sc["m"][w_idx, delta] = len(tx)
            sc["ver"][w_idx, delta], sc["mis"][w_idx, delta] = ver, mis
            sc["no_entry"][w_idx, delta], sc["multiple"][w_idx, delta] = no_entry, multiple
            sc_cost[w_idx, delta] = cost
        if corrector is not None:
            S_screen[w_idx] = corrector.socs_to_distribution(vals)[0]
        else:
            S_screen[w_idx] = core.histogram(vals)
        screen_equal[w_idx] = np.array_equal(S_screen[w_idx], S_est_online[h])

        vals, origin, n_added, _ = core.fill_or_cut(fid_vals, fid_org, N)
        win["first_added"][w_idx] = n_added
        n = len(vals)
        ids = list(range(n))
        uid_of_taxi = {o: i for i, o in enumerate(origin) if o >= 0}
        rng = random.Random()
        rng.setstate((3, tuple(int(x) for x in rand_state[h]), None))
        for delta in range(L):
            hour = base_t + delta
            tx, pre, post = taxi_h[hour], pre_h[hour], post_h[hour]
            sv, su = core.sort_entries(vals, ids)
            x = np.asarray(sv, dtype=np.float64)
            uid_sorted = np.asarray(su, dtype=np.int64)
            m = len(tx)
            fi["m"][w_idx, delta] = m
            if m == 0:
                jitter = np.asarray([rng.uniform(-core.JITTER, core.JITTER) for _ in range(n)])
                vals, ids = np.maximum(0.0, x - CR - jitter).tolist(), su
                continue

            pos_of_uid = np.empty(n, dtype=np.int64)
            pos_of_uid[uid_sorted] = np.arange(n)
            chosen, cost_alg = core.greedy_match(list(sv), list(su), pre)
            sel_alg = np.zeros(n, dtype=bool)
            sel_alg[pos_of_uid[chosen]] = True
            keep = ~sel_alg
            jitter = np.zeros(n)
            jitter[keep] = [rng.uniform(-core.JITTER, core.JITTER) for _ in range(n - m)]
            decayed_alg = np.maximum(0.0, x[keep] - CR - jitter[keep])

            missing = sum(v not in uid_of_taxi for v in tx)
            fi["missing"][w_idx, delta] = missing
            if missing == 0:
                own = [uid_of_taxi[v] for v in tx]
                pos_own = pos_of_uid[own]
                sel_id = np.zeros(n, dtype=bool)
                sel_id[pos_own] = True
                r = m - len(set(chosen) & set(own))
                d = float(np.abs(x[pos_own] - np.asarray(pre)).mean())
                takers = np.flatnonzero(sel_alg & ~sel_id)
                donors = np.flatnonzero(sel_id & keep)
                assert len(takers) == len(donors) == r
                jitter_id = jitter.copy()
                jitter_id[takers] = jitter[donors]
                decayed_id = np.maximum(0.0, x[~sel_id] - CR - jitter_id[~sel_id])
                post_counts = np.bincount(core.bin_index(post), minlength=K)
                h_alg = (np.bincount(core.bin_index(decayed_alg), minlength=K) + post_counts) / n
                h_id = (np.bincount(core.bin_index(decayed_id), minlength=K) + post_counts) / n
                eta = r / m
                fi["r"][w_idx, delta] = r
                fi_d[w_idx, delta] = d
                fi_cost_alg[w_idx, delta] = cost_alg
                fi_w[w_idx, delta] = core.wasserstein(h_alg, h_id)
                fi_U_count[w_idx, delta] = (m / n) * core.D_K * eta
                fi_U_energy[w_idx, delta] = (m / n) * (2.0 * d + eta / K)

            vals = decayed_alg.tolist() + list(post)
            ids = uid_sorted[keep].tolist() + list(chosen)
        S_first[w_idx] = core.histogram(vals)

    os.makedirs(out_dir, exist_ok=True)
    from .simulate import result_stem
    out = os.path.join(out_dir, f"replay_{result_stem(tag, seed)}.npz")
    np.savez_compressed(
        out, hours=np.asarray(hours, dtype=np.int64), n_warmup=np.int64(meta["n_warmup"]),
        S_true=data["S_true"][hours], S_screen=S_screen, S_first=S_first,
        screen_equal=screen_equal, init_w=init_w, init_bound=init_bound,
        sc_cost=sc_cost, fi_d=fi_d, fi_cost_alg=fi_cost_alg, fi_w=fi_w,
        fi_U_count=fi_U_count, fi_U_energy=fi_U_energy,
        **{f"win_{k}": v for k, v in win.items()},
        **{f"sc_{k}": v for k, v in sc.items()},
        **{f"fi_{k}": v for k, v in fi.items()},
    )
    return {
        "tag": tag, "n_windows": n_win,
        "screen_equal": int(screen_equal.sum()),
        "mismatch_rate": float(sc["mis"].sum() / max(1, sc["ver"].sum())),
        "wrong_selection_rate": float(fi["r"].sum() / max(1, fi["m"].sum())),
    }


def _task(args):
    tag, seed, raw_dir, out_dir, overwrite, max_windows = args
    from .simulate import result_stem
    out = os.path.join(out_dir, f"replay_{result_stem(tag, seed)}.npz")
    if os.path.exists(out) and not overwrite:
        return tag, seed, None, 0.0
    t0 = time.time()
    return tag, seed, replay_run(tag, seed, raw_dir, out_dir, max_windows), time.time() - t0


def main():
    ap = argparse.ArgumentParser(description="Replay the state estimator with entry identities")
    ap.add_argument("--tags", type=str, nargs="+", required=True,
                    help="run tags as written by simulate.py, e.g. base noise0.1_corr1")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--raw_dir", type=str, default=RAW_DIR)
    ap.add_argument("--out_dir", type=str, default=INTERMEDIATE_DIR)
    ap.add_argument("--max_windows", type=int, default=0,
                    help="replay only the first windows (0 = all); for quick checks")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    tasks = [(tag, seed, args.raw_dir, args.out_dir, args.overwrite, args.max_windows)
             for tag in args.tags for seed in args.seeds]

    def report(tag, seed, res, dt):
        if res is None:
            print(f"[replay] {tag} seed={seed}: skipped (exists)", flush=True)
        else:
            print(f"[replay] {tag} seed={seed}: windows={res['n_windows']} "
                  f"identical_to_controller={res['screen_equal']} "
                  f"mismatch={res['mismatch_rate']:.4f} "
                  f"wrong_selection={res['wrong_selection_rate']:.4f} ({dt / 60:.1f} min)",
                  flush=True)

    if args.jobs > 1:
        with mp.get_context("fork").Pool(args.jobs) as pool:
            for res in pool.imap_unordered(_task, tasks):
                report(*res)
    else:
        for task in tasks:
            report(*_task(task))


if __name__ == "__main__":
    main()
