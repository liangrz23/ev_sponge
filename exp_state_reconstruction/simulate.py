
from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from scipy.stats import wasserstein_distance

from . import common as cm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
RAW_DIR = os.path.join(RESULTS_DIR, "raw")

N = cm.N
M = cm.M
N_BIN = cm.N_BIN
CONSUMPTION_RATE = cm.CONSUMPTION_RATE
LOOKAHEAD = math.ceil(1 / CONSUMPTION_RATE)


def result_stem(tag: str, seed: int) -> str:
    from .data.data_loader import TABLE_OF_SEED
    role = TABLE_OF_SEED[int(seed)]
    return f"{tag}_{role}" if tag == "base" else tag
U_VALUES = np.linspace(0, 0.99, N_BIN)

VEHICLE_STREAM = 0
AWAY_STREAM = 1

_CTX = None


@dataclass
class Scenario:
    name: str
    sigma: float = 0.0
    correction: bool = False
    e_min: float = 0.005
    n_away: int = 0

    def tag(self) -> str:
        if self.name == "base":
            return "base"
        if self.name == "away":
            return f"away{self.n_away}"
        return f"noise{self.sigma}_corr{int(self.correction)}"


def away_schedule(n_hour: int, n_warmup: int, lookahead: int = LOOKAHEAD) -> Dict[str, int]:
    if n_hour < 3 * lookahead + 1:
        raise ValueError(f"n_hour must be at least {3 * lookahead + 1} for the away scenario")
    t0 = 2 * lookahead + (n_hour - (3 * lookahead + 1)) // 2
    return {"t0": t0, "h_off": n_warmup + t0 - 2 * lookahead, "h_return": n_warmup + t0}


class RecordingEstimator(cm.StateEstimator):

    def __init__(self, lookahead, consumption_rate, n_bin, fleet_size,
                 sigma: float = 0.0,
                 noise_rng: Optional[np.random.Generator] = None,
                 part_rng: Optional[np.random.Generator] = None,
                 project: bool = False, pre_soc_max: float = 0.7):
        super().__init__(lookahead, consumption_rate, n_bin, fleet_size)
        self.sigma = float(sigma)
        self.noise_rng = noise_rng
        self.part_rng = part_rng
        self.project = bool(project)
        self.pre_soc_max = float(pre_soc_max)

    def record_charging(self, t, charging_current_socs, charging_next_socs):
        if self.sigma > 0 and len(charging_current_socs) > 0:
            cur = np.clip(
                np.asarray(charging_current_socs, dtype=float)
                + self.noise_rng.normal(0.0, self.sigma, len(charging_current_socs)),
                0.0, 1.0,
            )
            nxt = np.clip(
                np.asarray(charging_next_socs, dtype=float)
                + self.noise_rng.normal(0.0, self.sigma, len(charging_next_socs)),
                0.0, 1.0,
            )
            if self.project:
                cur = np.clip(cur, 0.0, self.pre_soc_max)
                k = len(nxt)
                lo, hi = 1 - self.consumption_rate, 0.994
                nxt = np.round(self.part_rng.uniform(lo, hi, k), 2)
            cur = cur.tolist()
            nxt = list(np.asarray(nxt).tolist())
        else:
            cur = list(charging_current_socs)
            nxt = list(charging_next_socs)
        cm.StateEstimator.record_charging(self, t, cur, nxt)


class LowSocCorrector:

    def __init__(self, e_min: float = 0.005, n_bin: int = N_BIN):
        self.e_min = float(e_min)
        self.n_bin = n_bin

    def socs_to_distribution(self, socs):
        counts = np.zeros(self.n_bin)
        n_flag = 0
        for soc in socs:
            if soc < self.e_min:
                n_flag += 1
            else:
                counts[min(round(soc * self.n_bin), self.n_bin - 1)] += 1
        kept = counts.sum()
        if kept == 0:
            return np.full(self.n_bin, 1.0 / self.n_bin), 1.0
        return counts / kept, n_flag / len(socs)


def distribution_of_active(taxis, active) -> np.ndarray:
    counts = np.zeros(N_BIN)
    n_active = 0
    for taxi, on in zip(taxis, active):
        if on:
            counts[min(round(taxi.soc * N_BIN), N_BIN - 1)] += 1
            n_active += 1
    return counts / n_active


def run_episode(scn: Scenario, seed: int, ctx, n_hour: int, n_warmup: int,
                rng_mode: str, out_dir: str, log_every: int = 0,
                reseed_after_demand: bool = False) -> Dict:
    total = n_warmup + n_hour
    lookahead = LOOKAHEAD

    random.seed(seed)
    np.random.seed(seed)

    all_taxis = copy.deepcopy(ctx.all_taxis_template)
    demand_array = ctx.demand_array
    assert len(demand_array) >= total

    noise_rng = part_rng = None
    if scn.sigma > 0:
        noise_rng = np.random.default_rng(
            1_000_003 * (seed + 1) + int(round(scn.sigma * 1e6)) + 17)
        part_rng = np.random.default_rng(
            7_000_003 * (seed + 1) + int(round(scn.sigma * 1e6)) + 23)
    active_correction = scn.correction and scn.sigma > 0
    estimator = RecordingEstimator(lookahead, CONSUMPTION_RATE, N_BIN, N, scn.sigma,
                                   noise_rng, part_rng, project=active_correction)
    corrector = LowSocCorrector(scn.e_min) if active_correction else None

    active = np.ones(N, dtype=bool)
    away_ids = np.zeros(0, dtype=np.int64)
    sched = None
    snap_hours = []
    if scn.name == "away":
        sched = away_schedule(n_hour, n_warmup, lookahead)
        away_rng = np.random.default_rng(np.random.SeedSequence([seed, AWAY_STREAM]))
        away_ids = np.sort(away_rng.choice(N, size=scn.n_away, replace=False))
        snap_hours = list(range(sched["h_off"] - 1, min(total, sched["h_return"] + lookahead + 2)))
    snap_set = set(snap_hours)
    soc_snap = []

    S_true = np.zeros((total, N_BIN))
    S_est = np.full((total, N_BIN), np.nan)
    n_active_arr = np.zeros(total, dtype=np.int32)
    flag_frac = np.zeros(total)
    rand_state = np.zeros((total, 625), dtype=np.uint32)
    lambdas = np.zeros((total, M))
    demand = np.zeros((total, M, 2))
    station_charging_arr = np.zeros((total, M))
    reward_arr = np.zeros(total)
    revenue_arr = np.zeros(total)
    punishment_arr = np.zeros(total)
    total_charging_arr = np.zeros(total)
    net_revenue_arr = np.zeros(total)
    violation_amount_arr = np.zeros(total)
    violation_count_arr = np.zeros(total, dtype=np.int32)
    w_online = np.full(total, np.nan)

    ev_offset = np.zeros(total + 1, dtype=np.int64)
    ev_taxi, ev_station = [], []
    ev_pre, ev_post, ev_pre_clean, ev_post_clean = [], [], [], []

    t_start = time.time()
    for h in range(total):
        if sched is not None:
            if h == sched["h_off"]:
                active[away_ids] = False
            if h == sched["h_return"]:
                active[away_ids] = True
        n_active = int(active.sum())
        n_active_arr[h] = n_active
        if h in snap_set:
            soc_snap.append(np.array([taxi.soc for taxi in all_taxis], dtype=np.float64))

        if n_active == N:
            real_distribution = cm.distribution_from_taxis(all_taxis, N_BIN, N)
        else:
            real_distribution = distribution_of_active(all_taxis, active)
        S_true[h] = real_distribution

        if h < lookahead:
            current_distribution = cm.distribution_from_taxis(all_taxis, N_BIN, N)
        else:
            rand_state[h] = np.asarray(random.getstate()[1], dtype=np.uint32)
            predicted_socs = estimator.predict_socs(h)
            if corrector is not None:
                current_distribution, flag_frac[h] = corrector.socs_to_distribution(predicted_socs)
            else:
                current_distribution = estimator.socs_to_distribution(predicted_socs)
            S_est[h] = current_distribution
            w_online[h] = wasserstein_distance(
                U_VALUES, U_VALUES, current_distribution, real_distribution)

        lambda_vector = cm.bellman_policy_with_G_and_statistics(
            ctx, current_distribution, demand_array[h])
        lambdas[h] = lambda_vector
        demand[h] = np.asarray(demand_array[h])

        if rng_mode == "per_vehicle":
            vehicle_seeds = np.random.SeedSequence([seed, VEHICLE_STREAM, h]).generate_state(N).tolist()
        else:
            vehicle_seeds = None

        charging_current_socs, charging_next_socs = [], []
        hour_taxi, hour_station = [], []
        station_charging = np.zeros(M)
        active_now = active.tolist()
        for i, taxi in enumerate(all_taxis):
            if not active_now[i]:
                continue
            if vehicle_seeds is not None:
                np.random.seed(vehicle_seeds[i])
            init_soc = taxi.soc
            charging, charging_station, soc, _, _ = taxi.step_evenly_charging_with_round(
                lambda_vector, with_random=True
            )
            if charging:
                station_charging[charging_station] += (1 - init_soc)
                charging_current_socs.append(init_soc)
                charging_next_socs.append(soc)
                hour_taxi.append(i)
                hour_station.append(int(charging_station))

        estimator.record_charging(h, charging_current_socs, charging_next_socs)
        stored = estimator.charging_records[h]
        ev_taxi.extend(hour_taxi)
        ev_station.extend(hour_station)
        ev_pre.extend(stored["current_socs"])
        ev_post.extend(stored["next_socs"])
        if scn.sigma > 0:
            ev_pre_clean.extend(charging_current_socs)
            ev_post_clean.extend(charging_next_socs)
        ev_offset[h + 1] = len(ev_taxi)
        station_charging_arr[h] = station_charging

        reward, revenue, punishment = cm.calculate_reward(
            lambda_vector, station_charging, demand_array[h], cm.PUNISHMENT_FACTOR)
        reward_arr[h], revenue_arr[h], punishment_arr[h] = reward, revenue, punishment
        tc, nr, tv, hv = cm.calc_net_revenue_and_violation(
            station_charging, demand_array[h], cm.PUNISHMENT_FACTOR)
        total_charging_arr[h], net_revenue_arr[h] = tc, nr
        violation_amount_arr[h], violation_count_arr[h] = tv, hv

        if log_every and (h + 1) % log_every == 0:
            print(f"[{scn.tag()} seed={seed}] hour {h + 1}/{total} "
                  f"avg_profit={reward_arr[:h + 1].mean():.1f} "
                  f"({time.time() - t_start:.0f}s)", flush=True)

    test = slice(n_warmup, total)
    power_ratios = np.where(total_charging_arr[test] > 0,
                            violation_amount_arr[test] / np.maximum(total_charging_arr[test], 1e-300),
                            0.0)
    w_test = w_online[test]
    summary = {
        "tag": scn.tag(), "scenario": scn.name,
        "n_hour": int(n_hour), "n_warmup": int(n_warmup), "lookahead": int(lookahead),
        "rng_mode": rng_mode, "reset_after_demand": int(reseed_after_demand),
        "sigma": float(scn.sigma),
        "correction": int(scn.correction), "e_min": float(scn.e_min),
        "n_away": int(scn.n_away),
        "average_profit": float(reward_arr[test].sum() / n_hour),
        "average_revenue": float(revenue_arr[test].sum() / n_hour),
        "average_punishment": float(punishment_arr[test].sum() / n_hour),
        "average_net_revenue": float(np.mean(net_revenue_arr[test])),
        "out_of_limit_power_ratio": float(np.mean(power_ratios)),
        "out_of_limit_frequency": float(violation_count_arr[test].sum() / (M * n_hour)),
        "violation_count": float(violation_count_arr[test].sum()),
        "mean_w_distance_online": float(np.nanmean(w_test)) if np.isfinite(w_test).any() else 0.0,
        "mean_flagged_fraction": float(flag_frac[max(n_warmup, lookahead):].mean()) if corrector else 0.0,
        "n_events": int(len(ev_taxi)),
        "runtime_sec": float(time.time() - t_start),
    }
    if sched is not None:
        summary.update({k: int(v) for k, v in sched.items()})

    os.makedirs(out_dir, exist_ok=True)
    arrays = dict(
        S_true=S_true, S_est=S_est, n_active=n_active_arr, flag_frac=flag_frac,
        rand_state=rand_state, lambdas=lambdas, demand=demand,
        station_charging=station_charging_arr, reward=reward_arr,
        ev_offset=ev_offset,
        ev_taxi=np.asarray(ev_taxi, dtype=np.int32),
        ev_station=np.asarray(ev_station, dtype=np.int8),
        ev_pre=np.asarray(ev_pre, dtype=np.float64),
        ev_post=np.asarray(ev_post, dtype=np.float64),
        away_ids=away_ids,
        snap_hours=np.asarray(snap_hours, dtype=np.int64),
        soc_snap=(np.asarray(soc_snap, dtype=np.float64) if soc_snap
                  else np.zeros((0, N), dtype=np.float64)),
    )
    if scn.sigma > 0:
        arrays["ev_pre_clean"] = np.asarray(ev_pre_clean, dtype=np.float64)
        arrays["ev_post_clean"] = np.asarray(ev_post_clean, dtype=np.float64)
    base = os.path.join(out_dir, result_stem(scn.tag(), seed))
    np.savez_compressed(base + ".npz", **arrays)
    with open(base + ".json", "w") as f:
        json.dump(summary, f, indent=1)
    return summary


def _run_task(task):
    scn, seed, n_hour, n_warmup, rng_mode, out_dir, overwrite, log_every, reseed = task
    base = os.path.join(out_dir, result_stem(scn.tag(), seed))
    if os.path.exists(base + ".npz") and os.path.exists(base + ".json") and not overwrite:
        return scn.tag(), seed, None
    return scn.tag(), seed, run_episode(scn, seed, cm.load_artifacts(seed), n_hour, n_warmup, rng_mode,
                                        out_dir, log_every, reseed)


def main():
    global _CTX
    ap = argparse.ArgumentParser(description="Closed-loop simulation with event logging")
    ap.add_argument("--scenarios", type=str, nargs="+", required=True,
                    choices=["base", "away", "noise"])
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--n_hour", type=int, default=cm.N_HOUR_DEFAULT,
                    help="number of test hours")
    ap.add_argument("--n_warmup", type=int, default=LOOKAHEAD,
                    help="hours simulated before the test hours (not scored)")
    ap.add_argument("--rng_mode", type=str, default="per_vehicle",
                    choices=["per_vehicle", "global"])
    ap.add_argument("--reseed_after_demand", action="store_true",
                    help="set the seed a second time right after the demand sequence is drawn")
    ap.add_argument("--sigma", type=float, default=0.1, help="noise level of scenario 'noise'")
    ap.add_argument("--correction", action="store_true",
                    help="apply the record correction in scenario 'noise'")
    ap.add_argument("--e_min", type=float, default=0.005)
    ap.add_argument("--n_away", type=int, default=500, help="group size of scenario 'away'")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out_dir", type=str, default=RAW_DIR)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--log_every", type=int, default=0)
    args = ap.parse_args()

    scenarios = []
    for name in args.scenarios:
        if name == "base":
            scenarios.append(Scenario("base"))
        elif name == "away":
            scenarios.append(Scenario("away", n_away=args.n_away))
        else:
            scenarios.append(Scenario("noise", sigma=args.sigma, correction=args.correction,
                                      e_min=args.e_min))

    tasks = [(scn, seed, args.n_hour, args.n_warmup, args.rng_mode, args.out_dir,
              args.overwrite, args.log_every, args.reseed_after_demand)
             for scn in scenarios for seed in args.seeds]

    def report(tag, seed, summary):
        if summary is None:
            print(f"[simulate] {tag} seed={seed}: skipped (exists)", flush=True)
        else:
            print(f"[simulate] {tag} seed={seed}: profit={summary['average_profit']:.2f} "
                  f"viol_freq={summary['out_of_limit_frequency']:.4f} "
                  f"W_online={summary['mean_w_distance_online']:.6f} "
                  f"({summary['runtime_sec'] / 60:.1f} min)", flush=True)

    if args.jobs > 1:
        with mp.get_context("fork").Pool(args.jobs) as pool:
            for tag, seed, summary in pool.imap_unordered(_run_task, tasks):
                report(tag, seed, summary)
    else:
        for task in tasks:
            report(*_run_task(task))


if __name__ == "__main__":
    main()
