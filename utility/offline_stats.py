from __future__ import annotations

import numpy as np

from .config import SimConfig

N_SOC = 101


def soc_index(k: int, n_bin: int) -> int:
    return int(round(round(k / n_bin, 2) * 100))


def collect_statistics(cfg: SimConfig, fleet, lambda_combinations, n_history: int = 10000, log=print):
    J = len(lambda_combinations)
    action_count = np.zeros((N_SOC, J, cfg.M + 1))
    station_total = np.zeros(cfg.M)
    states = np.zeros((n_history, cfg.n_bin))
    for h in range(n_history):
        if h % 1000 == 0:
            log(f"statistics hour {h}/{n_history}")
        j = np.random.randint(J)
        lam = np.array(lambda_combinations[j])
        for taxi in fleet:
            soc = round(taxi.soc, 2)
            charging, station, _, _, _ = taxi.step_evenly_charging_with_round(lam, with_random=True)
            if charging:
                action_count[int(round(soc * 100)), j, station + 1] += 1
                station_total[station] += 1 - soc
            else:
                action_count[int(round(soc * 100)), j, 0] += 1
        for taxi in fleet:
            states[h, min(round(taxi.soc * cfg.n_bin), cfg.n_bin - 1)] += 1
    states /= cfg.N
    return {"action_count": action_count, "average_station_charging": station_total / n_history,
            "history_states": states}


def action_probabilities(cfg: SimConfig, action_count: np.ndarray) -> np.ndarray:
    prob = np.zeros_like(action_count)
    for s in range(N_SOC):
        soc = round(s / 100, 2)
        for j in range(action_count.shape[1]):
            total = np.sum(action_count[s, j])
            if total > 0:
                prob[s, j] = action_count[s, j] / total
            elif soc > cfg.b:
                prob[s, j, 0] = 1
            elif soc <= cfg.a:
                prob[s, j, 1:] = 1 / cfg.M
            else:
                prob[s, j] = 1 / (cfg.M + 1)
    return prob


def soc_tables(cfg: SimConfig, prob: np.ndarray, n_draw: int = 1000):
    if_charge = np.zeros(cfg.n_bin)
    for _ in range(n_draw):
        soc = round(np.random.uniform(1 - cfg.consumption_rate, 0.994), 2)
        if_charge[min(round(soc * cfg.n_bin), cfg.n_bin - 1)] += 1
    if_charge /= n_draw
    n_soc, J, _ = prob.shape
    charging = np.zeros((n_soc, J, cfg.M))
    transition = np.zeros((n_soc, J, cfg.n_bin))
    for s in range(n_soc):
        soc = round(s / 100, 2)
        level = max(round((soc - cfg.consumption_rate) * cfg.n_bin), 0)
        for j in range(J):
            charging[s, j] = prob[s, j, 1:] * (1 - soc)
            transition[s, j] = if_charge * (1 - prob[s, j, 0])
            transition[s, j, level] += prob[s, j, 0]
    return charging, transition
