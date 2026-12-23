#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os

import numpy as np

from utility.config import SimConfig
from utility.taxi import PARAM_RANGES, PARAMS, TaxiMultiStation, convert_fleet_price, save_fleet

from ..data.data_loader import DATA_DIR, DELTA_NS


def draw_extra_fleet(cfg: SimConfig, n_extra: int) -> list:
    rng = np.random.default_rng()
    dm, tp = np.array(cfg.distance_matrix), np.array(cfg.position_transition_prob)
    fleet = []
    for _ in range(n_extra):
        p = {k: rng.uniform(*PARAM_RANGES[k]) for k in PARAMS}
        init_soc = rng.uniform(cfg.a, 0.994)
        init_position = int(rng.choice(cfg.M, p=tp))
        # drawn in the original price space (40-50), converted below like the main fleet
        fleet.append(TaxiMultiStation(cfg.capacity, cfg.consumption_rate, cfg.charging_rate, 40, 50,
                                      cfg.a, cfg.b, init_soc, init_position, cfg.M, dm, tp, **p))
    return convert_fleet_price(fleet)


def active_process(n0: int, delta_n: int, n_hour: int):
    n_active = n0 + np.round((np.random.default_rng().random(n_hour) - 0.5) * delta_n).astype(int)
    rng = np.random.default_rng()
    active = np.zeros(n0 + delta_n // 2, dtype=bool)
    active[:n0] = True
    masks = np.zeros((n_hour, len(active)), dtype=bool)
    for h in range(n_hour):
        current = int(active.sum())
        if delta_n > 0 and current < n_active[h]:
            idx = np.flatnonzero(~active)
            active[rng.choice(idx, size=min(n_active[h] - current, len(idx)), replace=False)] = True
        elif delta_n > 0 and current > n_active[h]:
            idx = np.flatnonzero(active)
            active[rng.choice(idx, size=min(current - n_active[h], len(idx)), replace=False)] = False
        masks[h] = active
    return masks.sum(1), masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_hour", type=int, default=1000)
    ap.add_argument("--out_dir", default=DATA_DIR)
    args = ap.parse_args()
    cfg = SimConfig()
    os.makedirs(os.path.join(args.out_dir, "ET_data"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "fleet_fluctuation"), exist_ok=True)
    save_fleet(os.path.join(args.out_dir, "ET_data", "extra_fleet.npz"),
               draw_extra_fleet(cfg, max(DELTA_NS) // 2))
    for dn in DELTA_NS:
        n_active, masks = active_process(cfg.N, dn, args.n_hour)
        np.savez_compressed(os.path.join(args.out_dir, "fleet_fluctuation", f"active_dN{dn}.npz"),
                            n_active=n_active, active=np.packbits(masks, axis=1))
        print(f"dN={dn}: pool {masks.shape[1]}, active {n_active.min()}..{n_active.max()}")


if __name__ == "__main__":
    main()
