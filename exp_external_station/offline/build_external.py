#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from types import SimpleNamespace

import numpy as np

from utility.value_iteration import reward_matrix, value_iteration

from ..data.data_loader import DATA_DIR, load_data
from ..external import outflow_factor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rhos", default="0.1,0.2,0.3,0.4,0.5")
    ap.add_argument("--vi_iters", type=int, default=500)
    ap.add_argument("--out_dir", default=DATA_DIR)
    args = ap.parse_args()
    data = load_data(SimpleNamespace())
    cfg, s = data.cfg, data.sponge
    state_charging = np.load(os.path.join(DATA_DIR, "sponge", "state_charging.npy"))
    for rho_max in (float(r) for r in args.rhos.split(",")):
        out = os.path.join(args.out_dir, f"rho{rho_max:.2f}")
        os.makedirs(out, exist_ok=True)
        G = reward_matrix(cfg, state_charging * outflow_factor(cfg, rho_max)[None], data.demand_set)
        np.save(os.path.join(out, "G.npy"), G)
        np.save(os.path.join(out, "V.npy"), value_iteration(s.F, G, s.H, cfg.gamma, args.vi_iters))
        print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
