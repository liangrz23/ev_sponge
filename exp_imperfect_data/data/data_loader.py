from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np

from utility.config import SimConfig
from utility.demand import build_demand_sets, build_H_dense, load_demand_array
from utility.taxi import load_fleet

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
CFG = SimConfig()
SETTINGS = {
    "noisy": (109, 350, (0.0, 0.02, 0.04, 0.06, 0.08, 0.10)),
    "missing": (834, 0, (0.0, 0.05, 0.10, 0.15, 0.20)),
    "delayed": (1000, 1, (0, 1, 2, 3)),
    "incomplete": (3310, 4, (0.0, 0.05, 0.10, 0.15, 0.20)),
}
_CACHE = {}


def _npy(*p):
    return np.load(os.path.join(DATA_DIR, *p))


def _base():
    avg = _npy("ET_data", "average_station_charging.npy")
    demand_set, dense_demand_set = build_demand_sets(CFG, avg)
    sponge = SimpleNamespace(**{k: _npy("sponge", f"{k}.npy") for k in
                                ("centers", "center_quantiles", "F", "G", "V", "H")})
    return SimpleNamespace(cfg=CFG, fleet=load_fleet(os.path.join(DATA_DIR, "ET_data", "fleet.npz")),
                           average_station_charging=avg, demand_set=demand_set, dense_demand_set=dense_demand_set,
                           H_dense=build_H_dense(dense_demand_set, demand_set, sponge.H),
                           soc_charging=_npy("ET_data", "soc_charging.npy"), sponge=sponge)


def load_streams(defect: str, level: float):
    if defect == "noisy":
        ss = np.random.SeedSequence([SETTINGS[defect][1], int(round(float(level) * 1000))])
        return [np.random.default_rng(s) for s in ss.spawn(2)]
    seed, off = SETTINGS[defect][0], SETTINGS[defect][1]
    shift = 1_000_000_007 * int(off)
    impute = np.random.default_rng(9_000_011 * (seed + 1) + 61 + shift)
    if defect == "missing":
        inject = np.random.default_rng(2_000_003 * (seed + 1) + 29 + shift)
    elif defect == "incomplete":
        inject = np.random.default_rng(3_000_017 * (seed + 1) + 500 + 41 + shift)
    else:
        inject = np.random.default_rng(shift)
    return [inject, impute]


def load_data(args) -> SimpleNamespace:
    if "base" not in _CACHE:
        _CACHE["base"] = _base()
    data = SimpleNamespace(**vars(_CACHE["base"]))
    seed = getattr(args, "seed", None)
    if seed is not None:
        data.seed = seed
    defect, level = getattr(args, "defect", None), getattr(args, "level", None)
    if defect is not None:
        data.demand_array = load_demand_array(os.path.join(DATA_DIR, "demand_arrays", f"demand_{defect}.json"))
    if defect is not None and level is not None:
        data.inject, data.impute = load_streams(defect, level)
    return data
