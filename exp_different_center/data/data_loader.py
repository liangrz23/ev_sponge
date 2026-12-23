from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np

from utility.config import SimConfig
from utility.demand import build_demand_sets, load_demand_array
from utility.taxi import load_fleet

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
CFG = SimConfig()
N_CENTERS = (5, 20, 100, 200, 400, 600, 800, 1000)
_CACHE = {}


def _npy(*p):
    return np.load(os.path.join(DATA_DIR, *p))


def _base():
    avg = _npy("ET_data", "average_station_charging.npy")
    demand_set, dense_demand_set = build_demand_sets(CFG, avg)
    return SimpleNamespace(cfg=CFG, fleet=load_fleet(os.path.join(DATA_DIR, "ET_data", "fleet.npz")),
                           average_station_charging=avg, demand_set=demand_set, dense_demand_set=dense_demand_set,
                           soc_charging=_npy("ET_data", "soc_charging.npy"))


def _sponge(n_center):
    return SimpleNamespace(**{k: _npy(f"sponge_ncenter{n_center}", f"{k}.npy")
                              for k in ("centers", "center_quantiles", "F", "G", "V", "H")})


def load_data(args) -> SimpleNamespace:
    if "base" not in _CACHE:
        _CACHE["base"] = _base()
    data = SimpleNamespace(**vars(_CACHE["base"]))
    n_center = getattr(args, "n_center", None)
    if n_center is not None:
        if n_center not in _CACHE:
            _CACHE[n_center] = _sponge(n_center)
        data.sponge = _CACHE[n_center]
        assert data.sponge.centers.shape == (n_center, CFG.n_bin)
    seed = getattr(args, "seed", None)
    if seed is not None:
        data.seed = seed
        data.demand_array = load_demand_array(os.path.join(DATA_DIR, "demand_arrays", "demand.json"))
    return data
