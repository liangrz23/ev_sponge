from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np

from utility.config import SimConfig
from utility.demand import build_demand_sets, load_demand_array
from utility.taxi import load_fleet

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
CFG = SimConfig()
DELTA_NS = (0, 250, 500, 750, 1000)
_CACHE = {}


def _npy(*p):
    return np.load(os.path.join(DATA_DIR, *p))


def _base():
    avg = _npy("ET_data", "average_station_charging.npy")
    demand_set, dense_demand_set = build_demand_sets(CFG, avg)
    return SimpleNamespace(cfg=CFG, fleet=load_fleet(os.path.join(DATA_DIR, "ET_data", "fleet.npz")),
                           extra_fleet=load_fleet(os.path.join(DATA_DIR, "ET_data", "extra_fleet.npz")),
                           average_station_charging=avg, demand_set=demand_set, dense_demand_set=dense_demand_set,
                           soc_charging=_npy("ET_data", "soc_charging.npy"),
                           sponge=SimpleNamespace(**{k: _npy("sponge", f"{k}.npy") for k in
                                                     ("centers", "center_quantiles", "F", "G", "V", "H")}))


def _active(delta_n):
    z = np.load(os.path.join(DATA_DIR, "fleet_fluctuation", f"active_dN{delta_n}.npz"))
    n_pool = CFG.N + delta_n // 2
    return z["n_active"], np.unpackbits(z["active"], axis=1, count=n_pool).astype(bool)


def load_data(args) -> SimpleNamespace:
    if "base" not in _CACHE:
        _CACHE["base"] = _base()
    data = SimpleNamespace(**vars(_CACHE["base"]))
    delta_n = getattr(args, "delta_n", None)
    if delta_n is not None:
        if delta_n not in _CACHE:
            _CACHE[delta_n] = _active(delta_n)
        data.delta_n = delta_n
        data.pool = data.fleet + data.extra_fleet[:delta_n // 2]
        data.n_active, data.active = _CACHE[delta_n]
    seed = getattr(args, "seed", None)
    if seed is not None:
        data.seed = seed
        data.demand_array = load_demand_array(os.path.join(DATA_DIR, "demand_arrays", "demand.json"))
    return data
