from __future__ import annotations

import dataclasses
import os
from types import SimpleNamespace

import numpy as np

from utility.config import SimConfig
from utility.demand import build_demand_sets, load_demand_array
from utility.taxi import load_fleet

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
GAMMAS = (0.80, 0.85, 0.90, 0.95, 0.99)
_CACHE = {}


def _npy(*p):
    return np.load(os.path.join(DATA_DIR, *p))


def _base():
    cfg = SimConfig()
    avg = _npy("ET_data", "average_station_charging.npy")
    demand_set, dense_demand_set = build_demand_sets(cfg, avg)
    sponge = SimpleNamespace(**{k: _npy("sponge", f"{k}.npy") for k in ("centers", "center_quantiles", "F", "G", "H")})
    return SimpleNamespace(fleet=load_fleet(os.path.join(DATA_DIR, "ET_data", "fleet.npz")),
                           average_station_charging=avg, demand_set=demand_set, dense_demand_set=dense_demand_set,
                           soc_charging=_npy("ET_data", "soc_charging.npy"), sponge=sponge)


def value_function_path(gamma: float) -> str:
    return os.path.join(DATA_DIR, "value_functions", f"V_gamma{gamma:.2f}.npy")


def load_data(args) -> SimpleNamespace:
    if "base" not in _CACHE:
        _CACHE["base"] = _base()
    base = _CACHE["base"]
    data = SimpleNamespace(**vars(base))
    gamma = getattr(args, "gamma", None)
    if gamma is not None:
        data.cfg = dataclasses.replace(SimConfig(), gamma=gamma)
        data.sponge = SimpleNamespace(**vars(base.sponge), V=np.load(value_function_path(gamma)))
    seed = getattr(args, "seed", None)
    if seed is not None:
        data.seed = seed
        data.demand_array = load_demand_array(os.path.join(DATA_DIR, "demand_arrays", "demand.json"))
    return data
