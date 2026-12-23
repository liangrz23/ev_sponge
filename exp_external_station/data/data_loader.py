from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np

from utility.config import SimConfig
from utility.demand import build_demand_sets, load_demand_array
from utility.taxi import load_fleet

from ..external import outflow_factor

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
CFG = SimConfig()
RHOS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
_CACHE = {}


def _npy(*p):
    return np.load(os.path.join(DATA_DIR, *p))


def _base():
    avg = _npy("ET_data", "average_station_charging.npy")
    demand_set, dense_demand_set = build_demand_sets(CFG, avg)
    return SimpleNamespace(cfg=CFG, fleet=load_fleet(os.path.join(DATA_DIR, "ET_data", "fleet.npz")),
                           average_station_charging=avg, demand_set=demand_set, dense_demand_set=dense_demand_set,
                           base_soc_charging=_npy("ET_data", "soc_charging.npy"),
                           sponge=SimpleNamespace(**{k: _npy("sponge", f"{k}.npy")
                                                     for k in ("centers", "center_quantiles", "F", "H")}))


def _rho(rho_max):
    base = _CACHE["base"]
    sponge = SimpleNamespace(**vars(base.sponge), **{k: _npy(f"rho{rho_max:.2f}", f"{k}.npy") for k in ("G", "V")})
    return SimpleNamespace(sponge=sponge, soc_charging=base.base_soc_charging * outflow_factor(CFG, rho_max)[None])


def load_data(args) -> SimpleNamespace:
    if "base" not in _CACHE:
        _CACHE["base"] = _base()
    data = SimpleNamespace(**vars(_CACHE["base"]))
    rho_max = getattr(args, "rho_max", None)
    if rho_max is not None:
        if rho_max not in _CACHE:
            _CACHE[rho_max] = _rho(rho_max)
        data.rho_max = rho_max
        data.__dict__.update(vars(_CACHE[rho_max]))
    seed = getattr(args, "seed", None)
    if seed is not None:
        data.seed = seed
        data.demand_array = load_demand_array(os.path.join(DATA_DIR, "demand_arrays", "demand.json"))
    return data
