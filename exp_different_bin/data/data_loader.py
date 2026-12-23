from __future__ import annotations

import dataclasses
import os
from types import SimpleNamespace

import numpy as np

from utility.config import SimConfig
from utility.demand import build_demand_sets, load_demand_array
from utility.taxi import load_fleet

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
N_BINS = (10, 20, 30, 40)
_CACHE = {}


def _npy(*p):
    return np.load(os.path.join(DATA_DIR, *p))


def _base():
    avg = _npy("ET_data", "average_station_charging.npy")
    demand_set, dense_demand_set = build_demand_sets(SimConfig(), avg)
    return SimpleNamespace(fleet=load_fleet(os.path.join(DATA_DIR, "ET_data", "fleet.npz")),
                           average_station_charging=avg, demand_set=demand_set, dense_demand_set=dense_demand_set,
                           soc_charging=_npy("ET_data", "soc_charging.npy"))


def _sponge(n_bin):
    return SimpleNamespace(**{k: _npy(f"sponge_nbin{n_bin}", f"{k}.npy")
                              for k in ("centers", "center_quantiles", "F", "G", "V", "H")})


def load_data(args) -> SimpleNamespace:
    if "base" not in _CACHE:
        _CACHE["base"] = _base()
    data = SimpleNamespace(cfg=SimConfig(), **vars(_CACHE["base"]))
    n_bin = getattr(args, "n_bin", None)
    if n_bin is not None:
        if n_bin not in _CACHE:
            _CACHE[n_bin] = _sponge(n_bin)
        data.cfg = dataclasses.replace(data.cfg, n_bin=n_bin)
        data.sponge = _CACHE[n_bin]
        assert data.sponge.centers.shape[1] == n_bin
    seed = getattr(args, "seed", None)
    if seed is not None:
        data.seed = seed
        data.demand_array = load_demand_array(os.path.join(DATA_DIR, "demand_arrays", "demand.json"))
    return data
