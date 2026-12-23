from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np

from utility.config import SimConfig
from utility.demand import build_demand_sets, load_demand_array
from utility.taxi import load_fleet

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
TABLE_OF_SEED = {5500: "absence", 5000: "matching", 5400: "screening", 6700: "final"}


def _npy(*p):
    return np.load(os.path.join(DATA_DIR, *p))


def load_data(args) -> SimpleNamespace:
    cfg = SimConfig()
    avg = _npy("ET_data", "average_station_charging.npy")
    demand_set, dense_demand_set = build_demand_sets(cfg, avg)
    data = SimpleNamespace(
        cfg=cfg,
        fleet=load_fleet(os.path.join(DATA_DIR, "ET_data", "fleet.npz")),
        average_station_charging=avg,
        soc_charging=_npy("ET_data", "soc_charging.npy"),
        demand_set=demand_set,
        dense_demand_set=dense_demand_set,
        centers=_npy("sponge", "centers.npy"),
        center_quantiles=_npy("sponge", "center_quantiles.npy"),
        F=_npy("sponge", "F.npy"), G=_npy("sponge", "G.npy"),
        V=_npy("sponge", "V.npy"), H=_npy("sponge", "H.npy"),
    )
    seed = getattr(args, "seed", None)
    if seed is not None:
        data.seed = seed
        data.demand_array = load_demand_array(
            os.path.join(DATA_DIR, "demand_arrays", f"demand_{TABLE_OF_SEED[seed]}.json"))
    return data
