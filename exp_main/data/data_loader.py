from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np

from utility.config import SimConfig
from utility.demand import build_demand_sets, build_H_dense, demand_path, load_demand_array
from utility.taxi import load_fleet

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
CFG = SimConfig()

NEEDS = {
    "pi_S": ("sponge",), "pi_S_dagger": ("sponge",), "pi_G": ("sponge",),
    "pi_stoch_mpc": ("sponge", "mpc"), "pi_robust_mpc": ("sponge", "mpc"),
    "pi_kmeans": ("kmeans",), "pi_ppo": ("ppo",),
    "pi_F_35": (), "pi_F_45": (), "pi_F_55": (), "pi_demand_follow": (),
}
_CACHE = {}


def _npy(*p, **kw):
    return np.load(os.path.join(DATA_DIR, *p), **kw)


def _cached(key, fn):
    if key not in _CACHE:
        _CACHE[key] = fn()
    return _CACHE[key]


def _base():
    avg = _npy("ET_data", "average_station_charging.npy")
    demand_set, dense_demand_set = build_demand_sets(CFG, avg)
    return SimpleNamespace(fleet=load_fleet(os.path.join(DATA_DIR, "ET_data", "fleet.npz")),
                           average_station_charging=avg, demand_set=demand_set,
                           dense_demand_set=dense_demand_set,
                           soc_charging=_npy("ET_data", "soc_charging.npy"))


def _sponge():
    s = SimpleNamespace(**{k: _npy("sponge", f"{k}.npy") for k in ("centers", "center_quantiles", "F", "G", "V", "H")})
    s.H_dense = build_H_dense(_cached("base", _base).dense_demand_set, _cached("base", _base).demand_set, s.H)
    return s


def _kmeans():
    return SimpleNamespace(**{k: _npy("kmeans", f"{k}.npy") for k in ("centers", "F", "G", "V", "H")})


def load_data(args) -> SimpleNamespace:
    policies = getattr(args, "policies", None) or list(NEEDS)
    if isinstance(policies, str):
        policies = policies.split(",")
    groups = {g for p in policies for g in NEEDS[p]}
    base = _cached("base", _base)
    data = SimpleNamespace(cfg=CFG, **vars(base))
    if "sponge" in groups:
        data.sponge = _cached("sponge", _sponge)
    if "mpc" in groups:
        data.state_charging = _cached("state_charging", lambda: _npy("sponge", "state_charging.npy"))
    if "kmeans" in groups:
        data.kmeans = _cached("kmeans", _kmeans)
    if "ppo" in groups:
        data.ppo_model_path = os.path.join(DATA_DIR, "ppo", "best_model.pt")
    seed = getattr(args, "seed", None)
    if seed is not None:
        data.seed = seed
        data.demand_array = load_demand_array(demand_path(os.path.join(DATA_DIR, "demand_arrays"), seed))
    return data
