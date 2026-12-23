from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np

from utility.taxi import load_fleet

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
FLEET_SIZES = (10, 100, 1000, 10000)


def load_data(args) -> SimpleNamespace:
    n = int(args.fleet_size)
    folder = os.path.join(DATA_DIR, f"N{n}")
    fleet = load_fleet(os.path.join(folder, "fleet.npz"))
    assert len(fleet) == n
    soc_distribution = np.load(os.path.join(folder, "soc_distribution.npy"))
    soc_charging = np.load(os.path.join(folder, "soc_charging.npy"))
    n_price = soc_distribution.shape[1]
    n_bin = soc_distribution.shape[2]
    level = [int(round(round(k / n_bin, 2) * 100)) for k in range(n_bin)]
    return SimpleNamespace(fleet_size=n, fleet=fleet,
                           next_distribution=np.transpose(soc_distribution[level], (1, 0, 2)),
                           station_charging=np.transpose(soc_charging[level], (1, 0, 2)),
                           n_price=n_price, n_bin=n_bin)
