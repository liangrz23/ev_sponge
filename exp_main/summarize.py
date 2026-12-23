#!/usr/bin/env python3
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy import stats

from utility.config import SimConfig

from .policies import ALL_POLICIES

MONEY = ["average_profit", "average_revenue", "average_punishment"]
METRICS = MONEY + ["out_of_limit_power_ratio", "out_of_limit_frequency"]


def main():
    paths = sys.argv[1:] or ["exp_main/results/raw_results.csv"]
    df = pd.concat([pd.read_csv(p) for p in paths])
    df[MONEY] *= SimConfig().usd_per_reward_unit
    order = [p for p in ALL_POLICIES if p in set(df.policy)]
    g = df.groupby("policy")[METRICS].agg(["mean", "std", "count"]).loc[order]
    n = df.groupby("policy").size().loc[order]
    rows = []
    for p in order:
        half = lambda m: stats.t.ppf(0.975, g.loc[p, (m, "count")] - 1) * g.loc[p, (m, "std")] / np.sqrt(g.loc[p, (m, "count")])
        cells = [f"{g.loc[p, (m, 'mean')]:.4g} ± {half(m):.3g}" for m in METRICS]
        rows.append([p, int(n[p])] + cells)
    print(pd.DataFrame(rows, columns=["policy", "n"] + METRICS).to_string(index=False))


if __name__ == "__main__":
    main()
