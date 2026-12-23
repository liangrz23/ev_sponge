#!/usr/bin/env python3
from __future__ import annotations

import sys

import pandas as pd

from utility.config import SimConfig


def main():
    paths = sys.argv[1:] or ["exp_external_station/results/raw_results.csv"]
    df = pd.concat([pd.read_csv(p) for p in paths])
    df["profit_usd"] = df.average_profit * SimConfig().usd_per_reward_unit
    table = df.pivot_table(index="rho_max", columns="policy", values=["profit_usd", "out_of_limit_frequency"])
    table = table.swaplevel(axis=1).sort_index(axis=1)
    fmt = {c: ("{:.1f}" if c[1] == "profit_usd" else "{:.1%}").format for c in table.columns}
    print(table.to_string(formatters=fmt))


if __name__ == "__main__":
    main()
