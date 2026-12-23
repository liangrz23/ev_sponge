#!/usr/bin/env python3
from __future__ import annotations

import sys

import pandas as pd

from utility.config import SimConfig


def main():
    paths = sys.argv[1:] or ["exp_different_center/results/raw_results.csv"]
    df = pd.concat([pd.read_csv(p) for p in paths])
    df["profit_usd"] = df.average_profit * SimConfig().usd_per_reward_unit
    table = df.groupby("n_center").agg(n=("profit_usd", "size"), profit_usd=("profit_usd", "mean"),
                                       frequency=("out_of_limit_frequency", "mean"))
    print(table.to_string(formatters={"profit_usd": "{:.1f}".format, "frequency": "{:.1%}".format}))


if __name__ == "__main__":
    main()
