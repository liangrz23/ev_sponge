from __future__ import annotations

import glob
import os
import re

import numpy as np

from . import common as cm

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main():
    rows = {}
    for path in sorted(glob.glob(os.path.join(RESULTS_DIR, "raw", "slots_N*.npz"))):
        n = int(re.search(r"slots_N(\d+)\.npz$", os.path.basename(path)).group(1))
        z = np.load(path)
        rel = z["power_rel_error"]
        rows[n] = (float(np.nanmean(rel)), float(z["w"].mean()))
    sizes = sorted(rows)

    print(f"{'Fleet size N':40s}" + "".join(f"{n:>12d}" for n in sizes))
    print(f"{'Power error':40s}" + "".join(f"{rows[n][0]:12.4f}" for n in sizes))
    print(f"{'One-step Wasserstein error':40s}" + "".join(f"{rows[n][1]:12.5f}" for n in sizes))
    print(f"{'Sampling bound':40s}" + "".join(f"{cm.sampling_bound(n):12.5f}" for n in sizes))


if __name__ == "__main__":
    main()
