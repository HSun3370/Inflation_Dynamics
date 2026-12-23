"""Recheck, at 400 digits, every point where 50-digit mpmath.hyperu disagreed with the reference."""

from __future__ import annotations

import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import OUTPUT_DIR
from reference_density import hyperu_logpdf_scalar

DPS = 400


def task(args):
    try:
        return hyperu_logpdf_scalar(*args, dps=DPS, maxterms=10**7)
    except Exception:  # noqa: BLE001
        return np.nan


if __name__ == "__main__":
    ref = pd.read_csv(OUTPUT_DIR / "reference_points.csv").dropna(subset=["hyperu_check"])
    bad = ref[np.abs(ref.hyperu_check - ref.reference) > 1e-9].copy()
    with Pool(int(os.environ.get("NSLOTS", "1"))) as pool:
        bad[f"hyperu_dps{DPS}"] = pool.map(task, [tuple(r) for r in bad[["x", "p", "n", "sigma_p", "sigma_n"]].to_numpy()])
    bad["gap_dps400"] = np.abs(bad[f"hyperu_dps{DPS}"] - bad.reference)
    bad.to_csv(OUTPUT_DIR / "hyperu_highprec_recheck.csv", index=False, float_format="%.17g")
    print(bad[["p", "n", "reference", "hyperu_check", f"hyperu_dps{DPS}", "gap_dps400"]].to_string())
