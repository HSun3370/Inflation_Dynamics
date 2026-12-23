"""Time the project's fixed exact density against the stabilized density.

Same likelihood inputs as the speed test of run_density_tests.py (the report's five fixed
parameter sets, four points of the threshold path, and the stored ARX(2,1) seed 45 row),
timed in one process through the production entry point BEGE_density.BEGE_log_density,
with BEGE_DENSITY set to "stabilized" and to "exact". mpmath is reset to the 35 digits
the stabilized density sets in production (importing BEGE_density_Justin, as common.py
does, lowers it to 25). Writes outputs/fixed_speed.csv (median seconds per call).
"""

from __future__ import annotations

import os

import mpmath as mp
import numpy as np
import pandas as pd

from common import OUTPUT_DIR, new_logpdf, time_call  # noqa: F401  (sets sys.path)
from BEGE_GARCH.BEGE_Density import BEGE_density as production
from BEGE_GARCH.BEGE_Density import BEGE_density_exact as fixed
from run_density_tests import load_points

CASES = {"threshold": ("c=0.4", "c=1", "c=2", "c=20")}


def density(choice, x, p, n, sp, sn):
    os.environ["BEGE_DENSITY"] = choice  # exact is the default since 2026-12-21; set both explicitly
    return production.BEGE_log_density(x, p, n, sp, sn)


def main():
    mp.mp.dps = 35
    points = load_points()
    rows = []
    for experiment in ("fixed_sets", "threshold", "gigantic_rows"):
        sub = points[points.experiment == experiment]
        for case, g in sub.groupby("case", sort=False):
            if experiment == "threshold" and case not in CASES["threshold"]:
                continue
            if experiment == "gigantic_rows" and not case.startswith("ARX(2,1)|45|"):
                continue
            x, p, n = g.x.to_numpy(), g.p.to_numpy(), g.n.to_numpy()
            sp, sn = float(g.sigma_p.iloc[0]), float(g.sigma_n.iloc[0])
            tracker = fixed.DensityRouteTracker()
            fixed.bege_logpdf(x, p, n, sp, sn, route_tracker=tracker)
            rows.append({
                "experiment": experiment, "case": case, "obs": len(g),
                "median_total_shape": float(np.median(p + n)),
                "exact": time_call(lambda: density("exact", x, p, n, sp, sn)),
                "stabilized": time_call(lambda: density("stabilized", x, p, n, sp, sn)),
                "exact_terminal_integral_points": tracker.snapshot()["terminal_integral_points"],
            })
    os.environ.pop("BEGE_DENSITY", None)
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_DIR / "fixed_speed.csv", index=False, float_format="%.6g")
    print(out.to_string())


if __name__ == "__main__":
    main()
