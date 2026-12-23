"""Accuracy of the exact density at large shapes against a 60-digit reference.

The reference (``large_shape_reference.py``) is the BEGE density computed as
the convolution of the two gamma densities in ``mpmath`` with 30 + 2 log10(p+n)
digits; it involves no closed form and no double-precision arithmetic. It is
first checked against the exact density on 60 random points with moderate
shapes (0.03 to 300), where both must agree, and then used on 1,200 random
points with one shape between 10^4.5 and 10^22:

* a quarter near the switching threshold (larger shape 10^4.5 to 10^5.5);
* partner shapes below 1 (down to 10^-6), between 1 and 10^3, and above 10^3;
* innovations within one and five standard deviations.

For each point it records the production value of ``BEGE_density_exact`` and
the closed form alone (``_LARGE_SHAPE_THRESHOLD`` set to infinity). Writes
``outputs/large_shape_check.csv`` and ``outputs/large_shape_check.json``.
"""

from __future__ import annotations

import json
import math
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import OUTPUT_DIR  # noqa: F401  (sets sys.path)
from large_shape_reference import ref_logpdf


def moderate_points(seed=1, m=60):
    rng = np.random.default_rng(seed)
    pts = []
    for _ in range(m):
        p = 10 ** rng.uniform(-1.5, 2.5); n = 10 ** rng.uniform(-1.5, 2.5)
        sp = 10 ** rng.uniform(-3, 0.3); sn = 10 ** rng.uniform(-3, 0.3)
        x = rng.normal() * 3 * math.sqrt(sp**2 * p + sn**2 * n)
        pts.append(("moderate", x, p, n, sp, sn))
    return pts


def large_points(seed=11, m=1200):
    rng = np.random.default_rng(seed)
    pts = []
    for i in range(m):
        kind = i % 4
        big = 10 ** rng.uniform(4.5, 5.5) if kind == 0 else 10 ** rng.uniform(5, 22)
        if kind in (0, 1):
            other = 10 ** rng.uniform(-6, 0.5)
        elif kind == 2:
            other = 10 ** rng.uniform(0.5, 3)
        else:
            other = 10 ** rng.uniform(3, 22)
        p, n = (big, other) if rng.random() < 0.5 else (other, big)
        sp, sn = 10 ** rng.uniform(-5, 0.3), 10 ** rng.uniform(-5, 0.3)
        sd = math.sqrt(sp**2 * p + sn**2 * n)
        x = rng.normal() * sd * (1 if rng.random() < 0.6 else 5)
        pts.append(("large", x, p, n, sp, sn))
    return pts


def work(pt):
    from BEGE_GARCH.BEGE_Density import BEGE_density_exact as ex
    kind, x, p, n, sp, sn = pt
    dps = int(30 + 2 * math.log10(p + n)) if p + n > 1 else 60
    reference = ref_logpdf(x, p, n, sp, sn, dps=max(dps, 60) if kind == "moderate" else dps)
    production = float(ex.bege_logpdf(np.array([x]), p, n, sp, sn)[0])
    keep = ex._LARGE_SHAPE_THRESHOLD
    ex._LARGE_SHAPE_THRESHOLD = math.inf
    closed = float(ex.bege_logpdf(np.array([x]), p, n, sp, sn)[0])
    ex._LARGE_SHAPE_THRESHOLD = keep
    return dict(set=kind, x=x, p=p, n=n, sigma_p=sp, sigma_n=sn, reference=reference,
                production=production, closed_form=closed)


def main():
    workers = int(os.environ.get("NSLOTS", "8"))
    with Pool(workers) as pool:
        rows = pool.map(work, moderate_points() + large_points(), chunksize=5)
    d = pd.DataFrame(rows)
    d["err_production"] = (d.production - d.reference).abs()
    d["err_closed_form"] = (d.closed_form - d.reference).abs()
    d["max_shape"] = d[["p", "n"]].max(axis=1)
    d["min_shape"] = d[["p", "n"]].min(axis=1)
    d.to_csv(OUTPUT_DIR / "large_shape_check.csv", index=False, float_format="%.17g")
    mod = d[d.set == "moderate"]
    large = d[d.set == "large"]
    above = large[large.max_shape >= 1e5]
    bands = [(1e5, 1e6), (1e6, 1e8), (1e8, 1e10), (1e10, 1e14), (1e14, 1e23)]
    summary = {
        "moderate_points": int(len(mod)),
        "moderate_max_err_exact_vs_reference": float(mod.err_production.max()),
        "large_points": int(len(large)),
        "large_nan_production": int(large.production.isna().sum()),
        "large_nan_reference": int(large.reference.isna().sum()),
        "below_threshold_points": int((large.max_shape < 1e5).sum()),
        "below_threshold_max_err": float(large[large.max_shape < 1e5].err_production.max()),
        "above_threshold_points": int(len(above)),
        "above_threshold_max_err_production": float(above.err_production.max()),
        "bands": [
            dict(lower=lo, upper=hi, points=int(len(g)), max_err_production=float(g.err_production.max()),
                 max_err_closed_form=float(g.err_closed_form.max()))
            for lo, hi in bands
            for g in [above[(above.max_shape >= lo) & (above.max_shape < hi)]]
        ],
    }
    (OUTPUT_DIR / "large_shape_check.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
