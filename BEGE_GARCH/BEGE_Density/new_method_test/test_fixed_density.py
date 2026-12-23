"""Check the project's fixed copy of the new density (BEGE_density_exact.py).

1. Every point of the density tests (the report's experiments and the 3,000-point
   stress test) is evaluated with the fixed module and compared with the 40-digit
   reference and with the coauthor's original package.
2. An extreme-domain scan draws shapes far beyond the stress test (log-uniform on
   [1e-6, 1e10]), scales on the project's bounds [1e-5, 2], and residuals up to 60
   conditional standard deviations, and records every non-finite value. Every point
   is compared with the 40-digit reference; errors are also compared with the
   double-precision rounding floor eps*(p+n)*log(1+p+n) of the closed form.

Writes outputs/fixed_density_points.csv, outputs/fixed_density_extreme.csv and
outputs/fixed_density_summary.json.
"""

from __future__ import annotations

import json
import os
import signal
import time
import warnings
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import OUTPUT_DIR, PROJECT_ROOT, new_logpdf  # noqa: F401  (sets sys.path)
from BEGE_GARCH.BEGE_Density import BEGE_density_exact as fixed
from reference_density import reference_logpdf_scalar

SEED = 20261220
N_EXTREME = 20000
N_EXTREME_REFERENCE = N_EXTREME  # every extreme point
REFERENCE_TIMEOUT_SECONDS = 900


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def evaluate_points(ev: pd.DataFrame) -> pd.DataFrame:
    out = ev.copy()
    out["fixed"] = np.nan
    for (exp, case), g in out.groupby(["experiment", "case"], sort=False):
        if exp == "stress":
            continue
        sp, sn = float(g.sigma_p.iloc[0]), float(g.sigma_n.iloc[0])
        out.loc[g.index, "fixed"] = fixed.bege_logpdf(g.x.to_numpy(), g.p.to_numpy(), g.n.to_numpy(), sp, sn)
    st = out[out.experiment == "stress"]
    out.loc[st.index, "fixed"] = [
        float(fixed.bege_logpdf(np.array([r.x]), np.array([r.p]), np.array([r.n]), r.sigma_p, r.sigma_n)[0])
        for r in st.itertuples()
    ]
    return out


def extreme_points(rng: np.random.Generator) -> pd.DataFrame:
    p = np.exp(rng.uniform(np.log(1e-6), np.log(1e10), N_EXTREME))
    n = np.exp(rng.uniform(np.log(1e-6), np.log(1e10), N_EXTREME))
    sp = np.exp(rng.uniform(np.log(1e-5), np.log(2.0), N_EXTREME))
    sn = np.exp(rng.uniform(np.log(1e-5), np.log(2.0), N_EXTREME))
    sd = np.sqrt(sp**2 * p + sn**2 * n)
    z = np.where(rng.uniform(size=N_EXTREME) < 0.7, rng.uniform(-5, 5, N_EXTREME), rng.uniform(-60, 60, N_EXTREME))
    return pd.DataFrame({"x": z * sd, "p": p, "n": n, "sigma_p": sp, "sigma_n": sn, "z": z})


def _fixed_one(row):
    """Value, seconds, hyperu route and terminal fallback used for one point."""
    x, p, n, sp, sn = row
    tracker = fixed.DensityRouteTracker()
    before = Counter(fixed.terminal_fallback_counts())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = time.perf_counter()
        v = float(fixed.bege_logpdf(np.array([x]), np.array([p]), np.array([n]), sp, sn,
                                    route_tracker=tracker)[0])
        dt = time.perf_counter() - t
    used = Counter(fixed.terminal_fallback_counts()) - before
    routes = sorted(k for k in tracker.counts if k.startswith("hyperu."))
    return v, dt, ";".join(routes), ";".join(sorted(used))


def _reference_one(row):
    x, p, n, sp, sn = row
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(REFERENCE_TIMEOUT_SECONDS)
    try:
        value, err = reference_logpdf_scalar(x, p, n, sp, sn, dps=40, return_error=True)
        return float(value), float(err)
    except Exception:  # noqa: BLE001 - record and move on (includes the timeout)
        return np.nan, np.nan
    finally:
        signal.alarm(0)


def main():
    ev = pd.read_csv(OUTPUT_DIR / "evaluated_points.csv", float_precision="round_trip")
    pts = evaluate_points(ev)
    pts["fixed_err"] = (pts.fixed - pts.reference).abs()
    pts["fixed_minus_original"] = (pts.fixed - pts.new).abs()
    pts[["experiment", "case", "x", "p", "n", "sigma_p", "sigma_n", "reference", "new", "fixed", "fixed_err",
         "fixed_minus_original"]].to_csv(OUTPUT_DIR / "fixed_density_points.csv", index=False, float_format="%.17g")

    rng = np.random.default_rng(SEED)
    ext = extreme_points(rng)
    rows = list(ext[["x", "p", "n", "sigma_p", "sigma_n"]].itertuples(index=False, name=None))
    nslots = int(os.environ.get("NSLOTS", "1"))
    with Pool(nslots) as pool:
        vals = pool.map(_fixed_one, rows, chunksize=50)
    ext["fixed"] = [v[0] for v in vals]
    ext["seconds"] = [v[1] for v in vals]
    ext["hyperu_route"] = [v[2] for v in vals]
    ext["terminal_fallback"] = [v[3] for v in vals]
    sub = ext.index if N_EXTREME_REFERENCE >= len(ext) else ext.sample(N_EXTREME_REFERENCE, random_state=SEED).index
    with Pool(nslots) as pool:
        refs = pool.map(_reference_one, [rows[i] for i in sub], chunksize=1)
    ext["reference"] = np.nan
    ext["reference_rel_error"] = np.nan
    ext.loc[sub, "reference"] = [r for r, _ in refs]
    ext.loc[sub, "reference_rel_error"] = [e for _, e in refs]
    ext["fixed_err"] = (ext.fixed - ext.reference).abs()
    total = ext.p + ext.n
    ext["rounding_floor"] = np.finfo(float).eps * total * np.log1p(total)
    ext.to_csv(OUTPUT_DIR / "fixed_density_extreme.csv", index=False, float_format="%.17g")

    report = pts[pts.experiment != "stress"]
    stress = pts[pts.experiment == "stress"]
    checked = ext.loc[sub]
    checked = checked[np.isfinite(checked.reference)]
    summary = {
        "report_points": int(len(report)),
        "report_nonfinite": int((~np.isfinite(report.fixed)).sum()),
        "report_max_err": float(report.fixed_err.max()),
        "stress_points": int(len(stress)),
        "stress_nonfinite": int((~np.isfinite(stress.fixed)).sum()),
        "stress_max_err": float(stress.fixed_err.max()),
        "original_nan_points_now_finite": int((~np.isfinite(stress.new) & np.isfinite(stress.fixed)).sum()),
        "original_nan_points_max_err": float(stress.loc[~np.isfinite(stress.new), "fixed_err"].max()),
        "changed_values": int((pts.fixed_minus_original > 0).sum()),
        "max_change_where_original_finite": float(pts.loc[np.isfinite(pts.new), "fixed_minus_original"].max()),
        "extreme_points": int(len(ext)),
        "extreme_nonfinite": int((~np.isfinite(ext.fixed)).sum()),
        "extreme_reference_points": int(len(checked)),
        "extreme_max_err": float(checked.fixed_err.max()),
        "extreme_max_err_total_shape_below_1e6": float(checked.loc[checked.p + checked.n < 1e6, "fixed_err"].max()),
        "extreme_points_total_shape_below_1e6": int((checked.p + checked.n < 1e6).sum()),
        "extreme_points_err_above_1e-9": int((checked.fixed_err > 1e-9).sum()),
        "extreme_points_err_above_max_1e-9_8_rounding_floor": int(
            (checked.fixed_err > np.maximum(1e-9, 8 * checked.rounding_floor)).sum()),
        "extreme_max_err_over_rounding_floor_where_above_1e-9": float(
            (checked.fixed_err / checked.rounding_floor)[checked.fixed_err > 1e-9].max()),
        "extreme_median_seconds": float(ext.seconds.median()),
        "extreme_max_seconds": float(ext.seconds.max()),
        "extreme_hyperu_routes": {k: int(v) for k, v in ext.hyperu_route.value_counts().items()},
        "extreme_terminal_fallbacks": {k: int(v) for k, v in ext.terminal_fallback.value_counts().items() if k},
        "report_and_stress_terminal_fallbacks": fixed.terminal_fallback_counts(),
        "extreme_reference_timeouts": int(ext.loc[sub, "reference"].isna().sum()),
    }
    (OUTPUT_DIR / "fixed_density_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
