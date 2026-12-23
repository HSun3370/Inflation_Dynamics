"""Why the new density returns NaN at some stress points.

For each stress point where ``bege_current`` returns NaN, record the log U
arguments, the final route, the error of the uniform asymptotic value that the
code computed but rejected, and its recurrence-residual certificate.  Then test
a certificate tolerance that scales with |log U| on every asymptotic-eligible
stress point.  Nothing in ``bege_current`` is changed; the package's private
helpers are called directly.

Writes outputs/nan_points.csv and outputs/nan_scaled_tolerance.json.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from scipy.special import gammaln

from common import OUTPUT_DIR, bege_current, new_logpdf
from bege_current import density as D

EPS = np.finfo(float).eps
CERT_TOL = D._HYPERU_RECURRENCE_TOL          # 5e-13 in the package
CORR_TOL = D._HYPERU_ASYMPTOTIC_CORRECTION_TOL
SCALED_FACTOR = 8.0                           # proposed: max(5e-13, 8 * eps * |log U|)


def hyperu_arguments(r):
    """(a, b, z) of log U and the rest of the log density, as in density.py."""
    lam = 1.0 / r.sigma_p + 1.0 / r.sigma_n
    d = r.x + r.p * r.sigma_p - r.n * r.sigma_n
    if d > 0:
        a, b, z = r.n, r.p + r.n, lam * d
        base = -d / r.sigma_p + (r.p + r.n - 1) * np.log(d) - gammaln(r.p)
    else:
        a, b, z = r.p, r.p + r.n, -lam * d
        base = d / r.sigma_n + (r.p + r.n - 1) * np.log(-d) - gammaln(r.n)
    base += -r.p * np.log(r.sigma_p) - r.n * np.log(r.sigma_n)
    return a, b, z, base


def asymptotic_with_certificate(a, b, z):
    la, corr = D._log_hyperu_uniform_asymptotic_scalar(a, b, z)
    la_next, _ = D._log_hyperu_uniform_asymptotic_scalar(a + 1.0, b, z)
    la_prev, _ = D._log_hyperu_uniform_asymptotic_scalar(a, b - 1.0, z)
    with np.errstate(all="ignore"):
        resid = abs(np.expm1(np.logaddexp(np.log(a) + la_next, la_prev) - la))
    return la, corr, resid


def main():
    warnings.simplefilter("ignore")
    ev = pd.read_csv(OUTPUT_DIR / "evaluated_points.csv", float_precision="round_trip")
    st = ev[ev.experiment == "stress"]
    point_rows, scan_rows = [], []
    for r in st.itertuples():
        a, b, z, base = hyperu_arguments(r)
        is_nan = not np.isfinite(r.new)
        eligible = z >= D._HYPERU_ASYMPTOTIC_Z and min(a, b, abs(b - a)) >= 1e-3
        if not (eligible or is_nan):
            continue
        la, corr, resid = asymptotic_with_certificate(a, b, z)
        ok_now = bool(np.isfinite(la) and corr <= CORR_TOL and resid <= CERT_TOL)
        ok_scaled = bool(np.isfinite(la) and corr <= CORR_TOL
                         and resid <= max(CERT_TOL, SCALED_FACTOR * EPS * abs(la)))
        err = abs(base + la - r.reference) if np.isfinite(la) else np.inf
        if eligible:
            scan_rows.append({"nan": is_nan, "ok_now": ok_now, "ok_scaled": ok_scaled, "err": err})
        if is_nan:
            tracker = bege_current.DensityRouteTracker()
            new_logpdf(np.array([r.x]), np.array([r.p]), np.array([r.n]), r.sigma_p, r.sigma_n,
                       route_tracker=tracker)
            route = [k for k in tracker.counts if k.startswith("hyperu.")][0]
            point_rows.append({
                "p": r.p, "n": r.n, "sigma_p": r.sigma_p, "sigma_n": r.sigma_n, "z_std": r.z, "a": a, "b": b,
                "z_hyperu": z, "log_u": la, "route": route, "recurrence_work": np.ceil(a) - 1 + np.ceil(b) - 1 + 24,
                "asymptotic_logpdf_error": err, "certificate_residual": resid,
                "residual_over_eps_abs_log_u": resid / (EPS * abs(la)), "certificate_tolerance": CERT_TOL,
            })
    pts = pd.DataFrame(point_rows)
    pts.to_csv(OUTPUT_DIR / "nan_points.csv", index=False, float_format="%.6g")
    scan = pd.DataFrame(scan_rows)
    newly = scan[scan.ok_scaled & ~scan.ok_now]
    summary = {
        "nan_points": int(len(pts)),
        "asymptotic_eligible_points": int(len(scan)),
        "accepted_now": int(scan.ok_now.sum()),
        "accepted_scaled": int(scan.ok_scaled.sum()),
        "newly_accepted": int(len(newly)),
        "newly_accepted_max_logpdf_error": float(newly.err.max()),
        "nan_points_newly_accepted": int(newly.nan.sum()),
        "scaled_rule": f"residual <= max({CERT_TOL:g}, {SCALED_FACTOR:g} * eps * |log U|)",
    }
    (OUTPUT_DIR / "nan_scaled_tolerance.json").write_text(json.dumps(summary, indent=1))
    print(pts[["p", "n", "a", "b", "log_u", "route", "asymptotic_logpdf_error", "certificate_residual"]].to_string())
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
