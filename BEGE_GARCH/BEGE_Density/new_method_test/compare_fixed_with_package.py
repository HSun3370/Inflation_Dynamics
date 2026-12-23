"""Compare the project's fixed copy with the coauthor's package, point by point.

Both densities are evaluated in the same process (so on the same processor; Numba
compiles for the host, which changes last digits between machines) at every point of
the density tests and the stress test. Writes outputs/fixed_vs_package.csv (the points
whose values differ, with the route the fixed copy took) and
outputs/fixed_vs_package.json (counts).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import OUTPUT_DIR, new_logpdf  # noqa: F401  (sets sys.path)
from BEGE_GARCH.BEGE_Density import BEGE_density_exact as fixed


def one(module_logpdf, r, tracker=None):
    kwargs = {} if tracker is None else {"route_tracker": tracker}
    return float(module_logpdf(np.array([r.x]), np.array([r.p]), np.array([r.n]), r.sigma_p, r.sigma_n, **kwargs)[0])


def main():
    ev = pd.read_csv(OUTPUT_DIR / "evaluated_points.csv", float_precision="round_trip")
    rows = []
    n_same = n_both_nan = 0
    for r in ev.itertuples():
        package = one(new_logpdf, r)
        tracker = fixed.DensityRouteTracker()
        value = one(fixed.bege_logpdf, r, tracker)
        if value == package:
            n_same += 1
            continue
        if not np.isfinite(value) and not np.isfinite(package):
            n_both_nan += 1
            continue
        rows.append(dict(experiment=r.experiment, case=r.case, x=r.x, p=r.p, n=r.n, sigma_p=r.sigma_p,
                         sigma_n=r.sigma_n, reference=r.reference, package=package, fixed=value,
                         route=";".join(k for k in tracker.counts
                                       if k.startswith("hyperu.")
                                       or (k == "density.large_shape" and tracker.counts[k] > 0))))
    d = pd.DataFrame(rows)
    d["err_package"] = np.where(np.isfinite(d.package), (d.package - d.reference).abs(), np.inf)
    d["err_fixed"] = (d.fixed - d.reference).abs()
    d.to_csv(OUTPUT_DIR / "fixed_vs_package.csv", index=False, float_format="%.17g")
    finite = d[np.isfinite(d.package)]
    total = finite.p + finite.n
    summary = {
        "points": int(len(ev)),
        "identical": int(n_same),
        "both_nonfinite": int(n_both_nan),
        "package_nan_now_finite": int((~np.isfinite(d.package) & np.isfinite(d.fixed)).sum()),
        "changed_finite": int(len(finite)),
        "changed_finite_by_experiment": {k: int(v) for k, v in finite.groupby("experiment").size().items()},
        "changed_finite_routes": {k: int(v) for k, v in finite.route.value_counts().items()},
        "changed_total_shape_min": float(total.min()) if len(finite) else None,
        "changed_total_shape_max": float(total.max()) if len(finite) else None,
        "changed_max_err_package": float(finite.err_package.max()) if len(finite) else None,
        "changed_max_err_fixed": float(finite.err_fixed.max()) if len(finite) else None,
        "changed_better": int((finite.err_fixed < finite.err_package).sum()),
        "changed_worse": int((finite.err_fixed > finite.err_package).sum()),
        "changed_max_worsening": float((finite.err_fixed - finite.err_package).max()) if len(finite) else None,
    }
    (OUTPUT_DIR / "fixed_vs_package.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
