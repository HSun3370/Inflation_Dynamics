"""Evaluate every density method on the test points and compare with the reference.

Run after ``build_points.py`` and ``compute_reference.py``. Writes CSV tables
to ``outputs/`` and figures to ``figures/``; ``write_report.py`` turns them
into the markdown report.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import (  # noqa: E402
    bege_current,
    FIGURE_DIR,
    METHODS,
    OUTPUT_DIR,
    REPORT_OUTPUTS,
    TEST_DIR,
    arx11_ols_residuals,
    badgood_paths,
    find_badgood_row,
    load_density_sample,
    load_old_badgood_estimates,
    new_logpdf,
    new_logpdf_with_partials,
    numerical_logpdf,
    safe_sum,
    stabilized_logpdf,
    time_call,
)

KEY = ["x", "p", "n", "sigma_p", "sigma_n"]
GROUPED = ["fixed_sets", "consistency", "threshold", "gigantic_rows"]
NUMERICAL_POINTS = [5000, 50000]
FINE_C = np.round(np.linspace(0.1, 2.0, 381), 6)


def load_points() -> pd.DataFrame:
    # compute_reference.py read points.csv with pandas' default float parser and
    # wrote those in-memory values with 17 significant digits. Reading points.csv
    # the same way and reference_points.csv exactly (round_trip) reproduces the
    # identical float keys for the merge.
    points = pd.read_csv(OUTPUT_DIR / "points.csv")
    ref = pd.read_csv(OUTPUT_DIR / "reference_points.csv", float_precision="round_trip")
    merged = points.merge(ref, on=KEY, how="left", validate="many_to_one")
    if merged["reference"].isna().any():
        raise RuntimeError("Missing reference values; rerun compute_reference.py.")
    return merged


def evaluate_methods(points: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Pointwise log densities for every method, plus route counts of the new method."""
    out = points.copy()
    for name in METHODS:
        out[name] = np.nan
    routes = {}
    for experiment, group in out.groupby("experiment", sort=False):
        tracker = bege_current.DensityRouteTracker()
        if experiment in GROUPED:
            for _, case in group.groupby("case", sort=False):
                idx = case.index
                sp, sn = float(case.sigma_p.iloc[0]), float(case.sigma_n.iloc[0])
                x, p, n = case.x.to_numpy(), case.p.to_numpy(), case.n.to_numpy()
                for name, func in METHODS.items():
                    if name == "new":
                        out.loc[idx, name] = new_logpdf(x, p, n, sp, sn, route_tracker=tracker)
                    else:
                        out.loc[idx, name] = func(x, p, n, sp, sn)
        else:
            for i, r in group.iterrows():
                for name, func in METHODS.items():
                    try:
                        if name == "new":
                            val = new_logpdf(r.x, r.p, r.n, r.sigma_p, r.sigma_n, route_tracker=tracker)
                        else:
                            val = func(r.x, r.p, r.n, r.sigma_p, r.sigma_n)
                        out.at[i, name] = float(np.asarray(val).ravel()[0])
                    except Exception:  # noqa: BLE001 - a crash counts as a failure
                        out.at[i, name] = np.nan
        routes[experiment] = tracker.snapshot()
    return out, routes


def case_totals(evaluated: pd.DataFrame, experiment: str) -> pd.DataFrame:
    sub = evaluated[evaluated.experiment == experiment]
    cols = ["reference", *METHODS]
    rows = []
    for case, group in sub.groupby("case", sort=False):
        row = {"case": case, "obs": len(group)}
        for col in cols:
            row[col] = safe_sum(group[col])
        for extra in ("scale_c", "vary", "value", "stored_loglik"):
            if extra in group:
                row[extra] = group[extra].iloc[0]
        row["median_total_shape"] = float(np.median(group.p + group.n))
        row["max_shape"] = float(np.max(np.maximum(group.p, group.n)))
        row["max_abs_err_new"] = float(np.max(np.abs(group["new"] - group["reference"])))
        row["max_abs_err_stabilized"] = float(np.max(np.abs(group["stabilized"] - group["reference"])))
        rows.append(row)
    return pd.DataFrame(rows)


def numerical_columns(fixed: pd.DataFrame) -> pd.DataFrame:
    resid = arx11_ols_residuals(load_density_sample())
    reps = pd.read_csv(REPORT_OUTPUTS / "BEGE_density_representative_sets.csv").set_index("set")
    for npts in NUMERICAL_POINTS:
        fixed[f"numerical_{npts}"] = [
            safe_sum(numerical_logpdf(resid, reps.loc[c, "p"], reps.loc[c, "n"], reps.loc[c, "sigma_p"],
                                      reps.loc[c, "sigma_n"], npts))
            for c in fixed["case"]
        ]
    return fixed


# The old closed form is not timed at c = 20: there every observation goes to scalar mpmath.hyperu, many of
# those calls fail after about 20 seconds each, and the result is nonfinite anyway (see threshold.csv).
SKIP_TIMING = {("threshold", "c=20"): {"old_closed_form"}}


def speed_table(points: pd.DataFrame) -> pd.DataFrame:
    """Median seconds per 215-observation likelihood call, same machine and process."""
    rows = []
    cases = []
    for experiment in ("fixed_sets", "threshold", "gigantic_rows"):
        sub = points[points.experiment == experiment]
        for case, group in sub.groupby("case", sort=False):
            if experiment == "threshold" and case not in ("c=0.4", "c=1", "c=2", "c=20"):
                continue
            if experiment == "gigantic_rows" and not case.startswith("ARX(2,1)|45|"):
                continue
            cases.append((experiment, case, group))
    for experiment, case, group in cases:
        x, p, n = group.x.to_numpy(), group.p.to_numpy(), group.n.to_numpy()
        sp, sn = float(group.sigma_p.iloc[0]), float(group.sigma_n.iloc[0])
        row = {"experiment": experiment, "case": case, "median_total_shape": float(np.median(p + n))}
        row["new"] = time_call(lambda: new_logpdf(x, p, n, sp, sn))
        row["new_with_partials"] = time_call(lambda: new_logpdf_with_partials(x, p, n, sp, sn))
        for name in ("stabilized", "old_closed_form", "saddlepoint"):
            if name in SKIP_TIMING.get((experiment, case), set()):
                row[name] = np.nan
                continue
            func = METHODS[name]
            row[name] = time_call(lambda func=func: func(x, p, n, sp, sn))
        if experiment == "fixed_sets":
            row["numerical_5000"] = time_call(lambda: numerical_logpdf(x, p[0], n[0], sp, sn, 5000), repeats=3)
        tracker = bege_current.DensityRouteTracker()
        new_logpdf(x, p, n, sp, sn, route_tracker=tracker)
        snap = tracker.snapshot()
        row["new_terminal_integral_points"] = snap["terminal_integral_points"]
        rows.append(row)
    return pd.DataFrame(rows)


def compile_time() -> dict:
    """First-call cost of the new method in a fresh process with an empty Numba cache."""
    code = (
        "import os, tempfile, time, sys;"
        "os.environ['NUMBA_CACHE_DIR']=tempfile.mkdtemp();"
        f"sys.path.insert(0, {str(TEST_DIR)!r});"
        "t=time.perf_counter(); import common; t_import=time.perf_counter()-t;"
        "import numpy as np;"
        "x=np.linspace(-2,2,215); p=np.full(215,2.8); n=np.full(215,0.33);"
        "t=time.perf_counter(); common.new_logpdf(x,p,n,0.2355,0.5555); a=time.perf_counter()-t;"
        "t=time.perf_counter(); common.new_logpdf_with_partials(x,p,n,0.2355,0.5555); b=time.perf_counter()-t;"
        "t=time.perf_counter(); common.new_logpdf(x,p,n,0.2355,0.5555); c=time.perf_counter()-t;"
        "print(t_import, a, b, c)"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    t_import, first, first_partials, second = map(float, res.stdout.split())
    return {"import_seconds": t_import, "first_density_call_seconds": first,
            "first_partials_call_seconds": first_partials, "warm_call_seconds": second}


def stress_summary(evaluated: pd.DataFrame) -> pd.DataFrame:
    sub = evaluated[evaluated.experiment == "stress"].copy()
    total = sub.p + sub.n
    bins = [0, 1, 10, 40, 80, 200, 1000, 20001]
    labels = ["<1", "1-10", "10-40", "40-80", "80-200", "200-1000", ">1000"]
    sub["total_shape_bin"] = pd.cut(total, bins=bins, labels=labels, right=False)
    rows = []
    for label, group in [("all", sub), *[(lab, sub[sub.total_shape_bin == lab]) for lab in labels]]:
        if group.empty:
            continue
        for name in METHODS:
            err = np.abs(group[name] - group["reference"])
            finite = np.isfinite(group[name])
            rows.append({
                "total_shape_bin": label,
                "points": len(group),
                "method": name,
                "nonfinite": int((~finite).sum()),
                "max_abs_err": float(err[finite].max()) if finite.any() else np.nan,
                "median_abs_err": float(err[finite].median()) if finite.any() else np.nan,
                "err_gt_1e-8": int(((err > 1e-8) | ~finite).sum()),
                "err_gt_1e-3": int(((err > 1e-3) | ~finite).sum()),
                "err_gt_1": int(((err > 1.0) | ~finite).sum()),
            })
    return pd.DataFrame(rows)


def stress_new_timing(evaluated: pd.DataFrame) -> pd.DataFrame:
    """Per-point time of the new method by final route, on the stress points."""
    sub = evaluated[evaluated.experiment == "stress"]
    rows = []
    for _, r in sub.iterrows():
        tracker = bege_current.DensityRouteTracker()
        start = time.perf_counter()
        new_logpdf(r.x, r.p, r.n, r.sigma_p, r.sigma_n, route_tracker=tracker)
        seconds = time.perf_counter() - start
        hyperu_routes = [k for k in tracker.counts if k.startswith("hyperu.")]
        rows.append({"case": r.case, "route": hyperu_routes[0] if hyperu_routes else "none", "seconds": seconds,
                     "total_shape": r.p + r.n})
    df = pd.DataFrame(rows)
    return df.groupby("route").agg(points=("seconds", "size"), median_seconds=("seconds", "median"),
                                   max_seconds=("seconds", "max")).reset_index()


def score_check() -> pd.DataFrame:
    """Analytical partials of the new method, and finite differences of the
    stabilized density (what production SLSQP uses), against the reference."""
    score = pd.read_csv(OUTPUT_DIR / "reference_scores.csv", float_precision="round_trip")
    names = ["d_x", "d_p", "d_n", "d_sigma_p", "d_sigma_n"]
    rows = []
    eps = np.sqrt(np.finfo(float).eps)
    for _, r in score.iterrows():
        theta = np.array([r.x, r.p, r.n, r.sigma_p, r.sigma_n])
        _, part = new_logpdf_with_partials(np.array([r.x]), np.array([r.p]), np.array([r.n]), r.sigma_p, r.sigma_n)
        f0 = float(stabilized_logpdf(*theta)[0])
        fd = np.empty(5)
        for j in range(5):
            h = eps * max(1.0, abs(theta[j]))
            th = theta.copy()
            th[j] += h
            fd[j] = (float(stabilized_logpdf(*th)[0]) - f0) / h
        ref = np.array([r[f"ref_{nm}"] for nm in names])
        scale = np.maximum(1.0, np.abs(ref))
        row = {"case": r.case, "total_shape": r.p + r.n}
        for j, nm in enumerate(names):
            row[f"new_relerr_{nm}"] = abs(part[0, j] - ref[j]) / scale[j]
            row[f"fd_stabilized_relerr_{nm}"] = abs(fd[j] - ref[j]) / scale[j]
        row["new_relerr_max"] = max(row[f"new_relerr_{nm}"] for nm in names)
        row["fd_stabilized_relerr_max"] = max(row[f"fd_stabilized_relerr_{nm}"] for nm in names)
        rows.append(row)
    return pd.DataFrame(rows)


def smoothness_scan() -> pd.DataFrame:
    """Total log likelihood on a fine c grid for the seed 45 / draw 25 path."""
    data = load_density_sample()
    row = find_badgood_row(load_old_badgood_estimates(), "ARX(2,1)", 45, 25)
    u, p, n, sp, sn = badgood_paths(data, row)
    rows = []
    for c in FINE_C:
        args = (u, c * p, c * n, sp / np.sqrt(c), sn / np.sqrt(c))
        rows.append({"scale_c": c, "new": safe_sum(new_logpdf(*args)), "stabilized": safe_sum(stabilized_logpdf(*args))})
    return pd.DataFrame(rows)


def figures(threshold: pd.DataFrame, consistency: pd.DataFrame, smooth: pd.DataFrame, evaluated: pd.DataFrame):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    colors = {"new": "#1b6ca8", "stabilized": "#d1495b", "old_closed_form": "#8f8f8f", "saddlepoint": "#edae49",
              "gaussian": "#66a182"}
    labels = {"new": "New (Justin_Code)", "stabilized": "Stabilized (current)", "old_closed_form": "Old closed-form",
              "saddlepoint": "Saddlepoint", "gaussian": "Gaussian"}
    floor = 1e-16

    # threshold: absolute log-likelihood error vs reference
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    th = threshold.sort_values("scale_c")
    for name in ("new", "stabilized", "old_closed_form", "saddlepoint", "gaussian"):
        err = np.abs(th[name] - th["reference"]).clip(lower=floor)
        ax.plot(th["scale_c"], err, marker="o", ms=3.5, lw=1.4, color=colors[name], label=labels[name])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("variance-preserving shape scale c")
    ax.set_ylabel("|log L - reference log L|")
    ax.set_title("Threshold experiment (seed 45, draw 25, ARX(2,1) path, 215 obs)")
    ax.axhline(1e-8, color="black", lw=0.6, ls=":")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "threshold_error.png", dpi=170)
    plt.close(fig)

    # consistency: absolute error vs reference along p and n
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, vary in zip(axes, ["p", "n"]):
        g = consistency[consistency.vary == vary].sort_values("value")
        for name in ("new", "stabilized", "old_closed_form"):
            err = np.abs(g[name] - g["reference"]).clip(lower=floor)
            ax.plot(g["value"], err, marker="o", ms=3.5, lw=1.4, color=colors[name], label=labels[name])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(vary)
        ax.set_title(f"Varying {vary}; other parameters at BadGood medians")
    axes[0].set_ylabel("|log L - reference log L|")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "consistency_error.png", dpi=170)
    plt.close(fig)

    # smoothness: log L(c) and its finite-difference slope
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 6.2), sharex=True)
    for name in ("new", "stabilized"):
        axes[0].plot(smooth.scale_c, smooth[name], lw=1.3, color=colors[name], label=labels[name])
        slope = np.gradient(smooth[name].to_numpy(), smooth.scale_c.to_numpy())
        axes[1].plot(smooth.scale_c, slope, lw=1.1, color=colors[name], label=labels[name])
    axes[0].set_ylabel("log L")
    axes[1].set_ylabel("d log L / dc (finite difference)")
    axes[1].set_xlabel("variance-preserving shape scale c")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Likelihood along the threshold-experiment path (381 grid points)")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "smoothness.png", dpi=170)
    plt.close(fig)

    # stress: error vs total shape
    sub = evaluated[evaluated.experiment == "stress"]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for name in ("stabilized", "old_closed_form", "new"):
        err = np.abs(sub[name] - sub["reference"])
        err = err.where(np.isfinite(sub[name]), 1e6).clip(lower=floor)
        ax.scatter(sub.p + sub.n, err, s=5, alpha=0.5, color=colors[name], label=labels[name])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("total shape p + n")
    ax.set_ylabel("|log f - reference log f| (nonfinite plotted at 1e6)")
    ax.set_title("Random stress test (3,000 points)")
    ax.legend(fontsize=8, markerscale=3)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "stress_error.png", dpi=170)
    plt.close(fig)


def speed_stage(points: pd.DataFrame) -> None:
    speed_table(points).to_csv(OUTPUT_DIR / "speed.csv", index=False, float_format="%.6g")
    (OUTPUT_DIR / "compile_time.json").write_text(json.dumps(compile_time(), indent=1))
    print("speed written", flush=True)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    points = load_points()
    if "--speed-only" in sys.argv:
        speed_stage(points)
        return
    evaluated, routes = evaluate_methods(points)
    evaluated.to_csv(OUTPUT_DIR / "evaluated_points.csv", index=False, float_format="%.17g")
    (OUTPUT_DIR / "new_method_routes.json").write_text(json.dumps(routes, indent=1))

    fixed = numerical_columns(case_totals(evaluated, "fixed_sets"))
    fixed.to_csv(OUTPUT_DIR / "fixed_sets.csv", index=False, float_format="%.17g")
    consistency = case_totals(evaluated, "consistency")
    consistency.to_csv(OUTPUT_DIR / "consistency.csv", index=False, float_format="%.17g")
    threshold = case_totals(evaluated, "threshold")
    threshold.to_csv(OUTPUT_DIR / "threshold.csv", index=False, float_format="%.17g")
    gigantic = case_totals(evaluated, "gigantic_rows")
    gigantic.to_csv(OUTPUT_DIR / "gigantic_rows.csv", index=False, float_format="%.17g")
    evaluated[evaluated.experiment == "pointwise"].to_csv(OUTPUT_DIR / "pointwise.csv", index=False,
                                                          float_format="%.17g")
    stress_summary(evaluated).to_csv(OUTPUT_DIR / "stress_summary.csv", index=False, float_format="%.6g")
    print("accuracy tables written", flush=True)

    stress_new_timing(evaluated).to_csv(OUTPUT_DIR / "stress_new_timing.csv", index=False, float_format="%.6g")
    score_check().to_csv(OUTPUT_DIR / "score_check.csv", index=False, float_format="%.6g")
    smooth = smoothness_scan()
    smooth.to_csv(OUTPUT_DIR / "smoothness.csv", index=False, float_format="%.17g")
    figures(threshold, consistency, smooth, evaluated)
    print("score, smoothness, figures written", flush=True)

    speed_stage(points)


if __name__ == "__main__":
    main()
