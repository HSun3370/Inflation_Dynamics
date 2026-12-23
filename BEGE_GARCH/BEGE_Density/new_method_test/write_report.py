"""Write README.md for the new-method test from the CSV outputs."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from common import OUTPUT_DIR, REPORT_OUTPUTS, TEST_DIR

REPORT = TEST_DIR / "README.md"
BENCH = None
LARGE_SHAPE_SWITCH = 1e5  # BEGE_density_exact._LARGE_SHAPE_THRESHOLD: max(p, n) at or above it uses the convolution route


def f4(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "NA"
    if np.isinf(v):
        return "inf" if v > 0 else "-inf"
    return f"{v:.4f}"


def sci(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "NA"
    if np.isinf(v):
        return "inf"
    if v == 0:
        return "0"
    return f"{v:.1e}"


def err(a, b):
    d = abs(a - b)
    return d if np.isfinite(d) else np.inf


def table(header, rows, align=None):
    align = align or ["---"] + ["---:"] * (len(header) - 1)
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def fixed_sets_section():
    f = pd.read_csv(OUTPUT_DIR / "fixed_sets.csv", float_precision="round_trip")
    labels = {"p q05, n median": "$p$ q05, $n$ median", "p median, n median": "$p$ median, $n$ median",
              "p q95, n median": "$p$ q95, $n$ median", "p median, n q05": "$p$ median, $n$ q05",
              "p median, n q95": "$p$ median, $n$ q95"}
    rows = [[labels.get(r.case, r.case), f"{r.reference:.6f}", f"{r.new:.6f}", f"{r.stabilized:.6f}",
             f"{r.old_closed_form:.6f}", f"{r.numerical_5000:.6f}", f"{r.numerical_50000:.6f}"] for r in f.itertuples()]
    t1 = table(["Parameter set", "Reference", "New", "Stabilized", "Old closed-form", "Numerical 5000",
                "Numerical 50000"], rows)
    rows = [[labels.get(r.case, r.case), sci(err(r.new, r.reference)), sci(err(r.stabilized, r.reference)),
             sci(err(r.old_closed_form, r.reference)), sci(err(r.numerical_5000, r.reference)),
             sci(err(r.numerical_50000, r.reference)), sci(r.max_abs_err_new)] for r in f.itertuples()]
    t2 = table(["Parameter set", "New", "Stabilized", "Old closed-form", "Numerical 5000", "Numerical 50000",
                "New, max pointwise"], rows)
    return t1, t2, f


def speed_section():
    s = pd.read_csv(OUTPUT_DIR / "speed.csv")
    comp = json.loads((OUTPUT_DIR / "compile_time.json").read_text())

    def label(r):
        if r.experiment == "fixed_sets":
            return r.case.replace("p ", "$p$ ").replace("n ", "$n$ ")
        if r.experiment == "threshold":
            return f"Threshold path, {r.case.replace('c=', '$c$ = ')}"
        return "Gigantic row ARX(2,1) seed 45 draw 25"

    rows = []
    for r in s.itertuples():
        rows.append([label(r), f"{r.median_total_shape:.1f}", f"{1e3 * r.new:.2f}", f"{1e3 * r.new_with_partials:.2f}",
                     f"{1e3 * r.stabilized:.2f}",
                     f"{1e3 * r.old_closed_form:.2f}" if np.isfinite(r.old_closed_form) else "not timed",
                     f"{1e3 * r.saddlepoint:.2f}",
                     f"{1e3 * r.numerical_5000:.1f}" if np.isfinite(r.numerical_5000) else "",
                     int(r.new_terminal_integral_points)])
    t = table(["Input (215 obs)", "Med. total shape", "New", "New + partials", "Stabilized", "Old closed-form",
               "Saddlepoint", "Numerical 5000", "New: obs. on terminal integral"], rows)
    return t, s, comp


def consistency_section():
    c = pd.read_csv(OUTPUT_DIR / "consistency.csv", float_precision="round_trip")
    rows = []
    for vary in ("p", "n"):
        g = c[c.vary == vary]
        for name in ("new", "stabilized", "old_closed_form", "saddlepoint"):
            e = np.abs(g[name] - g.reference)
            worst = g.loc[e.fillna(np.inf).idxmax()]
            rows.append([f"vary ${vary}$", {"new": "New", "stabilized": "Stabilized", "old_closed_form": "Old closed-form",
                                            "saddlepoint": "Saddlepoint"}[name],
                         sci(np.nanmax(e.replace(np.inf, np.nan)) if np.isfinite(e).any() else np.inf),
                         int((~np.isfinite(g[name])).sum()), f"{worst.value:g}"])
    return table(["Grid", "Method", "Max abs. log L error", "Nonfinite log L", "Worst grid value"], rows), c


def threshold_section():
    t = pd.read_csv(OUTPUT_DIR / "threshold.csv", float_precision="round_trip").sort_values("scale_c")
    stored = pd.read_csv(REPORT_OUTPUTS / "BEGE_density_saddlepoint_threshold_experiment.csv")
    stored = stored.set_index(stored.scale_c.round(6))
    rows = []
    for r in t.itertuples():
        c = round(r.scale_c, 6)
        exact = stored.loc[c, "exact_mpmath_loglik"] if c in stored.index else np.nan
        orig = stored.loc[c, "head_default_loglik"] if c in stored.index else np.nan
        rows.append([f"{r.scale_c:.4f}", f"{r.median_total_shape:.1f}", f4(r.reference), f4(r.new), f4(r.stabilized),
                     f4(r.old_closed_form), f4(exact), f4(orig), f4(r.saddlepoint), f4(r.gaussian),
                     sci(err(r.new, r.reference)), sci(err(r.stabilized, r.reference))])
    tab = table(["$c$", "Med. total shape", "Reference", "New", "Stabilized", "Old closed-form",
                 "Exact mpmath (stored)", "Original cutoff (stored)", "Saddlepoint", "Gaussian", "New err.",
                 "Stabilized err."], rows)
    return tab, t


def gigantic_section():
    g = pd.read_csv(OUTPUT_DIR / "gigantic_rows.csv", float_precision="round_trip")
    stored = pd.read_csv(REPORT_OUTPUTS / "BEGE_density_gigantic_loglik_row_diagnostics.csv")
    stored["case"] = [f"{a}|{int(b)}|{int(c)}" for a, b, c in zip(stored.mean_type, stored.seed, stored.draw)]
    g = g.merge(stored[["case", "exact_mpmath_loglik"]], on="case", how="left")
    rows = []
    for r in g.itertuples():
        mean, seed, draw = r.case.split("|")
        rows.append([mean, seed, draw, f4(r.stored_loglik), f4(r.exact_mpmath_loglik), f4(r.reference), f4(r.new),
                     f4(r.stabilized), f4(r.old_closed_form), f4(r.saddlepoint), f4(r.gaussian),
                     sci(err(r.new, r.reference)), sci(err(r.stabilized, r.reference))])
    return table(["Mean", "Seed", "Draw", "Stored", "Exact mpmath (stored)", "Reference", "New", "Stabilized",
                  "Old closed-form", "Saddlepoint", "Gaussian", "New err.", "Stabilized err."], rows,
                 ["---"] + ["---:"] * 12), g


def pointwise_section():
    p = pd.read_csv(OUTPUT_DIR / "pointwise.csv", float_precision="round_trip")
    stored = pd.read_csv(REPORT_OUTPUTS / "BEGE_density_gigantic_loglik_point_diagnostics.csv")
    stored["case"] = [f"{a}|{int(b)}|{int(c)}|{int(d)}" for a, b, c, d in
                      zip(stored.mean_type, stored.seed, stored.draw, stored.observation)]
    p = p.merge(stored[["case", "exact_mpmath_log_density", "fourier_log_density"]], on="case", how="left")
    p["gap"] = np.abs(p.exact_mpmath_log_density - p.stabilized)
    p = p.sort_values("gap", ascending=False).head(6)
    rows = []
    for r in p.itertuples():
        mean, seed, draw, obs = r.case.split("|")
        rows.append([mean, seed, draw, obs, f"{r.p:.2f}", f"{r.n:.2f}", f4(r.exact_mpmath_log_density),
                     f4(r.fourier_log_density), f"{r.reference:.6f}", f"{r.new:.6f}", f"{r.stabilized:.6f}",
                     f"{r.saddlepoint:.6f}", sci(err(r.new, r.reference)), sci(err(r.stabilized, r.reference))])
    return table(["Mean", "Seed", "Draw", "Obs.", "$p_t$", "$n_t$", "Exact mpmath (stored)", "Fourier (stored)",
                  "Reference", "New", "Stabilized", "Saddlepoint", "New err.", "Stabilized err."], rows,
                 ["---"] + ["---:"] * 13), p


def stress_section():
    e = pd.read_csv(OUTPUT_DIR / "evaluated_points.csv", float_precision="round_trip")
    s = e[e.experiment == "stress"].copy()
    s["total"] = s.p + s.n
    s["band"] = np.where(s.z.abs() <= 5, "|z| <= 5", "|z| > 5")
    bins = [0, 1, 10, 40, 200, 1000, np.inf]
    labels = ["< 1", "1-10", "10-40", "40-200", "200-1000", "> 1000"]
    s["shape_bin"] = pd.cut(s.total, bins=bins, labels=labels, right=False)
    names = {"new": "New", "stabilized": "Stabilized", "old_closed_form": "Old closed-form"}
    rows = []
    for band in ("|z| <= 5", "|z| > 5"):
        for lab in labels:
            g = s[(s.band == band) & (s.shape_bin == lab)]
            if g.empty:
                continue
            row = [band.replace("|", "\\|"), lab, len(g)]
            for m in names:
                d = np.abs(g[m] - g.reference)
                fin = np.isfinite(g[m])
                row += [sci(d[fin].max()) if fin.any() else "NA", int(((d > 1e-2) | ~fin).sum()), int((~fin).sum())]
            rows.append(row)
    header = ["Residual", "Total shape", "Points"]
    for m in names.values():
        header += [f"{m}: max error", f"{m}: error > 0.01", f"{m}: nonfinite"]
    return table(header, rows, ["---", "---", "---:"] + ["---:"] * 9), s


def score_section():
    s = pd.read_csv(OUTPUT_DIR / "score_check.csv")
    names = ["d_x", "d_p", "d_n", "d_sigma_p", "d_sigma_n"]
    labels = ["$\\partial/\\partial u$", "$\\partial/\\partial p$", "$\\partial/\\partial n$",
              "$\\partial/\\partial\\sigma_p$", "$\\partial/\\partial\\sigma_n$"]
    rows = []
    for nm, lab in zip(names, labels):
        a, b = s[f"new_relerr_{nm}"], s[f"fd_stabilized_relerr_{nm}"]
        rows.append([lab, sci(a.median()), sci(a.quantile(0.99)), sci(a.max()), sci(b.median()), sci(b.quantile(0.99)),
                     sci(b.max())])
    return table(["Partial", "New: median", "New: 99%", "New: max", "FD of stabilized: median", "FD: 99%", "FD: max"],
                 rows), s


def estimation_section():
    e = pd.read_csv(OUTPUT_DIR / "estimation_runs.csv")
    bench = pd.read_csv(OUTPUT_DIR / "estimation_benchmark.csv", header=None, index_col=0)[1]
    b = float(bench["loglik_new"])
    names = {"production": "A. Production: stabilized density, SLSQP, FD gradient",
             "new_fd": "B. New density, SLSQP, FD gradient", "new_score": "C. New density, SLSQP, analytical score"}
    rows = []
    for m in ("production", "new_fd", "new_score"):
        g = e[e.method == m]
        gap = (g.objective_loglik - g.loglik_new).abs()
        rows.append([names[m], len(g), int(g.success.sum()), f4(g.loglik_new.max()), f4(g.loglik_new.median()),
                     int((g.loglik_new >= b - 0.5).sum()), int((g.loglik_new >= b - 2.0).sum()),
                     f"{g.seconds.median():.1f}", f"{g.seconds.mean():.1f}", f"{g.seconds.max():.0f}",
                     f"{g.seconds.sum() / 3600:.2f}", int(g.nfev_density.median()), sci(gap.max()),
                     int((gap > 1e-3).sum())])
    tab = table(["Method", "Starts", "Converged", "Best log L", "Median log L", "Within 0.5 of benchmark",
                 "Within 2", "Median s", "Mean s", "Max s", "CPU hours", "Median density calls",
                 "Max \\|objective − exact\\|", "Objective off by > 1e-3"], rows, ["---"] + ["---:"] * 13)
    w = e.pivot(index="start_id", columns="method", values="loglik_new")
    return tab, e, bench, w


def shipped_section():
    s = pd.read_csv(OUTPUT_DIR / "shipped_pipeline_runs.csv")
    rows = []
    for name, label in (("shipped", "Shipped `DEFAULT_BOUNDS`"), ("project", "Project bounds")):
        g = s[s.bounds == name]
        st = g[g.stable_project]
        rows.append([label, len(g), int(g.success.sum()), f4(g.loglik_pipeline.max()), f4(g.loglik_pipeline.median()),
                     int(g.stable_project.sum()), f4(st.loglik_project_convention.max()) if len(st) else "NA",
                     f"{g.seconds.median():.1f}", f"{g.seconds.mean():.1f}"])
    return table(["Bounds", "Starts", "Converged", "Best log L (pipeline convention)", "Median",
                  "Stationary (project constraint)", "Best stationary log L (project convention)", "Median s",
                  "Mean s"], rows), s


def rescore_section():
    r = pd.read_csv(OUTPUT_DIR / "rescored_reported_models.csv", float_precision="round_trip")
    sel = pd.read_csv(OUTPUT_DIR / "rescored_selection.csv")
    keys = ["frequency", "specification", "mean_type"]
    best = r.loc[r.groupby(keys).loglik_stored.idxmax()].copy()
    best["exact_best_top10"] = r.groupby(keys).loglik_new.max().reindex(pd.MultiIndex.from_frame(best[keys])).to_numpy()
    best["rerank_gain"] = best.exact_best_top10 - best.loglik_new
    d = r.new_minus_stabilized.abs()
    stats = {
        "rows": len(r), "pairs": len(best),
        "stab_vs_stored": float(r.stabilized_minus_stored.abs().max()),
        "median": float(d.median()), "q90": float(d.quantile(0.9)), "q99": float(d.quantile(0.99)),
        "max": float(d.max()), "nonfinite": int((~np.isfinite(r.loglik_new)).sum()),
        "best_gt_1e3": int((best.new_minus_stabilized.abs() > 1e-3).sum()),
        "best_gt_01": int((best.new_minus_stabilized.abs() > 0.1).sum()),
        "best_up": int((best.new_minus_stabilized > 1e-3).sum()),
        "rerank_pairs": int((best.rerank_gain > 1e-8).sum()),
        "rerank_gt_01": int((best.rerank_gain > 0.01).sum()),
        "rerank_max": float(best.rerank_gain.max()),
    }
    worst = best.reindex(best.new_minus_stabilized.abs().sort_values(ascending=False).index).head(10)
    rows = [[x.frequency.capitalize(), x.specification, x.mean_type, f4(x.loglik_stored), f4(x.loglik_new),
             f4(x.new_minus_stabilized), f"{x.max_total_shape:.1f}", f4(x.exact_best_top10)] for x in worst.itertuples()]
    t1 = table(["Frequency", "Specification", "Mean", "Stored log L", "Exact log L (new)", "Exact - stored",
                "Max total shape", "Best exact log L in top 10"], rows, ["---", "---", "---"] + ["---:"] * 5)
    rows = []
    for (freq, crit, pool), g in sel.groupby(["frequency", "criterion", "pool"], sort=False):
        a = g[g.likelihood == "loglik_stored"].iloc[0]
        b = g[g.likelihood == "loglik_new"].iloc[0]
        same = (a.specification == b.specification) and (a.mean_type == b.mean_type)
        rows.append([freq.capitalize(), crit, pool, f"{a.specification}, {a.mean_type}", f4(a.value),
                     f"{b.specification}, {b.mean_type}", f4(b.value), "yes" if same else "**no**"])
    t2 = table(["Frequency", "Criterion", "Candidates", "Selected (stored log L)", "Value", "Selected (exact log L)",
                "Value", "Same model"], rows, ["---", "---", "---", "---", "---:", "---", "---:", "---"])
    return t1, t2, stats, best


PREAMBLE = "```{raw:typst}\n#set page(margin: auto)\n```\n"


def fixed_copy_section():
    """Accuracy of the project's fixed copy (BEGE_density_exact.py) from test_fixed_density.py."""
    summ = json.loads((OUTPUT_DIR / "fixed_density_summary.json").read_text())
    pts = pd.read_csv(OUTPUT_DIR / "fixed_density_points.csv", float_precision="round_trip")
    ext = pd.read_csv(OUTPUT_DIR / "fixed_density_extreme.csv", float_precision="round_trip")
    rep = pts[pts.experiment != "stress"]
    st = pts[pts.experiment == "stress"]
    rows = []
    for label, d in [("Report's tests", rep), ("Stress test", st)]:
        orig_err = np.where(np.isfinite(d.new), np.abs(d.new - d.reference), np.inf)
        rows.append([label, f"{len(d):,}", f"{int((~np.isfinite(d.new)).sum())}", sci(float(orig_err[np.isfinite(orig_err)].max())),
                     f"{int((~np.isfinite(d.fixed)).sum())}", sci(float(d.fixed_err.max()))])
    t1 = table(["Points", "Count", "Package: NaN", "Package: max error", "Fixed copy: NaN", "Fixed copy: max error"], rows)
    tot = ext.p + ext.n
    conv = np.maximum(ext.p, ext.n) >= LARGE_SHAPE_SWITCH
    bins = [(0, 1e3, "below $10^3$"), (1e3, 1e5, "$10^3$ to $10^5$"), (1e5, 1e6, "$10^5$ to $10^6$"),
            (1e6, 1e8, "$10^6$ to $10^8$"), (1e8, np.inf, "$10^8$ and above")]
    rows = []
    for lo, hi, label in bins:
        m = (tot >= lo) & (tot < hi)
        rows.append([label, f"{int(m.sum()):,}", f"{int((m & conv).sum()):,}", f"{int((~np.isfinite(ext.fixed[m])).sum())}",
                     sci(float(ext.fixed_err[m].max())), sci(float(ext.fixed_err[m].median())),
                     sci(float(ext.rounding_floor[m].median()))])
    t2 = table(["Total shape $p+n$", "Points", "Convolution route", "NaN", "Max error", "Median error",
                "Median $\\epsilon(p+n)\\ln(1+p+n)$"], rows)
    summ["extreme_convolution_points"] = int(conv.sum())
    summ["extreme_convolution_max_err"] = float(ext.fixed_err[conv].max())
    summ["extreme_closed_form_max_err"] = float(ext.fixed_err[~conv].max())
    summ["extreme_closed_form_points_above_floor"] = int(((ext.fixed_err > 8 * ext.rounding_floor)
                                                          & (ext.fixed_err > 1e-9) & ~conv).sum())
    above = ext[(ext.fixed_err > 1e-9) & ~conv]
    summ["extreme_closed_form_above_min_abs_logdensity"] = float(above.fixed.abs().min()) if len(above) else float("nan")
    return t1, t2, summ, ext


def build_report() -> str:
    fixed_t1, fixed_t2, fixed = fixed_sets_section()
    speed_t, speed, comp = speed_section()
    cons_t, cons = consistency_section()
    thr_t, thr = threshold_section()
    gig_t, gig = gigantic_section()
    pw_t, pw = pointwise_section()
    stress_t, stress = stress_section()
    score_t, score = score_section()
    est_t, est, bench, wide = estimation_section()
    ship_t, ship = shipped_section()
    resc_t1, resc_t2, rs, resc_best = rescore_section()
    smooth_max, slope_max = smoothness_figure()
    fix_t1, fix_t2, fix, fix_ext = fixed_copy_section()

    ref = pd.read_csv(OUTPUT_DIR / "reference_points.csv", float_precision="round_trip")
    hp = pd.read_csv(OUTPUT_DIR / "hyperu_highprec_recheck.csv", float_precision="round_trip")
    routes = json.loads((OUTPUT_DIR / "new_method_routes.json").read_text())
    rtime = pd.read_csv(OUTPUT_DIR / "stress_new_timing.csv")
    sm = pd.read_csv(OUTPUT_DIR / "smoothness.csv", float_precision="round_trip")

    n_ref = len(ref)
    hyp = ref[ref.hyperu_check.notna()]
    hyp_ok = int((np.abs(hyp.hyperu_check - hyp.reference) < 1e-8).sum())
    hyp_bad = hyp[np.abs(hyp.hyperu_check - hyp.reference) >= 1e-8]
    hp_ok = int((hp.gap_dps400.abs() < 1e-8).sum())

    ev = pd.read_csv(OUTPUT_DIR / "evaluated_points.csv", float_precision="round_trip")
    report_exps = ev[ev.experiment != "stress"]
    new_err_report = float(np.abs(report_exps.new - report_exps.reference).max())
    stab_err_report = float(np.abs(report_exps.stabilized - report_exps.reference).max())
    st = ev[ev.experiment == "stress"]
    st_new_nan = st[~np.isfinite(st.new)]
    st_tot = st_new_nan.p + st_new_nan.n
    st_new_max = float(np.abs(st.new - st.reference)[np.isfinite(st.new)].max())
    st_stab_max = float(np.abs(st.stabilized - st.reference).max())
    small = st[(st.p + st.n) < 40]
    small_stab = float(np.abs(small.stabilized - small.reference).max())
    n_old_nonfinite = int((~np.isfinite(st.old_closed_form)).sum())
    nan_pts = pd.read_csv(OUTPUT_DIR / "nan_points.csv")
    nan_json = json.loads((OUTPUT_DIR / "nan_scaled_tolerance.json").read_text())
    gig_stab_max = float(np.abs(gig.stabilized - gig.reference).max())
    st_err = np.abs(st.stabilized - st.reference)
    body_stab_max = float(st_err[st.z.abs() <= 5].max())
    big_err = st[st_err > 10]
    n_gauss_big = len(big_err)
    assert np.allclose(big_err.stabilized, big_err.gaussian, rtol=0, atol=1e-9)
    gauss_zmin = float(np.floor(big_err.z.abs().min()))
    n_mp_wrong = int((np.abs(gig.exact_mpmath_loglik - gig.reference) > 1e-3).sum())

    def frac_terminal(exp):
        return routes[exp]["terminal_integral_points"], routes[exp]["density_points"]

    term_report = sum(frac_terminal(e)[0] for e in routes if e != "stress")
    dens_report = sum(frac_terminal(e)[1] for e in routes if e != "stress")
    term_stress, dens_stress = frac_terminal("stress")

    prod, nfd, nsc = (est[est.method == m] for m in ("production", "new_fd", "new_score"))
    gap = (prod.objective_loglik - prod.loglik_new)
    b_ll = float(bench["loglik_new"])
    better = int((wide.new_score > wide.production + 1e-3).sum())
    worse = int((wide.new_score < wide.production - 1e-3).sum())
    better_fd = int((wide.new_fd > wide.production + 1e-3).sum())
    worse_fd = int((wide.new_fd < wide.production - 1e-3).sum())

    sp_ship = ship[ship.bounds == "shipped"]
    sp_proj = ship[ship.bounds == "project"]
    phi_cols = ["param_phi_p_plus", "param_phi_p_minus", "param_phi_n_plus", "param_phi_n_minus"]
    pinned = int((sp_ship[phi_cols].max(axis=1) > 0.5 - 1e-6).sum())
    best_proj = sp_proj.loc[sp_proj.loglik_pipeline.idxmax()]
    pers_n = best_proj.param_rho_n + 0.5 * (best_proj.param_phi_n_plus + best_proj.param_phi_n_minus)
    pers_p = best_proj.param_rho_p + 0.5 * (best_proj.param_phi_p_plus + best_proj.param_phi_p_minus)

    fs = speed[speed.experiment == "fixed_sets"]
    sp_ratio = float(np.median(fs.stabilized / fs.new))
    sp_ratio_partials = float(np.median(fs.new_with_partials / fs.new))
    rep_speed = pd.read_csv(REPORT_OUTPUTS / "BEGE_density_speed_table.csv").set_index("set")
    machine_ratio = float(np.median(fs.set_index("case").stabilized / rep_speed.my_function.reindex(fs.case).to_numpy()))
    fs_clean = fs[fs.new_terminal_integral_points == 0]
    fs_quad = fs[fs.new_terminal_integral_points > 0]
    mid = speed[(speed.experiment != "fixed_sets") & (speed.median_total_shape < 300)]
    high = speed[speed.median_total_shape >= 300]
    mid_ratio = mid.stabilized / mid.new
    high_ratio = high.new / high.stabilized
    big = speed[speed.experiment != "fixed_sets"]

    L = []
    add = L.append
    add(PREAMBLE)
    add("# Test of the New BEGE Density Method (`bege_current`)\n")
    add("This note tests the BEGE density code in `BEGE_GARCH/BEGE_Density/Justin_Code` (package `bege_current`, "
        "version 1.0.0) against the evaluators compared in the BEGE Density section of the report "
        "(`BEGE_GARCH/BEGE_Density/BEGE_Density.md`). It reruns that section's tests, adds a high-precision "
        "reference, a random stress test, a gradient check, an estimation comparison, and a rescoring of the "
        "committed BEGE results. Everything here lives in `new_method_test/`, except the project's fixed copy of the "
        "density (`BEGE_GARCH/BEGE_Density/BEGE_density_exact.py`, see The Project's Fixed Copy). No data was "
        "changed.\n")
    add("**Status (2026-12-21).** After these tests the user made the project's fixed copy the default density, "
        "re-estimated every BEGE specification with it, and replaced the BEGE results and the report with the "
        "exact-density ones; every BEGE estimator also imposes the variance band during estimation. In this note, "
        "*committed results* are the earlier stabilized-density results that the tests examined (git commit "
        "`6d826e4`, archived in `Archive/StabilizedDensity_20261221`). The paired comparison of the two searches "
        "is in `BEGE_GARCH/BEGE_Density/BEGE_Density_Exact.md`.\n")
    add("## Verdict\n")
    add(f"- **The new density is better, and by a wide margin, on accuracy.** It matched a 40-digit reference at all "
        f"{len(report_exps):,} evaluations in the report's own tests (largest error {sci(new_err_report)} in log density) "
        f"and at {len(st) - len(st_new_nan):,} of {len(st):,} random stress points (largest error "
        f"{sci(st_new_max)}). The current stabilized density is off by up to {sci(stab_err_report)} per observation on "
        f"the report's tests, which adds up to {gig_stab_max:.2f} in one stored row's log likelihood, and by up to "
        f"{st_stab_max:.0f} at one stress point, because its saddlepoint and Gaussian substitutes "
        "are approximations, not the BEGE density.\n"
        f"- **It fails safely.** At {len(st_new_nan)} stress points with total shape {st_tot.min():,.0f}–"
        f"{st_tot.max():,.0f} it returns NaN instead of a number. These are false alarms: the value it computed and "
        f"then rejected was within {sci(nan_pts.asymptotic_logpdf_error.max())} of the reference at all of them, "
        "but its accuracy checks are stricter than double precision allows at these magnitudes (see the stress "
        "test). The project's estimates never reach these shapes, but an optimizer can, so callers must treat "
        "NaN as a rejected point.\n"
        "- **The saddlepoint guard is no longer needed.** The large-shape failures that motivated the stabilized "
        "rule are failures of `scipy`/`mpmath` `hyperu`, not of the closed form. The new code evaluates the closed "
        "form accurately wherever it returns a value, at shapes up to 10,000, so the 40/50–80/500 thresholds and their "
        f"approximation error (up to {smooth_max:.3f} in log L and {slope_max:.2f} in its slope inside the blend "
        "band) go away.\n"
        f"- **Speed depends on the shapes.** At the report's fixed parameter sets the new density takes "
        f"{1e3 * fs_clean.new.min():.1f}–{1e3 * fs_clean.new.max():.1f} ms per 215-observation likelihood against "
        f"{1e3 * fs.stabilized.min():.1f}–{1e3 * fs.stabilized.max():.1f} ms for the stabilized density, except one set "
        f"where {int(fs_quad.new_terminal_integral_points.sum())} observations need its quadrature fallback "
        f"({1e3 * fs_quad.new.max():.1f} ms). At median total shapes of 78–195, where the stabilized density calls "
        f"`mpmath`, the new density is {mid_ratio.min():.0f} to {mid_ratio.max():.0f} times as fast. At median total "
        f"shapes of 390 and above, where the stabilized density uses its cheap saddlepoint and Gaussian formulas, "
        f"the new density is {high_ratio.min():.0f} to {high_ratio.max():.0f} times slower.\n"
        f"- **The analytical score is exact but does not pay off with SLSQP.** The partial derivatives match "
        "high-precision differences to about 1e-11. In a 128-start Full BEGE estimation the score-based search "
        f"found the same best likelihood as finite differences but used {nsc.seconds.sum() / max(nfd.seconds.sum(), 1e-9):.0f} "
        "times the CPU time, because the parameter bounds allow shapes at which the new code must fall back to "
        "numerical integration. The best use of the new code right now is the density value with the existing "
        "finite-difference SLSQP search.\n"
        "- **The shipped estimator (`estimate_bege`) does not follow the project's BEGE conventions** (bounds, "
        "stability constraint, initial shape state), so its estimates are not comparable with the committed "
        "results. Use the density, not the estimator.\n"
        f"- **The committed model selections do not change.** Rescoring the top 10 estimates of every reported "
        f"BEGE specification and mean ({rs['rows']:,} estimates) with the new density moves {rs['best_gt_1e3']} of "
        f"{rs['pairs']} best log likelihoods by more than 0.001 (largest {rs['max']:.2f}), but every AIC and BIC "
        "selection stays the same at both frequencies.\n")
    add("**Recommendation.** Replace the stabilized density with the new density for likelihood evaluation and for "
        "rescoring at the collection stage, keeping the project's bounds, stability constraint, initial state, "
        "and SLSQP with finite differences. Treat a NaN log density as an infeasible point. Rescoring alone leaves "
        "the current selections unchanged and moves the reported log likelihoods of the affected models by up to "
        f"{resc_best.new_minus_stabilized.abs().max():.2f}; a re-estimation with the new density could still move "
        "the optima of those models, so whether to rerun the searches is a separate decision. (These were "
        "proposals when written; see Status above for what was adopted.)\n")

    add("## The Project's Fixed Copy (2026-12-20; item 5 added 2026-12-21)\n")
    add("At the user's request, `BEGE_GARCH/BEGE_Density/BEGE_density_exact.py` is a copy of the package's "
        "`density.py` with the changes below; the package in `Justin_Code` is unchanged, and "
        "`bege_current_fix.patch` lists every difference. `BEGE_density.BEGE_log_density` returns this density, "
        "the default since 2026-12-21, unless the environment variable `BEGE_DENSITY=stabilized` is set, so one "
        "setting switches every likelihood, collection check and standard error of a run.\n")
    add("1. **Rounding-aware certificate.** The asymptotic expansion is accepted when its recurrence residual is "
        "below $\\max(5\\times10^{-13},\\ 8\\epsilon\\max|\\log U|)$, the rule tested above. The first-omitted-term "
        "check is unchanged.\n"
        "2. **Narrow peaks.** The package's terminal integral splits the line only at the saddle point $s_0$ of its "
        "integrand. When the peak is much narrower than the first quadrature nodes (width below about "
        "$10^{-3}$ in $s=\\log t$, which occurs for shapes in the hundreds of millions), every node sees a "
        "negligible value and the rule returns a far too small, finite value with a small error estimate, "
        "without a warning: two points of the extreme scan below were wrong by 108 and 63. The copy integrates "
        "a peak narrower than 0.02 on windows $s_0\\pm 2^k w$ scaled to the curvature width $w$, and checks every "
        "accepted package integral against an exact lower bound: the integrand increases up to $s_0$ and "
        "decreases after it, so the integral is at least $w\\,(f(s_0-w)+f(s_0+w))$.\n"
        "3. **Terminal fallbacks.** If the package's integral fails its own error check or the bound, the windowed "
        "integral is used (its slowly decaying left tail mapped to a bounded integrand on $(0,1]$), accepted "
        "when its error estimate is below $\\max(10^{-10},\\ 64\\epsilon\\cdot\\text{scale})$ relative, where the "
        "scale is the size of the terms of the log integrand; then the same integral in 30-digit (or wider) "
        "`mpmath` arithmetic on finite intervals. The package returned NaN in these cases.\n"
        "4. **Compiled integrands.** The positive integrals evaluate their integrand in compiled code (a numba "
        "`cfunc` passed to `quad` as a `LowLevelCallable`) with the same expressions in the same order, so "
        "QUADPACK runs the same rule. Each integral is about 20 times faster, which matters when an optimizer "
        "explores very small shapes: there many points take the integral route, and the first exact-density "
        "Constant BEGE search spent most of its time in the Python integrand. Floating-point overflow inside "
        "the integral route, whose limit is the correct value, is silenced instead of writing a numpy warning "
        "per evaluation to the job logs.\n"
        "5. **Large shapes.** The closed form adds terms of size $(p+n)\\ln(p+n)$ that cancel to a log density of "
        "order one, so its rounding error is about $\\epsilon(p+n)\\ln(p+n)$ and it carries no information near "
        "shape $10^{21}$, which the BEGE-EGARCH log-shape recursion reaches (the first exact-density BEGE-EGARCH "
        "search reported log likelihoods of order $10^{10}$ there and was discarded). When $\\max(p,n)\\ge10^5$ the "
        "copy integrates the gamma convolution $f(u)=\\sigma_n^{-1}\\int g_p(p+t)\\,g_n(n+(\\sigma_p t-u)/\\sigma_n)\\,dt$ "
        "instead, with each large-shape gamma density in centred coordinates (Stirling remainder and "
        "$\\ln(1+w)-w$) so that no term is larger than the result; a small partner shape keeps its own "
        "coordinate from the end of its support, where $v=s^n$ removes the singular factor of $n<1$ and the "
        "integral is split at every decade of $s$, because for very small $n$ the mass spreads over many decades. "
        "`test_large_shapes.py` checks it against a 60-digit `mpmath` convolution "
        "(`large_shape_reference.py`).\n")
    large = json.loads((OUTPUT_DIR / "large_shape_check.json").read_text())
    add(f"Large-shape check: the reference agrees with the exact density to "
        f"{sci(large['moderate_max_err_exact_vs_reference'])} at 60 points with moderate shapes. At "
        f"{large['above_threshold_points']:,} random points with the larger shape between $10^5$ and $10^{{22}}$ "
        "(partner shapes from $10^{-6}$ to $10^{22}$, scales from $10^{-5}$ to 2) the "
        f"copy is within {sci(large['above_threshold_max_err_production'])} of it (no NaN), while the closed form "
        "alone is off by up to "
        + ", ".join(f"{sci(b['max_err_closed_form'])} for shapes {b['lower']:.0e} to {min(b['upper'], 1e22):.0e}"
                    for b in large["bands"]) + ".\n")
    cmp = json.loads((OUTPUT_DIR / "fixed_vs_package.json").read_text())
    chg = pd.read_csv(OUTPUT_DIR / "fixed_vs_package.csv", float_precision="round_trip")
    chg = chg[np.isfinite(chg.package)]
    asym = chg[chg.route.fillna("") == "hyperu.asymptotic"]
    quad_only = chg[chg.route.fillna("").str.startswith("hyperu.terminal_integral")]
    other = chg.drop(asym.index).drop(quad_only.index)
    asym_exp = asym.experiment.value_counts()
    text = (f"Evaluated in the same process as the package (`compare_fixed_with_package.py`), the copy returns the "
            f"package's value to the last bit at {cmp['identical']:,} of the {cmp['points']:,} test points. The other "
            f"{cmp['package_nan_now_finite']} are the former NaN values, and {cmp['changed_finite']} values changed "
            "(none of these test points has a shape of $10^5$ or more, so item 5 does not apply). "
            f"At {len(asym)} points ({asym_exp.get('threshold', 0)} on the threshold path and "
            f"{asym_exp.get('stress', 0)} in the stress test, total shapes {(asym.p + asym.n).min():,.0f} to "
            f"{(asym.p + asym.n).max():,.0f}) the asymptotic expansion now passes the rounding-aware certificate "
            "instead of falling back to the recurrence or the integral: their largest error falls from "
            f"{sci(float(asym.err_package.max()))} to {sci(float(asym.err_fixed.max()))} "
            f"({int((asym.err_fixed > asym.err_package).sum())} of them become worse, by at most "
            f"{sci(float((asym.err_fixed - asym.err_package).max()))})."
            + (f" At {len(quad_only)} points both use the integral, and the values differ by rounding only (at most "
               f"{sci(float((quad_only.fixed - quad_only.package).abs().max()))}) because the copy evaluates the "
               "integrand in compiled code." if len(quad_only) else ""))
    if len(other):
        text += f" {len(other)} further points change route (largest error {sci(float(other.err_fixed.max()))})."
    add(text + " Numba compiles for the host processor, so values can also differ by about 1e-11 between grid "
        "nodes with different processors.\n")
    add("Accuracy against the 40-digit reference (absolute error in the pointwise log density):\n")
    add(fix_t1 + "\n")
    add(f"**Extreme-domain scan** (`test_fixed_density.py`). {fix['extreme_points']:,} points with $p,n$ "
        "log-uniform on $[10^{-6}, 10^{10}]$, $\\sigma_p,\\sigma_n$ log-uniform on the estimation bounds "
        "$[10^{-5}, 2]$, and standardized residual $z$ uniform on $[-5,5]$ (70%) or $[-60,60]$ (30%), every point "
        f"compared with the 40-digit reference. There is no NaN. {fix['extreme_terminal_fallbacks'].get('narrow_peak;windowed', 0):,} "
        f"points use the windowed integral for a narrow peak and {fix['extreme_terminal_fallbacks'].get('certified_rejected;windowed', 0)} "
        "after the package integral failed; none needs `mpmath`.\n")
    add(fix_t2 + "\n")
    add("Points with $\\max(p,n)<10^5$ use the closed form, whose error grows with the shapes as double-precision "
        "rounding predicts: it adds terms such as $\\ln\\Gamma(p)\\approx p\\ln p$ to reach a log density of order "
        f"one to a thousand, so its rounding error is about $\\epsilon(p+n)\\ln(1+p+n)$. Only "
        f"{fix['extreme_closed_form_points_above_floor']} of them exceed eight times that floor (and $10^{{-9}}$), all "
        f"with log densities below $-10^{{{int(np.floor(np.log10(fix['extreme_closed_form_above_min_abs_logdensity'])))}}}$, where "
        f"{sci(fix['extreme_closed_form_max_err'])} is the last digit of the value. The "
        f"{fix['extreme_convolution_points']:,} points with $\\max(p,n)\\ge10^5$ use the convolution integral of item 5; "
        f"their largest error is {sci(fix['extreme_convolution_max_err'])}. Median time per point is "
        f"{1e3 * fix['extreme_median_seconds']:.1f} ms and the maximum {1e3 * fix['extreme_max_seconds']:.0f} ms.\n")

    add("## What Was Compared\n")
    add(table(["Label", "Code", "How it evaluates the BEGE log density"], [
        ["New", "`Justin_Code/src/bege_current/density.py`",
         "Closed form with $\\log U(a,b,z)$ computed by route: small-parameter series, uniform asymptotic expansion, "
         "or a Temme/Miller–Wronskian recurrence. Each route's answer is checked by a recurrence residual; a point "
         "that fails the check, or sits near $a,b\\to 0$ or $b\\approx a$, falls back to adaptive quadrature of a "
         "positive integral. Returns NaN rather than an unchecked value. Analytical partials in $u,p,n,\\sigma_p,"
         "\\sigma_n$."],
        ["Stabilized (current)", "`BEGE_density.py`",
         "Closed form with `scipy.special.hyperu`, switching to 35-digit `mpmath.hyperu` when $a > 50$ or "
         "$b \\ge 40$; saddlepoint guard from total shape 40, blend 50–80, saddlepoint used directly when "
         "$\\max(p,n) \\ge 180$, Gaussian density above total shape 500 when skewness and excess kurtosis are "
         "below 0.03."],
        ["Old closed-form", "`BEGE_density_Justin.py`",
         "The report's \"Justin's closed-form\": `scipy` `hyperu`, with 25-digit `mpmath.hyperu` when "
         "$b \\ge 40$ or `scipy` fails, and no shape cutoff."],
        ["Saddlepoint, Gaussian, Numerical", "`BEGE_density.py`, `BEGE_density_Numerical_Integration.py`",
         "As in the report."],
        ["Reference", "`new_method_test/reference_density.py`",
         "Convolution integral of the two gamma densities in 40-digit `mpmath` tanh-sinh quadrature, split at the "
         "integrand's mode and scale points."],
    ], ["---", "---", "---"]))
    add("")
    add("The tests use the report's inputs: ARX(1,1) OLS residuals for 1969Q2–2022Q4 (215 observations, "
        f"2023 vintage, read from git commit `6403755`), the five fixed parameter sets, the shape-consistency grids, "
        "the seed 45/draw 25 threshold path, the eight stored BadGood rows with large stored likelihoods, and their "
        "pointwise diagnostics. The inputs reproduce the report: the stabilized density gives the report's numbers "
        "to about 1e-10 on the fixed sets and to 1.3e-12 on the stored BadGood rows. The estimation and rescoring "
        "tests use the 2026-10-20 vintage (230 quarterly and 692 monthly observations), as the committed results "
        "do. Likelihoods are compared only within a vintage.\n")

    add("### Validating the reference\n")
    add(f"The reference was computed at {n_ref:,} distinct points. Every quadrature error estimate is below "
        f"{sci(ref.reference_rel_error.max())}. Very small shapes needed a change of variable (without it the "
        "error was 5e-4 at a shape of 1e-4); after it, the reference matches a 60-digit run and an 80-digit "
        f"`mpmath.hyperu` closed form. On a random {len(hyp)/n_ref:.0%} subset plus all pointwise rows, a 50-digit "
        f"`mpmath.hyperu` closed form agrees with the reference to 1e-8 at {hyp_ok} of {len(hyp)} points. All "
        f"{len(hyp_bad)} disagreements have total shape {(hyp_bad.p + hyp_bad.n).min():.0f} or more, and there "
        f"`mpmath.hyperu` is wrong without a warning (values up to {hyp_bad.hyperu_check.max():.0f} for a log density "
        f"near −3.4). At 400 digits it agrees with the reference at {hp_ok} of {len(hp)} of them, and the "
        f"remaining {len(hp) - hp_ok} have $p \\ge {hp[hp.gap_dps400.abs() >= 1e-8].p.min():,.0f}$. This matters for reading the report: its \"Exact mpmath\" "
        "column is reliable only below a total shape of about 200 (see the threshold and stored-row tables below).\n")

    add("## Accuracy\n")
    add("### Fixed-shape parameter sets\n")
    add("Log likelihoods over the 215 residuals:\n")
    add(fixed_t1 + "\n")
    add("Absolute error against the reference:\n")
    add(fixed_t2 + "\n")
    add("At these moderate shapes every closed form is accurate; the new method is closer by three to four digits. "
        "The numerical integrator's error (1e-2 at 5,000 grid points, 3e-3 at 50,000) shows why the report treated "
        "it as a convergence check rather than a benchmark.\n")
    add("### Shape-consistency grids\n")
    add("One shape varies over the report's grid (0.05 to 5,000) with the others at their medians. Errors are for "
        "the 215-observation log likelihood:\n")
    add(cons_t + "\n")
    add("![Consistency error](figures/consistency_error.png)\n")
    add("The stabilized density is off by 0.13–0.16 in log L when one shape is near 100, where the saddlepoint "
        "blend takes over. The old closed form survives these grids because the other shape stays at its median; it breaks when both shapes are large, as on the threshold path.\n")
    add("### Threshold experiment\n")
    add("The report's variance-preserving path, extended to $c = 20$ (median total shape about 3,900):\n")
    add(thr_t + "\n")
    add("![Threshold experiment](figures/threshold_error.png)\n")
    add("The new density matches the reference to 1e-10 along the whole path. The stabilized density is accurate "
        "up to $c = 0.2$ and then off by 8e-4 to 2e-2 for every larger $c$: the error is the saddlepoint "
        "approximation's, not a failure. The stored \"Exact mpmath\" column agrees with the reference up to "
        "$c = 1.05$ and is wrong from $c = 1.1$; the report attributed those values to the closed form, but they "
        "are `mpmath.hyperu` failures at the precision used. The old closed form fails from $c = 0.9$.\n")
    add("### Stored BadGood rows with large likelihoods\n")
    add(gig_t + "\n")
    add(f"The new density reproduces the reference for all eight rows. The stabilized density is off by 0.004 to "
        f"0.50. For {n_mp_wrong} rows the report's \"Exact mpmath\" value is far from the truth (for example −1,889.5667 for "
        "Constant seed 29 draw 31, whose true value is −770.6406), so those cells should not be read as exact. In "
        "the Constant seed 1 draw 9 row the Gaussian density (−561.6200) is closer to the truth than the stabilized "
        "density (−561.1096).\n")
    add("### Pointwise diagnostics\n")
    add("The six observations with the largest stored exact-versus-stabilized gaps:\n")
    add(pw_t + "\n")
    add("The new density agrees with the stored Fourier inversion and with the reference to 1e-13. The stabilized "
        "density is accurate to 7e-5 at the first three observations but off by about 2e-3 at the last three, which "
        "the report's own Fourier column already showed.\n")
    add("### Random stress test\n")
    add(f"{len(st):,} points with $p,n$ log-uniform on $[10^{{-4}}, 10^{{4}}]$, $\\sigma_p,\\sigma_n$ log-uniform "
        "on $[10^{-3}, 2]$, and standardized residual $z$ uniform on $[-5,5]$ (75%) or $[-40,40]$ (25%). Errors are "
        "absolute errors in the pointwise log density; nonfinite values count as errors above 0.01.\n")
    add(stress_t + "\n")
    add("![Stress test](figures/stress_error.png)\n")
    add(f"Below a total shape of 40 the stabilized and old closed-form densities give the same values and are "
        f"accurate (largest error {sci(small_stab)}). Above 40 the stabilized density has errors above 0.01 at "
        "hundreds of points, including in the body of the distribution ($|z| \\le 5$, errors up to "
        f"{body_stab_max:.1f}). All {n_gauss_big} errors above 10 (up to {st_stab_max:.0f}) are points where the "
        f"Gaussian substitute applies and $|z| \\ge {gauss_zmin:.0f}$, far in the tail. The old closed form produces {n_old_nonfinite} nonfinite values. The new "
        f"density's only failures are the {len(st_new_nan)} NaN values.\n")
    add(f"**Why the new density returns NaN** (`nan_diagnostics.py`). All {len(nan_pts)} NaN points have total "
        f"shape of at least {st_tot.min():,.0f}, and the shape that enters $U$ for that residual's sign is at least "
        f"{nan_pts.a.min():,.0f}, so $|\\log U|$ is between {nan_pts.log_u.abs().min():,.0f} and "
        f"{nan_pts.log_u.abs().max():,.0f}. Three steps fail in turn:\n")
    add(f"- The uniform asymptotic expansion gives the right value (within "
        f"{sci(nan_pts.asymptotic_logpdf_error.max())} of the reference), but its recurrence-residual check has a "
        f"fixed tolerance of {sci(nan_pts.certificate_tolerance.iloc[0])}. That residual is rounding error "
        f"proportional to $|\\log U|$ (median {nan_pts.residual_over_eps_abs_log_u.median():.1f} times machine "
        "epsilon times $|\\log U|$ at these points), so the check cannot pass once $|\\log U|$ is in the "
        "thousands.\n")
    add(f"- The recurrence backup needs about $p+n$ steps and is capped at 8,192; "
        f"{int(nan_pts.route.str.endswith('work_limit').sum())} points exceed the cap and "
        f"{int(nan_pts.route.str.contains('m_series').sum())} fails its series.\n")
    add("- The quadrature fallback reaches a relative error estimate of about 5e-11 to 9e-11, just above its "
        "acceptance bound of 4e-11, so it is rejected and the result is NaN.\n")
    add(f"Letting the check's tolerance grow with the magnitude, {nan_json['scaled_rule'].replace('|log U|', '$|\\log U|$')}, "
        f"accepts all {nan_json['nan_points_newly_accepted']} NaN points and {nan_json['newly_accepted']} values in "
        f"total that the fixed tolerance rejects; the largest log-density error among them is "
        f"{sci(nan_json['newly_accepted_max_logpdf_error'])}. The project's fixed copy applies this rule (see "
        "The Project's Fixed Copy); the package itself was not changed.\n")
    add("### Smoothness along the threshold path\n")
    add(f"A finer path of {len(sm)} values of $c$ in $[0.1, 2]$. The new density equals the reference here, so the "
        "plot shows the stabilized density's error and the error in the slope of log L with respect to $c$:\n")
    add("![Smoothness](figures/smoothness.png)\n")
    add(f"The stabilized density's error reaches {smooth_max:.3f} in log L and {slope_max:.2f} in the slope "
        "(the true slope is about 3 to 5) in and around the 50–80 blend band. An optimizer sees this as a "
        "distorted gradient; the new density has none of it.\n")

    add("## Speed\n")
    add("Median milliseconds per 215-observation log-likelihood call, all methods in the same process after "
        "warm-up (median of seven repeats):\n")
    add(speed_t + "\n")
    add(f"- On the five fixed sets the new density is {sp_ratio:.1f} times as fast as the stabilized density "
        f"(median); the exception is the first set, where {int(fs_quad.new_terminal_integral_points.sum())} "
        "observations use the quadrature fallback. Computing the five partial derivatives as well costs "
        f"{sp_ratio_partials:.1f} times the density "
        "alone.\n")
    add(f"- The stabilized density is slow at median total shapes of 78–195 "
        "because, for observations with $\\max(p,n) < 180$, it still evaluates the closed form with scalar "
        "35-digit `mpmath` calls before blending or replacing it; at larger shapes it uses the saddlepoint "
        "directly and is fast. The old closed form was not timed at $c = 20$: there it sends every observation to "
        "`mpmath`, many calls fail after about 20 seconds each, and the result is nonfinite.\n")
    add(f"- Absolute times are about {machine_ratio:.0f} times those in the report's speed table because this node "
        f"is slower (the stabilized density took {1e3 * rep_speed.my_function.min():.1f}–"
        f"{1e3 * rep_speed.my_function.max():.1f} ms there and {1e3 * fs.stabilized.min():.1f}–"
        f"{1e3 * fs.stabilized.max():.1f} ms here on the same inputs); compare methods within this table.\n")
    term = rtime[rtime.route.str.contains("terminal")]
    fast = rtime[~rtime.route.str.contains("terminal")]
    boundary = int(rtime.loc[rtime.route == "hyperu.terminal_integral.boundary", "points"].sum())
    add(f"- A single-point call of the new density takes about {1e3 * fast.median_seconds.min():.1f}–"
        f"{1e3 * fast.median_seconds.max():.1f} ms on its fast routes, mostly call overhead, and about "
        f"{1e3 * term.median_seconds.median():.1f} ms when it uses the quadrature fallback (stress-test medians by "
        f"route). The fallback was used for {term_report} of {dens_report:,} points in the report's tests and "
        f"{term_stress} of {dens_stress:,} stress points; {boundary} of the latter fall under its boundary rule (a "
        "shape, or $|b-a|$, below 1e-3).\n")
    add(f"- First call in a fresh process with an empty Numba cache: import {comp['import_seconds']:.1f} s, first "
        f"density call {comp['first_density_call_seconds']:.1f} s, first call with partials "
        f"{comp['first_partials_call_seconds']:.1f} s. Later processes reuse the on-disk cache. On the grid, "
        "`NUMBA_CACHE_DIR` should point to a writable folder on scratch.\n")

    add("## Analytical Score\n")
    add("Relative error of each partial derivative of the pointwise log density at 400 random points ($p,n$ in "
        "$[10^{-3},10^3]$, $\\sigma$ in $[0.01,2]$, $z$ in $[-6,6]$), against central differences of the 40-digit "
        "reference. The last three columns give forward differences of the stabilized density, which is what "
        "the production SLSQP gradient uses:\n")
    add(score_t + "\n")
    add("The new partials are exact to about 1e-11. Finite differences of the stabilized density are fine at the "
        "median but wrong by 50% or more at the worst 1% of points, all of which have total shape above 80, where the saddlepoint guard is active. For the "
        "full Full BEGE likelihood the chain rule through the shape recursion was coded in "
        "`run_estimation_test.py`; it matches central differences of the new-density likelihood to 4e-7 "
        "(relative).\n")

    add("## Estimation\n")
    add("### Full BEGE with the Constant mean, quarterly 2026-10-20 vintage\n")
    add("Three estimators share the project's setting (bounds, stability constraint "
        "$\\rho+(\\phi^++\\phi^-)/2<1-10^{-6}$, first shape state at its unconditional value, shape floor 1e-4, "
        "SLSQP with `maxiter` 800 and `ftol` 1e-8) and the same 128 random starts drawn as in the BEGE README. "
        "They differ only in the density and the gradient. Every final estimate is rescored with the new density. "
        f"The benchmark is the best committed estimate from the 10,000-start production search, whose log L is "
        f"{f4(float(bench['stored_loglik']))} stored and {f4(b_ll)} under the new density.\n")
    add(est_t + "\n")
    add(f"- All three reach essentially the same best likelihood from these 128 starts ({f4(prod.loglik_new.max())} "
        f"to {f4(nsc.loglik_new.max())}); none reaches the 10,000-start benchmark, which is expected with 1.3% of "
        "the starts.\n")
    add(f"- The new density gives a better median end point (by about "
        f"{nsc.loglik_new.median() - prod.loglik_new.median():.2f} in log L). Start by start, the score-based search ends higher than production in {better} and lower in "
        f"{worse} of 128 starts; the finite-difference search with the new density ends higher in {better_fd} and "
        f"lower in {worse_fd}. Neither split is far from even.\n")
    add(f"- The production objective (stabilized density) differs from the exact log likelihood at its own end "
        f"point by more than 1e-3 in {int((gap.abs() > 1e-3).sum())} of 128 runs and by up to "
        f"{gap.abs().max():.2f}; in {int((gap < -1e-3).sum())} of those the stabilized value is lower. The ranking "
        "of the ten best end points is the same under both densities.\n")
    add(f"- The finite-difference search with the new density costs about the same CPU time as production "
        f"({nfd.seconds.sum() / 3600:.2f} versus {prod.seconds.sum() / 3600:.2f} hours). The score-based search is "
        f"{nsc.seconds.sum() / prod.seconds.sum():.0f} times as expensive even though it needs far fewer density "
        "calls: with the project bounds, SLSQP visits points where a shape sits at the 1e-4 floor (below the new "
        "code's 1e-3 boundary threshold) or is in the millions, and the new code then uses quadrature for those "
        "observations. In one traced start, 595 of 708 likelihood calls used the quadrature fallback for at least "
        f"one observation. {int((nfd.success == 0).sum())} finite-difference runs with the new density stopped with "
        "\"Inequality constraints incompatible\"; their estimates are kept in the table.\n")
    add("### The shipped estimator\n")
    add("`bege_current.estimate_bege` was run as shipped (L-BFGS-B, mean fixed at zero for comparability, 64 "
        "starts), once with its own `DEFAULT_BOUNDS` and once with the project bounds. Its likelihood convention "
        "differs from the project's: the shape recursion starts at $\\bar p/(1-\\rho)$ (the zero-shock level), has no "
        "floor, and imposes no stability constraint. The \"project convention\" column rescores each estimate with "
        "the project's initial state and floor:\n")
    add(ship_t + "\n")
    add(f"- With the shipped bounds ($\\phi\\le 0.5$, $\\rho\\le 0.999$) every run converges, but {pinned} of 64 "
        "estimates have a $\\phi$ at its upper bound. Most committed best estimates have a largest $\\phi$ "
        "between 0.5 and 1.55, outside the shipped box.\n")
    add(f"- With the project bounds its best estimate has log L {f4(best_proj.loglik_pipeline)}, but it is "
        f"nonstationary ($\\rho_n+(\\phi_n^++\\phi_n^-)/2 = {pers_n:.2f}$, $\\rho_p+(\\phi_p^++\\phi_p^-)/2 = "
        f"{pers_p:.2f}$); only {int(sp_proj.stable_project.sum())} of 64 estimates satisfy the project's constraint.\n")
    add("- The same parameters give a different likelihood under the two initial-state conventions (for one "
        "estimate, −180.19 with the zero-shock start and −178.92 with the project's), so the shipped estimator's "
        "log likelihoods cannot be compared with the committed ones. Each start took about 25 seconds.\n")

    add("## Effect on the Committed BEGE Results\n")
    add(f"`rescore_reported_models.py` rebuilt the residuals and shape paths of the ten best stored estimates for "
        f"every specification and mean used in `BEGE_GARCH/model_selection` ({rs['pairs']} pairs, {rs['rows']:,} "
        "estimates, both frequencies, 2026-10-20 vintage) and evaluated them with both densities. The stabilized "
        f"density reproduces the stored log likelihoods to {sci(rs['stab_vs_stored'])}, so the paths are right. "
        f"The new density is finite for all of them. The absolute change in log L has median {sci(rs['median'])}, "
        f"90th percentile {rs['q90']:.3f}, 99th percentile {rs['q99']:.3f}, and maximum {rs['max']:.2f}. Among "
        f"the {rs['pairs']} stored best estimates, {rs['best_gt_1e3']} move by more than 0.001 and "
        f"{rs['best_gt_01']} by more than 0.1. Within the top 10, a different estimate would be best under the new "
        f"density in {rs['rerank_pairs']} pairs, but the gain exceeds 0.01 in only {rs['rerank_gt_01']} "
        f"(largest {rs['rerank_max']:.3f}).\n")
    add("Largest changes among the stored best estimates:\n")
    add(resc_t1 + "\n")
    add("AIC and BIC selection over the same candidates, using stored and exact log likelihoods (values are the "
        "criteria):\n")
    add(resc_t2 + "\n")
    add("The selected models do not change. Their own log likelihoods move by at most 0.023 (monthly Symmetric "
        "BEGE, ARX(1,1)); the quarterly selections are unchanged to 1e-8. A full re-estimation with the new "
        "density could still find different optima for the models whose likelihoods shifted; this test checked "
        "only the existing candidates.\n")

    add("## Caveats\n")
    add("- The new code's 1e-3 boundary threshold for $a, b$ and $|b-a|$ is below the project's 1e-4 shape floor, "
        "so shapes near the floor always use quadrature: correct but slow.\n")
    add("- NaN at extreme shapes must be handled by the caller (reject the trial point or return a large "
        "penalty). In this test the SLSQP wrapper returned a penalty value for nonfinite likelihoods.\n")
    add("- These tests cover the Full BEGE recursion for estimation. The density is shared by all specifications, "
        "so the accuracy results carry over, but the speed of a search depends on how far each specification's "
        "shapes travel.\n")
    add("- `BEGE_density_Justin.py` sets `mpmath` to 25 digits when imported, and the setting is global, so in "
        "these test processes (as in `BEGE_density_audit.py`, which built the report's tables) the stabilized "
        "density's `mpmath` calls ran at 25 rather than 35 digits. Production estimation does not import that "
        "module. Rerunning the stabilized density at 35 digits changed no value in the report's tests and 2 of "
        "3,000 stress points, both already wrong at either precision (errors 0.035 and 0.13 at total shape 61; "
        "1.17 and 1.24 at total shape 66), so no table count changes. The rescoring reproduces the stored "
        "production likelihoods to 1.5e-5, so the estimation and rescoring comparisons are unaffected.\n")
    add("- Wall-clock times are from CBS Grid nodes (estimation, rescoring) and an interactive research node (density "
        "timings); ratios within a table are comparable, absolute times only roughly.\n")

    add("## Files and Reproduction\n")
    add(table(["Step", "Script", "Output"], [
        ["Test points", "`build_points.py`", "`outputs/points.csv`, `outputs/score_points.csv`"],
        ["40-digit reference (grid job)", "`compute_reference.py`", "`outputs/reference_points.csv`, "
         "`outputs/reference_scores.csv`"],
        ["400-digit `hyperu` recheck", "`crosscheck_hyperu_highprec.py`", "`outputs/hyperu_highprec_recheck.csv`"],
        ["Density tests, speed, figures", "`run_density_tests.py`", "accuracy and speed CSVs, `figures/`"],
        ["Estimation comparison (grid job)", "`run_estimation_test.py`", "`outputs/estimation_runs.csv`"],
        ["Shipped estimator (grid job)", "`run_shipped_pipeline_test.py`", "`outputs/shipped_pipeline_runs.csv`"],
        ["Rescoring committed results (grid job)", "`rescore_reported_models.py`",
         "`outputs/rescored_reported_models.csv`, `outputs/rescored_selection.csv`"],
        ["Diagnosis of NaN values", "`nan_diagnostics.py`", "`outputs/nan_points.csv`, "
         "`outputs/nan_scaled_tolerance.json`"],
        ["Fixed copy of the density", "`../BEGE_density_exact.py`", "`bege_current_fix.patch` (differences from the package)"],
        ["Tests of the fixed copy (grid job)", "`test_fixed_density.py`", "`outputs/fixed_density_points.csv`, "
         "`outputs/fixed_density_extreme.csv`, `outputs/fixed_density_summary.json`"],
        ["Fixed copy against the package, same process", "`compare_fixed_with_package.py`",
         "`outputs/fixed_vs_package.csv`, `outputs/fixed_vs_package.json`"],
        ["This report", "`write_report.py`", "`README.md`"],
    ], ["---", "---", "---"]))
    add("")
    add("Run the scripts in the order listed with the project environment "
        "(`~/.conda/envs/inflation_dynamics/bin/python`) from `new_method_test/`. Grid job scripts and logs are in "
        "`/scratch/hs3370/Inflation_Dynamics/BEGE_Density_new_method_test/`.\n")
    out = []
    for i, block in enumerate(L):
        out.append(block)
        nxt = L[i + 1] if i + 1 < len(L) else ""
        sep = "" if (block.startswith("- ") and nxt.startswith("- ")) else "\n"
        out.append(sep)
    text = "".join(out)
    return re.sub(r"\n{3,}", "\n\n", text)


def _print_tables():
    for name, fn in [("fixed", fixed_sets_section), ("speed", speed_section), ("consistency", consistency_section),
                     ("threshold", threshold_section), ("gigantic", gigantic_section), ("pointwise", pointwise_section),
                     ("stress", stress_section), ("score", score_section), ("estimation", estimation_section),
                     ("shipped", shipped_section)]:
        out = fn()
        for item in out:
            if isinstance(item, str):
                print(f"\n### {name}\n{item}")


def smoothness_figure():
    """Stabilized minus exact log L along the fine c grid (the new method equals the reference)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from common import FIGURE_DIR

    sm = pd.read_csv(OUTPUT_DIR / "smoothness.csv", float_precision="round_trip")
    diff = sm.stabilized - sm.new
    slope_new = np.gradient(sm.new.to_numpy(), sm.scale_c.to_numpy())
    slope_stab = np.gradient(sm.stabilized.to_numpy(), sm.scale_c.to_numpy())
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 6.0), sharex=True)
    axes[0].plot(sm.scale_c, diff, color="#d1495b", lw=1.3)
    axes[0].axhline(0, color="black", lw=0.6)
    axes[0].set_ylabel("stabilized - exact log L")
    axes[0].set_title("Stabilized density error along the threshold-experiment path (381 points)")
    axes[1].plot(sm.scale_c, slope_stab - slope_new, color="#d1495b", lw=1.1)
    axes[1].axhline(0, color="black", lw=0.6)
    axes[1].set_ylabel("error in d log L / dc")
    axes[1].set_xlabel("variance-preserving shape scale c")
    for ax in axes:
        ax.axvspan(50 / 194.9, 80 / 194.9, color="#cccccc", alpha=0.5, lw=0)
    axes[0].text(65 / 194.9, axes[0].get_ylim()[0] * 0.15, "median total shape\nin blend band 50-80", ha="center",
                 fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "smoothness.png", dpi=170)
    plt.close(fig)
    return float(np.abs(diff).max()), float(np.abs(slope_stab - slope_new).max())


if __name__ == "__main__":
    text = build_report()
    assert text.startswith(PREAMBLE)
    REPORT.write_text(text)
    print(f"wrote {REPORT}")
