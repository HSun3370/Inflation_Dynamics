"""Write BEGE_GARCH/BEGE_Density/BEGE_Density_Exact.md, the evaluation of the exact BEGE
density. It was Appendix B of the report until 2026-12-21, when the user removed it from
the PDF (the report now states only that the density is adapted from the new exact
evaluator); it remains the project's documentation of the evaluator and its tests.

Every number is read from the saved outputs of this folder's tests and from the collected
BEGE results:

* outputs/fixed_density_points.csv, fixed_density_summary.json (test_fixed_density.py),
  fixed_vs_package.json (compare_fixed_with_package.py), fixed_speed.csv
  (time_fixed_density.py), search_cpu_time.csv (search_cpu_time.py), and the earlier test outputs (fixed_sets.csv, threshold.csv,
  gigantic_rows.csv, stress_summary.csv, evaluated_points.csv), and large_shape_check.json
  (test_large_shapes.py), egarch_first_exact_search.json (summarize_first_egarch_search.py);
* outputs/rescored_reported_models.csv (rescore_reported_models.py): the stabilized
  search's estimates under the exact density;
* BEGE_GARCH/model_selection/results*/ (select_bege_models.py, exact density) and the
  stabilized-density selection archived in Archive/StabilizedDensity_20261221/BEGE_GARCH/
  model_selection/results*/: the best admissible estimate of every reported specification
  and mean process, and the AIC/BIC selections, under each density.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import DENSITY_DIR, OUTPUT_DIR, PROJECT_ROOT

TARGET = DENSITY_DIR / "BEGE_Density_Exact.md"
SELECTION_DIR = PROJECT_ROOT / "BEGE_GARCH" / "model_selection"
# The stabilized-density selection, superseded on 2026-12-21, is kept in the archive.
STABILIZED_SELECTION_DIR = PROJECT_ROOT / "Archive" / "StabilizedDensity_20261221" / "BEGE_GARCH" / "model_selection"
SELECTION_DIRS = {"stabilized": STABILIZED_SELECTION_DIR, "exact": SELECTION_DIR}
PREAMBLE = "```{raw:typst}\n#set page(margin: auto)\n```\n"
THRESHOLD_ROWS = ["c=0.1", "c=0.2", "c=0.4", "c=0.8", "c=0.9", "c=1", "c=1.1", "c=1.2", "c=1.4", "c=2", "c=3", "c=5",
                  "c=10", "c=20"]
# Reader-facing mean labels (user decision 2026-12-22): the mean SPF_t, saved as `constant`
# (search outputs) or `Constant` (selection CSVs), is reported as "SPF forecast".
MEAN_DISPLAY = {"zero": "Zero", "constant": "SPF forecast", "Constant": "SPF forecast"}
REPORT_MEANS = ["Zero", "SPF forecast", "ARX(1,1)", "ARX(2,1)", "ARX(2,2)"]
LARGE_SHAPE_SWITCH = 1e5
SPEC_ORDER = ["Constant BEGE", "Symmetric BEGE", "BadGood BEGE", "Inflation/Deflation BEGE",
              "Constant-p Full BEGE", "Constant-n Full BEGE", "Full BEGE", "BEGE-EGARCH"]


def f4(v):
    return "NA" if v is None or not np.isfinite(v) else f"{v:.4f}"


def sci(v):
    """Small errors in scientific notation, errors of one or more as plain numbers."""
    if v is None or not np.isfinite(v):
        return "NA"
    if v == 0:
        return "0"
    if v >= 10:
        return f"{v:,.0f}"
    if v >= 1:
        return f"{v:.2f}"
    return f"{v:.1e}"


def sci_power(v):
    """A large number as a signed power of ten in LaTeX, e.g. $-4\\times10^{10}$."""
    exponent = int(np.floor(np.log10(abs(v))))
    mantissa = v / 10 ** exponent
    return f"${mantissa:.0f}\\times10^{{{exponent}}}$" if abs(mantissa) >= 1.5 else f"${'-' if v < 0 else ''}10^{{{exponent}}}$"


def table(header, rows, align=None):
    align = align or ["---"] + ["---:"] * (len(header) - 1)
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def exact_case_totals(points: pd.DataFrame, experiment: str) -> pd.Series:
    sub = points[points.experiment == experiment]
    return sub.groupby("case", sort=False).fixed.sum()


def accuracy_tables(points):
    fixed = pd.read_csv(OUTPUT_DIR / "fixed_sets.csv", float_precision="round_trip")
    exact = exact_case_totals(points, "fixed_sets")
    labels = {"p q05, n median": "$p$ q05, $n$ median", "p median, n median": "$p$ median, $n$ median",
              "p q95, n median": "$p$ q95, $n$ median", "p median, n q05": "$p$ median, $n$ q05",
              "p median, n q95": "$p$ median, $n$ q95"}
    rows = []
    for r in fixed.itertuples():
        e = exact[r.case]
        rows.append([labels[r.case], f"{r.reference:.6f}", f"{e:.6f}", f"{r.stabilized:.6f}",
                     f"{r.numerical_50000:.6f}", sci(abs(e - r.reference)), sci(abs(r.stabilized - r.reference)),
                     sci(abs(r.numerical_50000 - r.reference))])
    t_fixed = table(["Parameter set", "Reference", "Exact", "Stabilized", "Numerical 50000", "Exact err.",
                     "Stabilized err.", "Numerical err."], rows)

    thr = pd.read_csv(OUTPUT_DIR / "threshold.csv", float_precision="round_trip").set_index("case")
    exact = exact_case_totals(points, "threshold")
    rows = []
    for case in THRESHOLD_ROWS:
        r = thr.loc[case]
        e = exact[case]
        rows.append([f"{float(case[2:]):.1f}", f"{r.median_total_shape:.1f}", f4(r.reference), f4(e),
                     f4(r.stabilized), f4(r.old_closed_form), f4(r.saddlepoint), f4(r.gaussian),
                     sci(abs(e - r.reference)), sci(abs(r.stabilized - r.reference))])
    t_thr = table(["$c$", "Med. total shape", "Reference", "Exact", "Stabilized", "Earlier closed form",
                   "Saddlepoint", "Gaussian", "Exact err.", "Stabilized err."], rows)
    thr_all_err = (exact.reindex(thr.index) - thr.reference).abs()
    thr_stab_err = (thr.stabilized - thr.reference).abs()

    gig = pd.read_csv(OUTPUT_DIR / "gigantic_rows.csv", float_precision="round_trip")
    exact = exact_case_totals(points, "gigantic_rows")
    rows = []
    for r in gig.itertuples():
        mean, seed, draw = r.case.split("|")
        e = exact[r.case]
        rows.append([MEAN_DISPLAY.get(mean, mean), seed, draw, f4(r.stored_loglik), f4(r.reference), f4(e),
                     f4(r.stabilized), sci(abs(e - r.reference)), sci(abs(r.stabilized - r.reference))])
    t_gig = table(["Mean", "Seed", "Draw", "Stored", "Reference", "Exact", "Stabilized", "Exact err.",
                   "Stabilized err."], rows)
    gig_err = (exact.reindex(gig.case).to_numpy() - gig.reference.to_numpy())
    gig_stab = (gig.stabilized - gig.reference).abs()
    return t_fixed, t_thr, t_gig, dict(thr_exact_max=float(thr_all_err.max()), thr_stab_min=float(
        thr_stab_err[thr.median_total_shape > 50].min()), thr_stab_max=float(thr_stab_err.max()),
        gig_exact_max=float(np.abs(gig_err).max()), gig_stab_max=float(gig_stab.max()),
        thr_cmax=float(thr.scale_c.max()), thr_shape_max=float(thr.median_total_shape.max()))


def random_tests_table(points, summ):
    ev = pd.read_csv(OUTPUT_DIR / "evaluated_points.csv", float_precision="round_trip")
    st = ev[ev.experiment == "stress"]
    report = points[points.experiment != "stress"]
    stress = points[points.experiment == "stress"]
    stab_report = float((ev[ev.experiment != "stress"].stabilized - ev[ev.experiment != "stress"].reference).abs().max())
    stab_st = (st.stabilized - st.reference).abs()
    ext = pd.read_csv(OUTPUT_DIR / "fixed_density_extreme.csv", float_precision="round_trip")
    big = np.maximum(ext.p, ext.n) >= LARGE_SHAPE_SWITCH
    rows = [
        ["Points of the tests above", f"{len(report):,}", "0", sci(float(report.fixed_err.max())), sci(stab_report)],
        ["Random stress test", f"{len(stress):,}", f"{int((~np.isfinite(stress.fixed)).sum())}",
         sci(float(stress.fixed_err.max())), sci(float(stab_st.max()))],
        ["Extreme scan, $\\max(p,n)<10^5$", f"{int((~big).sum()):,}", f"{int((~np.isfinite(ext.fixed[~big])).sum())}",
         sci(float(ext.fixed_err[~big].max())), "---"],
        ["Extreme scan, $\\max(p,n)\\ge10^5$", f"{int(big.sum()):,}",
         f"{int((~np.isfinite(ext.fixed[big])).sum())}", sci(float(ext.fixed_err[big].max())), "---"],
    ]
    t = table(["Points", "Count", "Exact: nonfinite", "Exact: max error", "Stabilized: max error"], rows)
    small = st[(st.p + st.n) < 40]
    return t, dict(stress_stab_max=float(stab_st.max()), stress_stab_gt_001=int((stab_st > 0.01).sum()),
                   small_stab=float((small.stabilized - small.reference).abs().max()),
                   ext_points=int(len(ext)), ext_nonfinite=int((~np.isfinite(ext.fixed)).sum()),
                   ext_small_max=float(ext.fixed_err[~big].max()), ext_big_max=float(ext.fixed_err[big].max()))


def large_shape_table(large):
    """Accuracy of the large-shape route against the 60-digit convolution (test_large_shapes.py)."""
    def band(lo, hi):
        return f"$10^{{{int(round(np.log10(lo)))}}}$ to $10^{{{int(round(np.log10(hi)))}}}$"
    rows = [[f"below $10^5$ (closed form)", f"{large['below_threshold_points']:,}",
             sci(large['below_threshold_max_err']), sci(large['below_threshold_max_err'])]]
    for b in large["bands"]:
        hi = min(b["upper"], 1e22)
        rows.append([band(b["lower"], hi), f"{b['points']:,}", sci(b["max_err_production"]),
                     sci(b["max_err_closed_form"])])
    return table(["Larger shape", "Points", "Exact density: max error", "Closed form alone: max error"], rows)


def speed_table():
    s = pd.read_csv(OUTPUT_DIR / "fixed_speed.csv")
    labels = {"p q05, n median": "Fixed set: $p$ q05, $n$ median", "p median, n median": "Fixed set: $p$ median, $n$ median",
              "p q95, n median": "Fixed set: $p$ q95, $n$ median", "p median, n q05": "Fixed set: $p$ median, $n$ q05",
              "p median, n q95": "Fixed set: $p$ median, $n$ q95"}
    rows = []
    for r in s.itertuples():
        if r.experiment == "fixed_sets":
            label = labels[r.case]
        elif r.experiment == "threshold":
            label = f"Threshold path, $c={r.case[2:]}$"
        else:
            label = "Stored row ARX(2,1), seed 45, draw 25"
        rows.append([label, f"{r.median_total_shape:.1f}", f"{1e3 * r.exact:.2f}", f"{1e3 * r.stabilized:.2f}"])
    return table(["Input", "Med. total shape", "Exact (ms)", "Stabilized (ms)"], rows), s


def search_time_table():
    """CPU hours of the full random searches under each density (search_cpu_time.py)."""
    path = OUTPUT_DIR / "search_cpu_time.csv"
    if not path.exists():
        return None, None
    d = pd.read_csv(path)
    ex = d[d.density == "exact"]
    if ex.empty or (ex.jobs_accounted < 10).any() or (ex.failed_or_nonzero_exit > 0).any() or len(ex) != len(d) // 2:
        return None, None
    cpu = d.set_index(["folder", "frequency", "density"]).cpu_hours
    rows, ratios = [], []
    for folder, label in d.drop_duplicates("folder")[["folder", "specification"]].itertuples(index=False):
        row = [label]
        for frequency in ("quarterly", "monthly"):
            st, xt = cpu[(folder, frequency, "stabilized")], cpu[(folder, frequency, "exact")]
            ratios.append(xt / st)
            row += [f"{st:,.0f}", f"{xt:,.0f}", f"{xt / st:.1f}"]
        rows.append(row)
    tot = {f: (d[(d.frequency == f) & (d.density == "stabilized")].cpu_hours.sum(),
               d[(d.frequency == f) & (d.density == "exact")].cpu_hours.sum()) for f in ("quarterly", "monthly")}
    rows.append(["**All**"] + [x for f in ("quarterly", "monthly")
                               for x in (f"{tot[f][0]:,.0f}", f"{tot[f][1]:,.0f}", f"{tot[f][1] / tot[f][0]:.1f}")])
    t = table(["Specification", "Quarterly: stabilized", "Quarterly: exact", "Ratio",
               "Monthly: stabilized", "Monthly: exact", "Ratio"], rows)
    stab_all = sum(v[0] for v in tot.values())
    exact_all = sum(v[1] for v in tot.values())
    return t, dict(stab=stab_all, exact=exact_all, ratio=exact_all / stab_all, rmin=min(ratios), rmax=max(ratios))


def _selection_frame(density, frequency):
    folder = "results" + ("" if frequency == "quarterly" else "_monthly")
    path = SELECTION_DIRS[density] / folder / "all_combinations.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    frame["mean_type"] = frame["mean_type"].map(lambda m: MEAN_DISPLAY.get(m, m))
    return frame


def _selected(density, frequency):
    folder = "results" + ("" if frequency == "quarterly" else "_monthly")
    return pd.read_csv(SELECTION_DIRS[density] / folder / "selected_models_with_se.csv")


def picks(table_df, nobs):
    out = {}
    for crit in ("AIC", "BIC"):  # every mean process, Zero and SPF forecast included, is a candidate
        r = table_df.loc[table_df[crit].idxmin()]
        out[crit] = (r.specification, r.mean_type)
    return out


def estimation_section():
    """Paired comparison of the stabilized- and exact-density searches (None until both exist)."""
    resc = pd.read_csv(OUTPUT_DIR / "rescored_reported_models.csv")
    resc = resc[resc.rank_stored == 0].copy()
    resc["mean_label"] = resc.mean_type.map(MEAN_DISPLAY).fillna(resc.mean_type)
    blocks = []
    stats = {}
    for frequency in ("quarterly", "monthly"):
        stab = _selection_frame("stabilized", frequency)
        exact = _selection_frame("exact", frequency)
        if exact is None:
            return None, None
        nobs = int(resc.loc[resc.frequency == frequency, "nobs"].iloc[0])
        m = stab.merge(exact, on=["specification", "mean_type"], suffixes=("_stab", "_exact"), validate="one_to_one")
        r = resc[resc.frequency == frequency][["specification", "mean_label", "loglik_exact", "seed", "draw"]]
        m = m.merge(r.rename(columns={"mean_label": "mean_type", "loglik_exact": "stab_under_exact",
                                      "seed": "seed_r", "draw": "draw_r"}),
                    on=["specification", "mean_type"], how="left", validate="one_to_one")
        if not ((m.seed_r == m.seed_stab) & (m.draw_r == m.draw_stab)).all():
            raise ValueError(f"{frequency}: rescored rows are not the stabilized search's selected estimates")
        m["gain"] = m.loglik_exact - m.stab_under_exact
        m["spec_order"] = m.specification.map({s: i for i, s in enumerate(SPEC_ORDER)})
        m["mean_order"] = m.mean_type.map({s: i for i, s in enumerate(REPORT_MEANS)})
        m = m.sort_values(["spec_order", "mean_order"])
        rows = [[r.specification, r.mean_type, f4(r.loglik_stab), f4(r.stab_under_exact), f4(r.loglik_exact),
                 f4(r.gain), "same" if (r.seed_stab, r.draw_stab) == (r.seed_exact, r.draw_exact) else
                 f"{int(r.seed_exact)}/{int(r.draw_exact)}"] for r in m.itertuples()]
        t = table(["Specification", "Mean", "Stabilized search, stabilized density",
                   "Same estimate, exact density", "Exact search", "Gain", "Exact-search seed/draw"], rows,
                  ["---", "---", "---:", "---:", "---:", "---:", "---:"])
        p_stab = picks(stab, nobs)
        p_exact = picks(exact, nobs)
        # Better of the two estimates of every pair under the exact likelihood: the stabilized estimate
        # passes the same density-free admissibility checks and the variance band, so it is admissible too.
        better = m[["specification", "mean_type", "k_exact", "loglik_exact", "stab_under_exact"]].copy()
        better["loglik"] = better[["loglik_exact", "stab_under_exact"]].max(axis=1)
        better["AIC"] = 2 * better.k_exact - 2 * better.loglik
        better["BIC"] = better.k_exact * np.log(nobs) - 2 * better.loglik
        p_better = picks(better.reset_index(drop=True), nobs)
        srows = [[crit, f"{p_stab[crit][0]}, {p_stab[crit][1]}",
                  f"{p_exact[crit][0]}, {p_exact[crit][1]}"] for crit in p_stab]
        st = table(["Criterion", "Stabilized density", "Exact density"], srows,
                   ["---", "---", "---"])
        stats[frequency] = dict(
            pairs=len(m), gain_max=float(m.gain.max()), gain_min=float(m.gain.min()),
            n_gain_pos=int((m.gain > 1e-3).sum()), n_gain_neg=int((m.gain < -1e-3).sum()),
            n_same_draw=int(((m.seed_stab == m.seed_exact) & (m.draw_stab == m.draw_exact)).sum()),
            shift_max=float((m.stab_under_exact - m.loglik_stab).abs().max()),
            n_shift=int(((m.stab_under_exact - m.loglik_stab).abs() > 1e-3).sum()),
            changed=[k for k in p_stab if p_stab[k] != p_exact[k]],
            changed_better=[k for k in p_exact if p_better[k] != p_exact[k]],
            short=m[m.gain < -1e-3][["specification", "mean_type"]].to_dict("records"),
            worst=m.loc[m.gain.idxmin()][["specification", "mean_type", "gain"]].to_dict(),
            best=m.loc[m.gain.idxmax()][["specification", "mean_type", "gain"]].to_dict())
        blocks.append((frequency, nobs, t, st))
    return blocks, stats


def shortfall_note(s):
    """Why an exact search can end below the stabilized estimate, and whether it matters for selection."""
    egarch = sum(r["specification"] == "BEGE-EGARCH" for r in s["short"])
    text = (" Where it falls short, the stabilized estimate is itself an admissible point of the exact likelihood "
            "with the higher value, so the shortfall comes from the search: from the same starting points the "
            "optimizer follows a different path when the density differs")
    if egarch:
        text += (f", and in the BEGE-EGARCH search ({egarch} of these pairs) the band penalty also rejects "
                 "some trial points")
    text += ". Taking the better of the two estimates for every pair "
    if s["changed_better"]:
        text += "changes the " + " and ".join(s["changed_better"]) + " selection."
    else:
        text += "leaves every selection below unchanged."
    return text


def main():
    points = pd.read_csv(OUTPUT_DIR / "fixed_density_points.csv", float_precision="round_trip")
    summ = json.loads((OUTPUT_DIR / "fixed_density_summary.json").read_text())
    cmp_ = json.loads((OUTPUT_DIR / "fixed_vs_package.json").read_text())
    chg = pd.read_csv(OUTPUT_DIR / "fixed_vs_package.csv", float_precision="round_trip")
    chg = chg[np.isfinite(chg.package)]
    asym = chg[chg.route.fillna("") == "hyperu.asymptotic"]
    quad_only = chg[chg.route.fillna("").str.startswith("hyperu.terminal_integral")]
    large = json.loads((OUTPUT_DIR / "large_shape_check.json").read_text())
    t_large = large_shape_table(large)
    big_bands = {(b["lower"], b["upper"]): b for b in large["bands"]}
    first = json.loads((OUTPUT_DIR / "egarch_first_exact_search.json").read_text())
    t_fixed, t_thr, t_gig, acc = accuracy_tables(points)
    t_rand, rnd = random_tests_table(points, summ)
    t_speed, speed = speed_table()
    t_search, search = search_time_table()
    blocks, est = estimation_section()
    thr_speed = speed[speed.experiment != "fixed_sets"]
    slow = thr_speed[thr_speed.stabilized > 0.1]
    fast = thr_speed[thr_speed.stabilized <= 0.1]
    fs = speed[speed.experiment == "fixed_sets"]

    L = [PREAMBLE, "# BEGE Density Evaluation", ""]
    L += ["The BEGE (Bad Environment–Good Environment) shock is the difference of two centered gamma variables,",
          "$$", "u_t = \\sigma_p\\bigl(\\Gamma(p_t,1) - p_t\\bigr) - \\sigma_n\\bigl(\\Gamma(n_t,1) - n_t\\bigr),", "$$",
          "where the shapes $p_t$ and $n_t$ follow the recursions of the BEGE specification and $\\sigma_p$, "
          "$\\sigma_n$ are fixed scales. Its density enters the log likelihood at every observation. Every BEGE "
          "likelihood, collection check, and standard error of the BEGE results uses the **exact density**: the "
          "closed-form expression below, evaluated with a certified algorithm for the confluent hypergeometric "
          "function, and at shapes of $10^5$ or more the convolution integral that the closed form solves. "
          "The BEGE results reported until December 2026 used a **stabilized** density that replaces the closed form by a "
          "saddlepoint or Gaussian approximation at large shapes. This note documents the exact evaluator, "
          "tests its accuracy and speed against a 40-digit reference and against the stabilized density, and "
          "compares the BEGE estimates obtained with the two densities.", ""]
    L += ["## Summary", ""]
    summary = [
        f"- **Accuracy.** The exact density agrees with the 40-digit reference to {sci(summ['report_max_err'])} "
        f"per observation at all {summ['report_points']:,} evaluations of the earlier density tests and to "
        f"{sci(summ['stress_max_err'])} at {summ['stress_points']:,} random points. The stabilized density is off "
        f"by up to {sci(rnd['stress_stab_max'])} per observation at the random points and by "
        f"{sci(acc['thr_stab_min'])} to {sci(acc['thr_stab_max'])} in the log likelihood along the threshold "
        "path, because its saddlepoint and Gaussian substitutes are approximations.",
        f"- **Robustness.** The exact density is finite at all {rnd['ext_points']:,} points of a scan with shapes "
        f"up to $10^{{10}}$ and at all {large['large_points']:,} points of a test with shapes up to $10^{{22}}$. Below a "
        f"shape of $10^5$ its error is the rounding error of the closed form (at most {sci(rnd['ext_small_max'])} in "
        "the scan); at larger shapes, where that rounding error grows without bound, it integrates the gamma "
        f"convolution in centred coordinates and stays within {sci(large['above_threshold_max_err_production'])} "
        "of a 60-digit reference (see Large Shapes).",
        f"- **Speed.** One 215-observation log likelihood takes {1e3 * fs.exact.min():.1f}–{1e3 * fs.exact.max():.1f} ms "
        f"with the exact density at the fixed parameter sets (stabilized: {1e3 * fs.stabilized.min():.1f}–"
        f"{1e3 * fs.stabilized.max():.1f} ms) and {1e3 * thr_speed.exact.min():.1f}–{1e3 * thr_speed.exact.max():.1f} ms "
        f"at large shapes, where the stabilized density takes {1e3 * slow.stabilized.min():,.0f}–"
        f"{1e3 * slow.stabilized.max():,.0f} ms when it calls high-precision arithmetic and "
        f"{1e3 * fast.stabilized.min():.1f}–{1e3 * fast.stabilized.max():.1f} ms when it uses its saddlepoint and "
        "Gaussian formulas.",
    ]
    if est is not None:
        q, mo = est["quarterly"], est["monthly"]
        changed = sum(len(est[f]["changed"]) for f in est)
        summary.append(
            f"- **Estimates.** Both searches use the same 10,000 starting points per pair. Across the "
            f"{q['pairs'] + mo['pairs']} specification and mean pairs, the exact search's best log likelihood exceeds "
            f"the exact density at the stabilized search's estimate by up to {max(q['gain_max'], mo['gain_max']):.4f}. "
            + ("The AIC and BIC selections are the same under both densities." if changed == 0 else
               f"{changed} of the 4 AIC and BIC selections change (see Effect on the Estimates)."))
    L += summary + [""]

    L += ["## Closed Form", "",
          "Write $d = u + p\\sigma_p - n\\sigma_n$ and $\\lambda = 1/\\sigma_p + 1/\\sigma_n$. Convolving the two "
          "gamma densities gives, for $d \\ge 0$,",
          "$$",
          "f(u) = \\frac{d^{\\,p+n-1}\\, e^{-d/\\sigma_p}\\; U(n,\\, p+n,\\, \\lambda d)}{\\Gamma(p)\\, \\sigma_p^{p}\\, \\sigma_n^{n}},",
          "$$",
          "and, for $d<0$, the same expression with $(p,\\sigma_p)$ and $(n,\\sigma_n)$ exchanged and $|d|$ in place "
          "of $d$. Here $U(a,b,z)$ is the confluent hypergeometric function of the second kind (Tricomi's "
          "function), which for $a, z>0$ has the integral representation",
          "$$",
          "\\Gamma(a)\\,U(a,b,z) = \\int_0^\\infty e^{-zt}\\, t^{a-1} (1+t)^{b-a-1}\\, dt.",
          "$$",
          "The log density is computed in logarithms throughout. At large shapes, $\\ln U$ and $\\ln\\Gamma(p)$ "
          "are large and of opposite sign, so a general-purpose evaluation of $U$ loses accuracy or fails; this "
          "is the failure the stabilized density was designed to avoid, and the reason the earlier closed form "
          "returned impossible values (see the threshold experiment below).", ""]

    L += ["## Evaluation of the Hypergeometric Function", "",
          "The evaluator computes $\\ln U(a,b,z)$ by the first applicable route below and accepts a value only "
          "if it passes that route's check; a value that fails is passed on to the next route. No "
          "approximation of the density itself is used.", "",
          "1. **Power series** when $a,b<0.5$ and $z<1$.",
          "2. **Uniform large-parameter expansion** when $z \\ge 80$. It is accepted when the first omitted term is "
          "below $10^{-11}$ and the computed values satisfy the contiguous relation "
          "$a\\,U(a+1,b,z) + U(a,b-1,z) = U(a,b,z)$ to within rounding.",
          "3. **Temme's method with Miller's backward recurrence**, normalized by a Wronskian identity, when the "
          "number of recurrence steps is at most 8,192.",
          "4. **Quadrature** of the integral above in $s = \\ln t$, scaled by its value at the saddle point, for "
          "the remaining cases and near $a,b\\to 0$ or $b\\approx a$.", "",
          "This is the coauthor's evaluator (package `bege_current`). Three safeguards were added for this "
          "project, because the tests below found that the package returned NaN at 12 of 3,000 random points "
          "with total shapes of 1,291 or more and, at two points with shapes in the hundreds of millions, a "
          "finite value that was wrong by 108 and 63 in log density, and the quadrature was made faster:", "",
          "- the check of the expansion allows for the rounding error of $\\ln U$, "
          "$\\max(5\\times10^{-13},\\, 8\\epsilon\\,|\\ln U|)$ with machine precision $\\epsilon$, instead of a "
          "fixed $5\\times10^{-13}$ that cannot be met once $|\\ln U|$ is in the thousands;",
          "- a quadrature peak narrower than 0.02 in $s$ is integrated on windows scaled to its curvature, and "
          "every quadrature result is checked against an exact lower bound (the integrand increases up to the "
          "saddle point and decreases after it);",
          "- a quadrature that fails its error check is repeated on those windows and, as a last resort, in "
          "30-digit arithmetic, instead of returning NaN;",
          "- the quadrature evaluates its integrand in compiled code with the same expressions and the same "
          "adaptive rule, which makes each integral about 20 times faster. This matters for specifications "
          "whose optimizer explores very small shapes, where many observations take the quadrature route.", "",
          f"Everywhere else these changes leave the package's value unchanged to the last bit "
          f"({cmp_['identical']:,} of {cmp_['points']:,} test points, none of which has a shape of $10^5$ or more). "
          f"At {len(asym)} further points the expansion is now accepted and the error falls from "
          f"{sci(float(asym.err_package.max()))} to {sci(float(asym.err_fixed.max()))}"
          + (f"; at {len(quad_only)} points on the quadrature route the values differ by rounding only (at most "
             f"{sci(float((quad_only.fixed - quad_only.package).abs().max()))})" if len(quad_only) else "")
          + ".", ""]

    L += ["## Large Shapes", "",
          "At large shapes the closed form itself, not the evaluation of $U$, limits the accuracy. Its terms "
          "$-d/\\sigma_p$, $(p+n-1)\\ln d$, $\\ln U$ and $\\ln\\Gamma(p)$ are each of size about "
          "$(p+n)\\ln(p+n)$ and cancel to a log density of order one, and $d = u + p\\sigma_p - n\\sigma_n$ "
          "loses the digits of $u$ once $p\\sigma_p$ is large. The double-precision rounding error, about "
          "$\\epsilon\\,(p+n)\\ln(p+n)$, is $10^{-4}$ per observation near shape $10^{10}$ and exceeds the log "
          "density itself beyond about $10^{15}$. The first exact-density search of BEGE-EGARCH, whose log-shape "
          "recursion is capped at $\\ln p_t, \\ln n_t \\le 50$, drove one shape to that cap ($5.2\\times10^{21}$) in "
          f"{100 * first['quarterly']['draws_at_log_shape_cap'] / first['quarterly']['draws']:.0f}% of the quarterly and "
          f"{100 * first['monthly']['draws_at_log_shape_cap'] / first['monthly']['draws']:.0f}% of the monthly draws "
          "(all mean processes searched). There the "
          "closed form returned arbitrary log likelihoods, between "
          f"{sci_power(min(first['quarterly']['min_loglik_of_cap_draws'], first['monthly']['min_loglik_of_cap_draws']))} and "
          f"{sci_power(max(first['quarterly']['max_loglik'], first['monthly']['max_loglik']))}, and the likelihood-best "
          "estimate of every mean process at both frequencies was such a point, with a conditional variance of at "
          f"least {sci_power(min(first['quarterly']['min_path_max_cond_var_of_cap_draws'], first['monthly']['min_path_max_cond_var_of_cap_draws']))} "
          "at some date. That search was discarded (see Effect on the Estimates).", "",
          "When $\\max(p,n)\\ge10^{5}$ the exact density is therefore computed from the convolution itself,",
          "$$", "f(u) = \\frac{1}{\\sigma_n}\\int g_p(p+t)\\, g_n\\!\\left(n + \\frac{\\sigma_p t - u}{\\sigma_n}\\right) dt,", "$$",
          "where $g_k$ is the density of a gamma variable with shape $k$ and unit scale. A gamma density with a "
          "large shape is evaluated in centred coordinates,",
          "$$", "\\ln g_k(k+t) = -\\tfrac12\\ln(2\\pi k) - S(k) + k\\bigl[\\ln(1+w) - w\\bigr] - \\ln(1+w), \\qquad w = t/k,", "$$",
          "with $S(k)$ the remainder of Stirling's series and $\\ln(1+w)-w$ computed without cancellation, so "
          "that every term is of the size of the result. If the other shape is below $10^3$, its density is "
          "evaluated in its own coordinate, measured from the end of its support, and its singular factor "
          "$s^{n-1}$ ($n<1$) is removed by the substitution $v=s^n$, with the integral split at every decade of "
          "$s$ near the end of the support, where a very small $n$ spreads its mass over many decades; otherwise "
          "both densities are centred and "
          "the integration variable is that of the narrower one. The mode of the integrand is located by Newton "
          "steps, and the integral is computed by adaptive quadrature (relative tolerance $10^{-12}$) on nodes "
          "at the mode and at the scales of both densities. The route is exact up to that quadrature error; it "
          "does not use the saddlepoint or Gaussian approximations of the stabilized density.", "",
          "**Accuracy at large shapes.** The reference is the same convolution evaluated in `mpmath` with "
          "$30 + 2\\log_{10}(p+n)$ digits, at least 60, with the variable measured from the end of the support so "
          "that mass next to a singular endpoint is resolved; it uses no closed form and no double-precision "
          f"arithmetic. At 60 random points with shapes between 0.03 and 300 it agrees with the exact density to "
          f"{sci(large['moderate_max_err_exact_vs_reference'])}. The test draws {large['large_points']:,} points "
          "with the larger shape log-uniform on $[10^{5},10^{22}]$ (a quarter on $[10^{4.5},10^{5.5}]$, around the "
          "switch), the other shape below 1 (down to $10^{-6}$), between 1 and $10^3$, or above $10^3$, $\\sigma_p,\\sigma_n$ "
          "log-uniform on $[10^{-5},2]$, and the innovation a standard normal draw times one (60%) or five (40%) "
          "conditional standard deviations. Errors are per observation.", "", t_large, "",
          f"Above the switch the exact density is accurate to {sci(large['above_threshold_max_err_production'])} at "
          f"all {large['above_threshold_points']:,} points; the closed form alone would be off by up to "
          f"{sci(big_bands[(1e8, 1e10)]['max_err_closed_form'])} below shape $10^{{10}}$, "
          f"{sci(big_bands[(1e10, 1e14)]['max_err_closed_form'])} below $10^{{14}}$, and "
          f"{sci(big_bands[(1e14, 1e23)]['max_err_closed_form'])} beyond. Below the switch the two coincide.", ""]

    L += ["## Accuracy", "",
          "The reference is the convolution integral of the two gamma densities, evaluated by tanh-sinh "
          "quadrature in 40-digit arithmetic and split at the integrand's mode and scale points; it uses no "
          "hypergeometric function. The tests use the inputs of the earlier density tests: the ARX(1,1) OLS residuals "
          "for 1969Q2–2022Q4 (215 observations), the five fixed BadGood parameter sets, the variance-preserving "
          "threshold path, and the stored BadGood rows with implausibly large likelihoods. Errors are absolute "
          "errors in the log likelihood (the sum over the 215 observations) unless stated otherwise.", "",
          "**Fixed-shape parameter sets**", "", t_fixed, "",
          "At moderate shapes both densities are accurate; the exact density is closer to the reference by up "
          "to four digits. Numerical integration on a 50,000-point grid is still off in the third decimal.", "",
          "**Threshold experiment.** The variance-preserving rescaling $p_t(c) = c\\,p_t$, $n_t(c)=c\\,n_t$, "
          "$\\sigma_p(c) = \\sigma_p/\\sqrt{c}$, $\\sigma_n(c) = \\sigma_n/\\sqrt{c}$ of the seed 45, draw 25, "
          "ARX(2,1) BadGood path holds the conditional variance fixed while the shapes grow, so the BEGE "
          f"distribution approaches the Gaussian. The path is extended to $c={acc['thr_cmax']:.0f}$ (median total "
          f"shape {acc['thr_shape_max']:,.0f}).", "",
          t_thr, "",
          f"The exact density matches the reference to {sci(acc['thr_exact_max'])} along the whole path and moves "
          "smoothly toward the Gaussian log likelihood. The earlier closed form fails from $c=0.9$, and the "
          "stabilized density, which switches to its saddlepoint and Gaussian approximations as the shapes grow, "
          f"is off by {sci(acc['thr_stab_min'])} to {sci(acc['thr_stab_max'])} once the median total shape exceeds 50.", "",
          "**Stored BadGood rows.** Earlier production runs stored implausibly large log likelihoods for these "
          "BadGood parameter vectors; the table recomputes them on the same residuals.", "",
          t_gig, "",
          f"The exact density reproduces the reference to {sci(acc['gig_exact_max'])}; the stabilized density is "
          f"off by up to {acc['gig_stab_max']:.2f}. The stored values were numerical failures of the earlier "
          "closed form.", "",
          "**Random tests.** The stress test draws 3,000 points with $p,n$ log-uniform on $[10^{-4},10^4]$, "
          "$\\sigma_p,\\sigma_n$ log-uniform on $[10^{-3},2]$, and a standardized residual uniform on $[-5,5]$ (75%) "
          f"or $[-40,40]$ (25%). The extreme scan draws {summ['extreme_points']:,} points with $p,n$ log-uniform on "
          "$[10^{-6},10^{10}]$, $\\sigma_p,\\sigma_n$ log-uniform on the estimation bounds $[10^{-5},2]$, and a "
          "standardized residual uniform on $[-5,5]$ (70%) or $[-60,60]$ (30%). Errors are per observation.", "",
          t_rand, "",
          f"Below a total shape of 40 the stabilized density is accurate (largest error {sci(rnd['small_stab'])}); above "
          f"it, its errors exceed 0.01 at {rnd['stress_stab_gt_001']} of the 3,000 stress points. The exact density "
          f"is finite everywhere. In the extreme scan its error is at most {sci(rnd['ext_small_max'])} below the "
          f"switch at $\\max(p,n)=10^5$, the rounding error of the closed form, and at most "
          f"{sci(rnd['ext_big_max'])} above it, where the convolution route of the Large Shapes section is used.", ""]

    L += ["## Evaluation Speed", "",
          "Median time per 215-observation log likelihood, both densities called through the estimation code in "
          "the same process on one grid node:", "", t_speed, "",
          "At the fixed parameter sets the two densities take about one millisecond. At median total shapes of "
          "78–195 the stabilized density calls 35-digit `mpmath` for many observations and is two orders of "
          "magnitude slower; at 390 and above it uses its cheap saddlepoint and Gaussian formulas and is faster "
          "than the exact density, which still evaluates the closed form.", ""]
    if t_search is not None:
        L += ["CPU hours of the full random searches (10 jobs × 40 draws × 25 starts for every mean process "
              "searched, including the two pure autoregressive means that the report does not show), from the "
              "grid's accounting records of the seed jobs whose output makes up each search:",
              "", t_search, "",
              f"In total the exact-density searches took {search['exact']:,.0f} CPU hours against "
              f"{search['stab']:,.0f} for the stabilized searches ({search['ratio']:.1f} times as much; "
              f"{search['rmin']:.1f} to {search['rmax']:.1f} times by specification and frequency). The comparison "
              "is approximate: the stabilized searches ran in November as a six-mean job and a later Zero-mean "
              "job per seed, the exact searches as one seven-mean job per seed, both on a mix of grid nodes, and "
              "the times include process start-up and compilation. For BEGE-EGARCH the exact-density figures are "
              "those of the reported search; the discarded first search is not included.", ""]

    L += ["## Effect on the Estimates", ""]
    if blocks is None:
        L += ["*Pending: the exact-density searches have not been collected yet.*", ""]
    else:
        L += ["The exact-density searches repeat the stabilized searches, with the same 10 jobs × 40 draws × "
              "25 starts per specification and mean process, the same seeds and therefore the same starting "
              "points, the same bounds, stability restrictions and admissibility checks; apart from BEGE-EGARCH, "
              "only the density differs.", "",
              "**Variance band.** The implied conditional variance $\\sigma_p^2 p_t + \\sigma_n^2 n_t$ must stay "
              "between $10^{-5}$ and $10^{5}$ times the sample variance of the model's residuals at every date. "
              "Every collection checks the band, under both densities, and every BEGE estimator now also imposes "
              "it during estimation, as a penalty. Of the searches compared here, only the exact BEGE-EGARCH "
              "search ran with the penalty. The band binds for no estimate of any stabilized search or of the "
              "other exact searches, so those searches were not repeated. The first exact BEGE-EGARCH search, run "
              "without the band and before the large-shape route existed, ended at the log-shape cap (see Large "
              "Shapes) and was discarded. Because the reported exact BEGE-EGARCH search imposes the band, it "
              "differs from the stabilized BEGE-EGARCH search in this respect as well; none of the stabilized "
              "BEGE-EGARCH estimates violates the band.", "",
              "For each reported specification and mean process, the tables give the best admissible "
              "log likelihood of the stabilized search, the exact density's log likelihood at that same "
              "estimate, and the best admissible log likelihood of the exact search. The gain is the exact "
              "search's value minus the exact density at the stabilized estimate: a positive gain means the "
              "exact search found a better optimum of the exact likelihood. The last column is \"same\" when "
              "the exact search selected the estimate from the same seed and draw.", ""]
        for frequency, nobs, t, st in blocks:
            s = est[frequency]
            L += [f"**{frequency.capitalize()} ({nobs} observations)**", "", t, "",
                  f"Evaluating the stabilized estimates with the exact density moves {s['n_shift']} of {s['pairs']} "
                  f"log likelihoods by more than 0.001 (at most {s['shift_max']:.4f}). The exact search improves "
                  f"on the stabilized estimate by more than 0.001 in {s['n_gain_pos']} pairs (at most "
                  f"{s['gain_max']:.4f}, {s['best']['specification']} with the {s['best']['mean_type']} mean)"
                  + (f" and falls short of it by more than 0.001 in {s['n_gain_neg']} (at most "
                     f"{-s['gain_min']:.4f}, {s['worst']['specification']} with the {s['worst']['mean_type']} mean)"
                     if s['n_gain_neg'] else "")
                  + "." + (shortfall_note(s) if s['n_gain_neg'] else ""), "",
                  f"**Selected models ({frequency})**", "", st, ""]
    TARGET.write_text("\n".join(L).rstrip() + "\n", encoding="utf-8")
    print(f"wrote {TARGET}")


if __name__ == "__main__":
    main()
