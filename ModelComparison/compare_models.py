"""Compare the admissible estimates of all model classes by AIC and BIC at each frequency.

Collects the reported estimates of every model class on the current effective samples:

* OLS mean processes (Gaussian, constant variance), refitted here so that the innovation
  variance is counted as a parameter, as in the other model classes;
* GARCH family: estimates whose `selection_status` is `passed_checks` (fallback estimates
  that failed the admissibility checks are excluded);
* regime switching: estimates that passed all checks and final-solution verification;
* BEGE: for each specification and each mean process, the best estimate that converged and
  passed the collection checks (`selection_eligible`).

Writes `model_ranking_<frequency>.csv` (every admissible estimate, all estimated means and
BEGE specifications, with `mean` and `in_report` columns) and `model_comparison.md`, the
Model Comparison section of the PDF report. The section covers the report scope only: the
four report means (SPF forecast, ARX(1,1), ARX(2,1), ARX(2,2); Zero and the pure
autoregressions are estimated but not reported) and the eight reported BEGE specifications.
Every comparison is made for two candidate sets: all report means, and the report means
without the SPF forecast mean (advisor request of 2026-11-25, restored by the user on
2026-12-22). The abstract in `README.md` states the quarterly winners; recheck it with this
script whenever collected results change.
Run: python ModelComparison/compare_models.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "MeanProcess"))
from mean_process_ols import MODELS as OLS_MODELS  # noqa: E402

TYPST_PREAMBLE = "```{raw:typst}\n#set page(margin: auto)\n```"
TOP_N = 5
LLF_HIT_TOL = 1e-3  # a start reaches the reported optimum if its log likelihood is within this tolerance
FREQUENCIES = {"quarterly": ("Quarterly", ""), "monthly": ("Monthly", "_monthly")}
BEGE_SPECS = {
    "Constant_BEGE": "Constant BEGE",
    "Symmetric_BEGE": "Symmetric BEGE",
    "BadGood_BEGE": "BadGood BEGE",
    "InflationDeflation_BEGE": "Inflation/Deflation BEGE",
    "ConstantP_BEGE": "Constant-p Full BEGE",
    "ConstantN_BEGE": "Constant-n Full BEGE",
    "Full_BEGE": "Full BEGE",
    "SymmetricP_BEGE": "Symmetric-p/full-n BEGE",
    "PositiveOnlyP_BEGE": "Positive-only-p/full-n BEGE",
    "BEGE_EGARCH": "BEGE-EGARCH",
}
CLASS_ORDER = ["OLS", "GARCH family", "Regime switching", "BEGE"]
# Report scope (user decision 2026-12-22): four mean processes and eight BEGE specifications.
REPORT_MEANS = ("SPF forecast", "ARX(1,1)", "ARX(2,1)", "ARX(2,2)")
SPF_FORECAST = "SPF forecast"
UNREPORTED_BEGE = {"Symmetric-p/full-n BEGE", "Positive-only-p/full-n BEGE"}
CANDIDATE_SETS = (("All mean processes", REPORT_MEANS),
                  ("Without SPF forecast", tuple(m for m in REPORT_MEANS if m != SPF_FORECAST)))
# Reader-facing mean labels (user decision 2026-12-22): the saved GARCH and regime-switching
# results call the mean SPF_t "Constant"; it is reported as "SPF forecast".
MEAN_DISPLAY = {"Constant": "SPF forecast"}


def _true(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "y", "1"})


def _period_label(p: pd.Period) -> str:
    return f"{p.year}Q{p.quarter}" if p.freqstr.startswith("Q") else f"{p.year}M{p.month}"


def _criteria(llf: float, k: int, nobs: int) -> dict:
    return {"llf": llf, "k": k, "aic": 2 * k - 2 * llf, "bic": k * np.log(nobs) - 2 * llf}


def ols_rows(df: pd.DataFrame) -> list[dict]:
    """Gaussian OLS likelihoods; k counts the regression coefficients and the innovation variance."""
    nobs = len(df)
    rows = []
    # Means without coefficients: Zero (residual = inflation) and the SPF forecast mean.
    for label, resid in (("Zero", df["Inflation"].to_numpy()), ("SPF forecast", (df["Inflation"] - df["SPF"]).to_numpy())):
        llf = -0.5 * nobs * (np.log(2 * np.pi) + np.log(np.mean(resid**2)) + 1)
        rows.append(dict(cls="OLS", model=f"{label}, Gaussian", mean=label, **_criteria(llf, 1, nobs)))
    for label, (cols, _) in OLS_MODELS.items():
        fit = sm.OLS(df["Inflation"], sm.add_constant(df[cols])).fit()
        rows.append(dict(cls="OLS", model=f"{label}, Gaussian", mean=label,
                         **_criteria(fit.llf, len(cols) + 2, nobs)))
    return rows


def garch_rows(suffix: str, nobs: int) -> list[dict]:
    g = pd.read_csv(ROOT / f"GARCH/results_garch_distributions{suffix}/garch_family_estimation_summary.csv")
    if (g["nobs"] != nobs).any():
        raise ValueError("GARCH estimates use a different effective sample.")
    g = g[g["selection_status"] == "passed_checks"]
    return [
        dict(cls="GARCH family", model=f"{r.vol_spec}, {MEAN_DISPLAY.get(r.mean_label, r.mean_label)}, {r.distribution_label}",
             mean=MEAN_DISPLAY.get(r.mean_label, r.mean_label), llf=r.loglikelihood, k=int(r.num_parameters), aic=r.aic, bic=r.bic,
             hits=int(r.best_loglik_hits), starts=int(r.n_starts_requested))
        for r in g.itertuples()
    ]


def _switching_text(r) -> str:
    if r.switching_ar == "Y" and r.switching_spf == "Y":
        return "switching AR, SPF, and variance"
    if r.switching_ar == "Y":
        return "switching AR and variance"
    return "switching variance"


def regime_switching_rows(suffix: str, nobs: int) -> list[dict]:
    out_dir = ROOT / f"RegimeSwitching/results{suffix}"
    res = pd.read_csv(out_dir / "regime_switching_results.csv")
    if (res["nobs"] != nobs).any():
        raise ValueError("Regime-switching estimates use a different effective sample.")
    res = res[_true(res["checks_passed"]) & (res["error_distribution"] == "Normal")]
    attempts = pd.read_csv(out_dir / "regime_switching_attempts.csv.gz")
    attempts = attempts[_true(attempts["checks_passed"])]
    rows = []
    for r in res.itertuples():
        valid = attempts.loc[attempts["model_label"] == r.model_label, "llf"]
        hits = int((valid >= r.llf - LLF_HIT_TOL).sum())
        k = int(round((r.aic + 2 * r.llf) / 2))
        mean = MEAN_DISPLAY.get(r.mean_process, r.mean_process)
        rows.append(dict(cls="Regime switching", model=f"{mean}, K={r.k_regimes}, {_switching_text(r)}",
                         mean=mean, llf=r.llf, k=k, aic=r.aic, bic=r.bic, hits=hits, starts=len(valid)))
    return rows


def bege_rows(suffix: str) -> list[dict]:
    rows = []
    for folder, title in BEGE_SPECS.items():
        path = ROOT / f"BEGE_GARCH/{folder}/results{suffix}/selection_diagnostics.csv"
        if folder in {"SymmetricP_BEGE", "PositiveOnlyP_BEGE"} and not path.exists():
            print(f"Pending restricted search; not ranked yet: {path}")
            continue
        d = pd.read_csv(path)
        ok = d[_true(d["success"]) & _true(d["selection_eligible"])]
        for mean, grp in ok.groupby("mean_type"):
            r = grp.sort_values("loglik", ascending=False).iloc[0]
            k = int(round((r.AIC + 2 * r.loglik) / 2))
            mean = {"constant": "SPF forecast", "zero": "Zero"}.get(str(mean).lower(), mean)
            rows.append(dict(cls="BEGE", model=f"{title}, {mean}", mean=mean, spec=title,
                             llf=r.loglik, k=k, aic=r.AIC, bic=r.BIC))
    return rows


def ranking(frequency: str) -> tuple[pd.DataFrame, int, str]:
    name, suffix = FREQUENCIES[frequency]
    df = pd.read_pickle(ROOT / f"DataSummary/Aggregate_CPI_inflation_{name}.pkl")
    nobs = len(df)
    sample = f"{_period_label(df.index[0])}--{_period_label(df.index[-1])}"
    table = pd.DataFrame(ols_rows(df) + garch_rows(suffix, nobs) + regime_switching_rows(suffix, nobs) + bege_rows(suffix))
    implied_k = (table["aic"] + 2 * table["llf"]) / 2
    if not np.allclose(implied_k, table["k"], atol=1e-6):
        raise ValueError("AIC is inconsistent with the log likelihood and parameter count.")
    table["in_report"] = table["mean"].isin(REPORT_MEANS) & ~table.get("spec", pd.Series(index=table.index)).isin(UNREPORTED_BEGE)
    table["aic_rank"] = table["aic"].rank(method="min").astype(int)
    table["bic_rank"] = table["bic"].rank(method="min").astype(int)
    return table.sort_values(["aic", "bic"]).reset_index(drop=True), nobs, sample


def _fmt(x: float) -> str:
    return f"{x:.4f}"


def _red(text: str) -> str:
    return f'<span style="color:red">{text}</span>'


def _pool(report: pd.DataFrame, means: tuple[str, ...]) -> pd.DataFrame:
    return report[report["mean"].isin(means)]


def _selection_table(report: pd.DataFrame) -> tuple[str, dict]:
    """Overall winner by each criterion for each candidate set."""
    lines = ["| Criterion | Candidate means | Selected model | Class | $k$ | LogLik | AIC | BIC |",
             "|---|---|---|---|---:|---:|---:|---:|"]
    picks = {}
    for criterion in ("aic", "bic"):
        for label, means in CANDIDATE_SETS:
            r = _pool(report, means).sort_values([criterion, "aic" if criterion == "bic" else "bic"]).iloc[0]
            picks[(criterion, label)] = r
            lines.append(f"| {criterion.upper()} | {label} | {r.model} | {r.cls} | {r.k} | {_fmt(r.llf)} | "
                         f"{_fmt(r.aic)} | {_fmt(r.bic)} |")
    return "\n".join(lines), picks


def _class_table(report: pd.DataFrame, criterion: str) -> tuple[str, pd.DataFrame]:
    """Best estimate of each class by `criterion`, over all report means and without SPF forecast."""
    (label_a, means_a), (label_b, means_b) = CANDIDATE_SETS
    name = criterion.upper()
    lines = [f"| Class | {label_a} | {name} | {label_b} | {name} |", "|---|---|---:|---|---:|"]
    best_a = {c: _pool(report[report["cls"] == c], means_a).sort_values(criterion).iloc[0] for c in CLASS_ORDER}
    best_b = {c: _pool(report[report["cls"] == c], means_b).sort_values(criterion).iloc[0] for c in CLASS_ORDER}
    min_a = min(r[criterion] for r in best_a.values())
    min_b = min(r[criterion] for r in best_b.values())
    for c in CLASS_ORDER:
        a, b = best_a[c], best_b[c]
        va = _red(_fmt(a[criterion])) if np.isclose(a[criterion], min_a) else _fmt(a[criterion])
        vb = _red(_fmt(b[criterion])) if np.isclose(b[criterion], min_b) else _fmt(b[criterion])
        model_b = "same" if a.model == b.model else b.model
        lines.append(f"| {c} | {a.model} | {va} | {model_b} | {vb} |")
    listed = pd.DataFrame(list(best_a.values()) + list(best_b.values()))
    return "\n".join(lines), listed


def _change_sentences(picks: dict) -> str:
    (label_a, _), (label_b, _) = CANDIDATE_SETS
    out = []
    for criterion in ("aic", "bic"):
        a, b = picks[(criterion, label_a)], picks[(criterion, label_b)]
        name = criterion.upper()
        if a.model == b.model and a.cls == b.cls:
            out.append(f"{name} selects {a.model} ({a.cls}), with or without the SPF forecast mean.")
        else:
            out.append(f"{name} selects {a.model} ({a.cls}) over all mean processes and {b.model} "
                       f"({b.cls}) without the SPF forecast mean; the {name} difference between the two "
                       f"is {_fmt(b[criterion] - a[criterion])}.")
    return " ".join(out)


def _search_note(listed: pd.DataFrame) -> str:
    """How often the search reached the listed regime-switching optima, with GARCH for reference."""
    listed = listed.drop_duplicates("model")
    rs = listed[listed["cls"] == "Regime switching"]
    garch = listed[listed["cls"] == "GARCH family"]
    if rs.empty:
        return ""
    items = "; ".join(f"{r.model}: {int(r.hits):,} of {int(r.starts):,} valid starts" for r in rs.itertuples())
    note = ("Starts that reached the listed regime-switching optima, with a log likelihood within "
            f"$10^{{-3}}$ of the optimum: {items}.")
    if not garch.empty:
        note += (f" For reference, the listed GARCH-family optima were reached by {int(garch['hits'].min()):,} "
                 f"to {int(garch['hits'].max()):,} of {int(garch['starts'].max()):,} starts.")
    return note


def section(frequency: str, table: pd.DataFrame, nobs: int, sample: str) -> str:
    report = table[table["in_report"]].copy()
    counts = ", ".join(f"{(report['cls'] == c).sum()} {c}" for c in CLASS_ORDER)
    n_spf = int((report["mean"] == SPF_FORECAST).sum())
    title = FREQUENCIES[frequency][0]
    selection, picks = _selection_table(report)
    aic_table, aic_listed = _class_table(report, "aic")
    bic_table, bic_listed = _class_table(report, "bic")
    parts = [
        f"## {title} Comparison",
        f"The {frequency} comparison uses the effective sample {sample} ($N={nobs}$) and covers "
        f"{len(report)} admissible estimates ({counts}); {n_spf} of them use the SPF forecast mean. "
        + _change_sentences(picks),
        f"**Selected models, with and without the SPF forecast mean ({frequency})**", selection,
        f"**Best model of each class by AIC ({frequency})**", aic_table,
        f"**Best model of each class by BIC ({frequency})**", bic_table,
        "In the class tables, \"same\" means that excluding the SPF forecast mean leaves the class "
        "winner unchanged, and the lowest value in each column is shown in red.",
    ]
    note = _search_note(pd.concat([aic_listed, bic_listed]))
    if note:
        parts.append(note)
    return "\n\n".join(parts)


def main() -> None:
    sections = []
    for frequency in FREQUENCIES:
        table, nobs, sample = ranking(frequency)
        table.to_csv(HERE / f"model_ranking_{frequency}.csv", index=False)
        sections.append(section(frequency, table, nobs, sample))
    intro = (
        "# Model Comparison\n\n"
        "This section compares the admissible estimates of all model classes at each frequency. All "
        "models at a given frequency use the same effective sample and the residual definition "
        "$u_t=\\pi_t-\\hat{\\pi}_t$, so their log likelihoods are comparable. Each information "
        "criterion counts every estimated parameter $k$, including variance, distribution, and "
        "transition parameters: $\\mathrm{AIC}=2k-2\\,\\mathrm{LogLik}$ and "
        "$\\mathrm{BIC}=k\\ln N-2\\,\\mathrm{LogLik}$; lower values are better. OLS denotes the "
        "mean processes with constant Gaussian innovations. Only estimates that pass the "
        "admissibility checks of their class enter the comparison; for BEGE, the best admissible "
        "estimate of each specification and mean process enters.\n\n"
        "Every comparison is made for two sets of candidate mean processes: all mean processes "
        "(SPF forecast, ARX(1,1), ARX(2,1), and ARX(2,2)), and the three ARX mean processes without "
        "the SPF forecast mean. The SPF forecast mean takes the professional forecast as the "
        "conditional mean and has no estimated mean coefficients. The OLS regressions reject it and "
        "its residuals remain autocorrelated, but its small parameter count can favor it under BIC.\n\n"
        "The Gaussian regime-switching likelihood is unbounded because no variance floor is "
        "imposed, so the regime-switching estimates are verified local maxima rather than global "
        "maxima. The number of starts that reached each listed regime-switching optimum indicates "
        "how reliably the search finds it."
    )
    text = TYPST_PREAMBLE + "\n\n" + intro + "\n\n" + "\n\n".join(sections) + "\n"
    (HERE / "model_comparison.md").write_text(text, encoding="utf-8")
    print(f"Wrote {HERE / 'model_comparison.md'} and model_ranking_<frequency>.csv")


if __name__ == "__main__":
    main()
