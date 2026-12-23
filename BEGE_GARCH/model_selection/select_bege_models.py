"""Select BEGE models by AIC and BIC across specifications and mean processes.

The per-specification collectors (`<Spec>/collect_*_results.py`) report, for each BEGE
specification, the likelihood-best estimate across mean processes. Because the richer
means nest the simpler ones, that rule favours the richest mean. This script instead
compares every (specification, mean process) pair by information criteria:

* for each pair, it takes the best admissible estimate of the 10,000-start search (the
  highest log likelihood among saved results that converged and passed the collection
  checks, `selection_eligible`);
* it tabulates LogLik, the parameter count k, AIC and BIC for all pairs;
* it selects the AIC- and BIC-best pair for two candidate sets of means: all report means,
  and the report means without the SPF forecast mean, which the OLS regressions reject
  (advisor request of 2026-11-25, restored by the user on 2026-12-22);
* it computes standard errors only for the selected estimates and reports their
  parameters, equations and path quantiles.

Scope. The comparison covers the eight specifications printed in the report (the five
canonical specifications plus Constant-p Full, Constant-n Full and BEGE-EGARCH) and the
four mean processes of the report: SPF forecast (the conditional mean is SPF_t; internal
key `constant`; named "Constant" until 2026-12-22), ARX(1,1), ARX(2,1), ARX(2,2).
all_combinations.csv also keeps the Zero mean (no conditional mean, added 2026-11-29),
which was dropped from the report on 2026-12-22. The pure autoregressions ARX(1,0) and
ARX(2,0) were archived from the report on 2026-11-14, and the Symmetric-p/full-n and
Positive-only-p/full-n extensions were withdrawn from it on 2026-11-15; their saved
searches are unchanged and are not ranked here.

Run (project environment): python BEGE_GARCH/model_selection/select_bege_models.py [--frequency quarterly|monthly]
Writes BEGE_GARCH/model_selection/README.md (quarterly) or README_monthly.md (monthly), and
results/ or results_monthly/ with all_combinations.csv and selected_models_with_se.csv.

Density. The default, ``--density exact`` (user decision 2026-12-21), ranks the searches
run with the exact density of BEGE_Density/BEGE_density_exact.py, reading each
specification's results/ or results_monthly/ and computing the standard errors with the same
density. ``--density stabilized`` (or BEGE_DENSITY=stabilized) ranks a search run with the
earlier stabilized density instead: it reads results_stabilized/ or
results_stabilized_monthly/ and writes README_stabilized.md or README_stabilized_monthly.md
and results_stabilized/ or results_stabilized_monthly/ here.
"""

from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BEGE_DIR = HERE.parent
ROOT = BEGE_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from BEGE_GARCH import bege_batch as bb  # noqa: E402

OUT_DIR = HERE
# folder -> (report title, collector model family); "constant" uses its own collector.
SPECS = {
    "Constant_BEGE": ("Constant BEGE", "constant"),
    "Symmetric_BEGE": ("Symmetric BEGE", "symmetric"),
    "BadGood_BEGE": ("BadGood BEGE", "badgood"),
    "InflationDeflation_BEGE": ("Inflation/Deflation BEGE", "id"),
    "ConstantP_BEGE": ("Constant-p Full BEGE", "constant_p"),
    "ConstantN_BEGE": ("Constant-n Full BEGE", "constant_n"),
    "Full_BEGE": ("Full BEGE", "full"),
    "BEGE_EGARCH": ("BEGE-EGARCH", "full_egarch"),
}
# Means tabulated in all_combinations.csv. The report menu (user decision 2026-12-22) drops
# Zero, whose estimates stay in that CSV, and every selection is made over two candidate sets:
# the report means, and the report means without the SPF forecast mean (internal key
# "constant"), which the OLS regressions reject (advisor request of 2026-11-25, restored by
# the user on 2026-12-22).
TABULATED_MEANS = ["zero", "constant", "ARX(1,1)", "ARX(2,1)", "ARX(2,2)"]
REPORT_MEANS = ["constant", "ARX(1,1)", "ARX(2,1)", "ARX(2,2)"]
SPF_FORECAST = "constant"
assert len(REPORT_MEANS) == 4, "the README text below says four mean processes"
CANDIDATE_SETS = (("All mean processes", tuple(REPORT_MEANS)),
                  ("Without SPF forecast", tuple(m for m in REPORT_MEANS if m != SPF_FORECAST)))
CHECK_COLUMNS = ["selection_bounds_ok", "selection_constraints_ok", "selection_mean_stationary",
                 "selection_variance_band_ok"]  # band column: collections made after 2026-12-21 only
CRITERIA = (("AIC", "AIC"), ("BIC", "BIC"))
PREAMBLE = "```{raw:typst}\n#set page(margin: auto)\n```\n"
DENSITIES = ("stabilized", "exact")
DENSITY = "exact"  # set by run(); selects the folders read and written


def density_tag() -> str:
    return "" if DENSITY == "exact" else f"_{DENSITY}"


def results_folder(frequency: str) -> str:
    return f"results{density_tag()}" + ("" if frequency == "quarterly" else "_monthly")


def mean_label(mean_type: str) -> str:
    """Reader-facing label of a mean process (user decision 2026-12-22: the mean
    $\\hat\\pi_{t+1}=SPF_t$, internal key `constant`, is called "SPF forecast")."""
    return {"constant": "SPF forecast", "zero": "Zero"}.get(mean_type, mean_type)


def csv_mean_label(mean_type: str) -> str:
    """Mean label written to all_combinations.csv. It keeps the saved-results name
    `Constant`, so the CSVs stay comparable with the archived stabilized-density ones."""
    return {"constant": "Constant", "zero": "Zero"}.get(mean_type, mean_type)


def _true(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "y"})


def results_dir(folder: str, frequency: str) -> Path:
    return BEGE_DIR / folder / results_folder(frequency)


def best_pairs(frequency: str, nobs: int) -> pd.DataFrame:
    """Best admissible estimate of every (specification, mean process) pair."""
    rows = []
    for folder, (title, family) in SPECS.items():
        res = results_dir(folder, frequency)
        diag = pd.read_csv(res / "selection_diagnostics.csv")
        eligible = diag[_true(diag["success"]) & _true(diag["selection_eligible"])]
        for mean in TABULATED_MEANS:
            cand = pd.read_csv(res / "by_mean" / f"{bb.mean_file_stem(mean)}.csv")
            if cand.empty:
                raise ValueError(f"{folder} {frequency}: no eligible {mean} estimate.")
            best = cand.sort_values("loglik", ascending=False).iloc[0].to_dict()
            # The by-mean files hold the eligible estimates; they must agree with the diagnostics.
            check = eligible[eligible["mean_type"] == mean].sort_values("loglik", ascending=False).iloc[0]
            if (int(check["seed"]), int(check["draw"])) != (int(best["seed"]), int(best["draw"])) \
                    or not np.isclose(check["loglik"], best["loglik"], atol=1e-8):
                raise ValueError(f"{folder} {frequency} {mean}: by-mean best differs from selection diagnostics.")
            # Constant BEGE has no shape recursion, hence no stability-constraint column; collections
            # made before the variance band (2026-12-21) have no band column.
            failed = [c for c in CHECK_COLUMNS
                      if c in check.index and not _true(pd.Series([check[c]])).iloc[0]]
            if failed:
                raise ValueError(f"{folder} {frequency} {mean}: selected estimate fails {failed}.")
            k = int(round((best["AIC"] + 2 * best["loglik"]) / 2))
            if not np.isclose(best["BIC"], k * np.log(nobs) - 2 * best["loglik"], atol=1e-6):
                raise ValueError(f"{folder} {frequency} {mean}: BIC is inconsistent with k={k}, N={nobs}.")
            best.update(folder=folder, specification=title, model_family=family, k=k)
            rows.append(best)
    return pd.DataFrame(rows)


def selections(table: pd.DataFrame) -> list[dict]:
    """The AIC- and BIC-best pair over every specification, for each candidate set of means."""
    out = []
    for name, col in CRITERIA:
        for label, means in CANDIDATE_SETS:
            pool = table[table["mean_type"].isin(means)]
            out.append(dict(criterion=name, candidates=label, index=pool[col].idxmin()))
    return out


def standard_errors(row: dict) -> dict:
    """Standard errors of one selected estimate, from the collector of its specification."""
    series = pd.Series(row)
    if row["model_family"] == "constant":
        collector = importlib.import_module("BEGE_GARCH.Constant_BEGE.collect_constant_results")
        return collector.add_standard_errors_for_rows([series], project_root=ROOT)[0]
    return bb.add_standard_errors_for_rows([series], project_root=ROOT, model_family=row["model_family"])[0]


def parameter_names(row: dict) -> list[str]:
    if row["model_family"] == "constant":
        return bb.MEAN_PARAM_NAMES[row["mean_type"]] + ["shape_p", "shape_n", "sigma_p", "sigma_n"]
    return bb.MEAN_PARAM_NAMES[row["mean_type"]] + bb.model_param_names_for_family(row["model_family"])


def volatility_equation(row: dict) -> list[str]:
    if row["model_family"] == "constant":
        collector = importlib.import_module("BEGE_GARCH.Constant_BEGE.collect_constant_results")
        return collector._constant_volatility_equation(row)
    return bb._volatility_equation(row, row["model_family"])


def _fmt(x: float) -> str:
    return bb.format_value(float(x))


def _red(text: str) -> str:
    return f'<span style="color:red">{text}</span>'


def all_pairs_table(table: pd.DataFrame) -> list[str]:
    table = table[table["mean_type"].isin(REPORT_MEANS)]
    min_aic, min_bic = table["AIC"].min(), table["BIC"].min()
    lines = ["**BEGE estimates by specification and mean process**", "",
             "| Specification | Mean | $k$ | LogLik | AIC | BIC |", "|---|---|---:|---:|---:|---:|"]
    for _, r in table.iterrows():
        aic = _red(_fmt(r["AIC"])) if np.isclose(r["AIC"], min_aic) else _fmt(r["AIC"])
        bic = _red(_fmt(r["BIC"])) if np.isclose(r["BIC"], min_bic) else _fmt(r["BIC"])
        lines.append(f"| {r['specification']} | {mean_label(r['mean_type'])} | {r['k']} | "
                     f"{_fmt(r['loglik'])} | {aic} | {bic} |")
    lines.extend(["", "Note: $k$ is the number of estimated parameters, the mean-process coefficients plus "
                  "the BEGE volatility parameters (including the scales $\\sigma_p$ and $\\sigma_n$)."])
    return lines


def selection_table(table: pd.DataFrame, chosen: list[dict]) -> list[str]:
    lines = ["**Selected BEGE models, with and without the SPF forecast mean**", "",
             "| Criterion | Candidate means | Specification | Mean | $k$ | LogLik | AIC | BIC |",
             "|---|---|---|---|---:|---:|---:|---:|"]
    for s in chosen:
        r = table.loc[s["index"]]
        lines.append(f"| {s['criterion']} | {s['candidates']} | {r['specification']} | "
                     f"{mean_label(r['mean_type'])} | {r['k']} | {_fmt(r['loglik'])} | "
                     f"{_fmt(r['AIC'])} | {_fmt(r['BIC'])} |")
    return lines


def _set_phrase(labels: list[str]) -> str:
    if len(labels) == len(CANDIDATE_SETS):
        return "with and without the SPF forecast mean"
    return "over all mean processes" if labels[0] == CANDIDATE_SETS[0][0] else "without the SPF forecast mean"


def _selected_by(index: int, chosen: list[dict]) -> str:
    """Criteria and candidate sets that select the estimate at `index`, in words."""
    phrases = {}
    for name, _ in CRITERIA:
        labels = [s["candidates"] for s in chosen if s["index"] == index and s["criterion"] == name]
        if labels:
            phrases[name] = _set_phrase(labels)
    if len(set(phrases.values())) == 1 and len(phrases) > 1:
        return " and ".join(phrases) + ", " + next(iter(phrases.values()))
    return "; ".join(f"{name}, {phrase}" if phrase.startswith("with ") else f"{name} {phrase}"
                     for name, phrase in phrases.items())


def selection_summary(table: pd.DataFrame, chosen: list[dict]) -> str:
    sentences = []
    for name, _ in CRITERIA:
        picks = [s for s in chosen if s["criterion"] == name]
        rows = [table.loc[s["index"]] for s in picks]
        if len(set(s["index"] for s in picks)) == 1:
            r = rows[0]
            sentences.append(f"{name} selects {r['specification']} with the {mean_label(r['mean_type'])} "
                             "mean, with or without the SPF forecast mean.")
        else:
            a, b = rows
            sentences.append(f"{name} selects {a['specification']} with the {mean_label(a['mean_type'])} "
                             f"mean over all mean processes, and {b['specification']} with the "
                             f"{mean_label(b['mean_type'])} mean without the SPF forecast mean "
                             f"({name} {_fmt(b[name])} against {_fmt(a[name])}).")
    return " ".join(sentences)


def selected_model_section(row: dict, chosen_by: str, nobs: int, period: str) -> list[str]:
    lines = [f"### {row['specification']}, {mean_label(row['mean_type'])}", "",
             f"Selected by {chosen_by}.", "",
             "| Specification | Mean | LogLik | AIC | BIC | N | Sample |",
             "|---|---|---:|---:|---:|---:|---|",
             f"| {row['specification']} | {mean_label(row['mean_type'])} | {_fmt(row['loglik'])} | "
             f"{_fmt(row['AIC'])} | {_fmt(row['BIC'])} | {nobs} | {period} |", ""]
    bb._append_path_quantile_table(lines, row)
    lines.extend(["Mean process:", ""])
    lines.extend(bb._signed_terms(bb._mean_equation(row)))
    lines.extend(["", "BEGE volatility process:", ""])
    lines.extend(bb._signed_terms(volatility_equation(row)))
    lines.extend(["", "Parameter table:", ""])
    bb._append_parameter_table(lines, row, parameter_names(row))
    return lines


def run(frequency: str, density: str = "exact") -> None:
    global DENSITY
    DENSITY = density
    os.environ["BEGE_FREQUENCY"] = frequency
    # Standard errors evaluate the likelihood with the density of the search being ranked.
    os.environ["BEGE_DENSITY"] = density
    nobs, period = bb.effective_sample_period(ROOT)
    table = best_pairs(frequency, nobs)
    chosen = selections(table)

    out = OUT_DIR / results_folder(frequency)
    out.mkdir(parents=True, exist_ok=True)
    columns = ["specification", "mean_type", "k", "loglik", "AIC", "BIC", "seed", "draw"]
    table[columns].assign(mean_type=table["mean_type"].map(csv_mean_label)).to_csv(
        out / "all_combinations.csv", index=False)

    selected_rows = []
    for index in dict.fromkeys(s["index"] for s in chosen):
        row = standard_errors(table.loc[index].to_dict())
        if not str(row.get("se_method", "")).strip() or "Error" in str(row.get("se_message", "")):
            raise RuntimeError(f"Standard errors failed for {row['specification']}, {row['mean_type']}: "
                               f"{row.get('se_message')}")
        row["selected_by"] = _selected_by(index, chosen)
        selected_rows.append(row)
    pd.DataFrame(selected_rows).to_csv(out / "selected_models_with_se.csv", index=False)

    monthly = frequency == "monthly"
    lines = [PREAMBLE,
             f"# BEGE Model Selection{' (Monthly)' if monthly else ''}", "",
             f"Effective sample: {period} ({nobs} observations).", "",
             *(["Density: every likelihood, collection check and standard error below uses the exact "
                "BEGE density, the closed form with a certified evaluation of the confluent "
                "hypergeometric function (`BEGE_Density/BEGE_density_exact.py`), with no "
                "saddlepoint or Gaussian substitution.", ""] if density == "exact" else [
                "Density: every likelihood, collection check and standard error below uses the "
                "stabilized BEGE density (`BEGE_Density/BEGE_density.py`, `BEGE_DENSITY=stabilized`).", ""]),
             "Each BEGE specification is estimated with each of the four mean processes, from 10,000 "
             "starting points per pair. For every pair, the table below reports the highest log "
             "likelihood among the saved results that pass the collection checks: optimizer "
             "convergence, parameter bounds, BEGE stability, finite and positive shape and variance "
             "paths, a conditional variance between $10^{-5}$ and $10^{5}$ times the residual "
             "variance at every date, and mean-process stationarity. $k$ counts all estimated parameters; "
             "$\\mathrm{AIC}=2k-2\\,\\mathrm{LogLik}$ and $\\mathrm{BIC}=k\\ln N-2\\,\\mathrm{LogLik}$, "
             "and lower values are preferred. All pairs use the same effective sample and residual "
             "definition, so their log likelihoods are comparable. The lowest AIC and the lowest BIC "
             "are shown in red.", "",
             "## All Specifications and Mean Processes", "",
             *all_pairs_table(table), "",
             "## Selected Models", "",
             "Each selection is made over two sets of candidate mean processes: all mean processes, "
             "and the ARX mean processes without the SPF forecast mean. The SPF forecast mean takes "
             "the professional forecast as the conditional mean and has no estimated mean "
             "coefficients; the OLS regressions reject it and its residuals remain autocorrelated. "
             + selection_summary(table, chosen), "",
             *selection_table(table, chosen), "",
             "## Estimates of the Selected Models", "",
             "Standard errors are computed for the selected estimates only, as described under "
             "Standard Errors.", ""]
    for row in selected_rows:
        lines.extend(selected_model_section(row, row["selected_by"], nobs, period))
    readme = OUT_DIR / f"README{density_tag()}{'_monthly' if monthly else ''}.md"
    readme.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(f"Wrote {readme}, {out / 'all_combinations.csv'}, {out / 'selected_models_with_se.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--frequency", choices=["quarterly", "monthly", "both"], default="both")
    parser.add_argument("--density", choices=DENSITIES,
                        default=os.environ.get("BEGE_DENSITY", "").strip().lower() or "exact",
                        help="density of the search to rank (default: BEGE_DENSITY or exact)")
    args = parser.parse_args()
    for frequency in (["quarterly", "monthly"] if args.frequency == "both" else [args.frequency]):
        run(frequency, args.density)


if __name__ == "__main__":
    main()
