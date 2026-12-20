"""Select BEGE models by AIC and BIC across specifications and mean processes.

The per-specification collectors (`<Spec>/collect_*_results.py`) report, for each BEGE
specification, the likelihood-best estimate across mean processes. Because the richer
means nest the simpler ones, that rule favours the richest mean. This script instead
compares every (specification, mean process) pair by information criteria:

* for each pair, it takes the best admissible estimate of the 10,000-start search (the
  highest log likelihood among saved results that converged and passed the collection
  checks, `selection_eligible`);
* it tabulates LogLik, the parameter count k, AIC and BIC for all pairs;
* it selects the AIC- and BIC-best pair, over all mean processes and with the
  SPF-only Constant mean excluded (that mean is strongly rejected by the OLS
  regressions and leaves autocorrelated residuals);
* it computes standard errors only for the selected estimates and reports their
  parameters, equations and path quantiles.

Scope. The comparison covers the eight specifications printed in the report (the five
canonical specifications plus Constant-p Full, Constant-n Full and BEGE-EGARCH) and the
five mean processes of the report: Zero (no conditional mean, added 2026-11-29), Constant,
ARX(1,1), ARX(2,1), ARX(2,2). The pure
autoregressions ARX(1,0) and ARX(2,0) were archived from the report on 2026-11-14, and
the Symmetric-p/full-n and Positive-only-p/full-n extensions were withdrawn from it on
2026-11-15; their saved searches are unchanged and are not ranked here.

Run (project environment): python BEGE_GARCH/model_selection/select_bege_models.py [--frequency quarterly|monthly]
Writes BEGE_GARCH/model_selection/README.md (quarterly) or README_monthly.md (monthly), and
results/ or results_monthly/ with all_combinations.csv and selected_models_with_se.csv.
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
REPORT_MEANS = ["zero", "constant", "ARX(1,1)", "ARX(2,1)", "ARX(2,2)"]
ANCHORED_MEAN = "constant"
CHECK_COLUMNS = ["selection_bounds_ok", "selection_constraints_ok", "selection_mean_stationary"]
CRITERIA = (("AIC", "AIC"), ("BIC", "BIC"))
POOLS = (("All means", False), ("Excluding Constant", True))
PREAMBLE = "```{raw:typst}\n#set page(margin: auto)\n```\n"


def mean_label(mean_type: str) -> str:
    return {"constant": "Constant", "zero": "Zero"}.get(mean_type, mean_type)


def _true(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "y"})


def results_dir(folder: str, frequency: str) -> Path:
    return BEGE_DIR / folder / ("results" if frequency == "quarterly" else "results_monthly")


def best_pairs(frequency: str, nobs: int) -> pd.DataFrame:
    """Best admissible estimate of every (specification, mean process) pair."""
    rows = []
    for folder, (title, family) in SPECS.items():
        res = results_dir(folder, frequency)
        diag = pd.read_csv(res / "selection_diagnostics.csv")
        eligible = diag[_true(diag["success"]) & _true(diag["selection_eligible"])]
        for mean in REPORT_MEANS:
            cand = pd.read_csv(res / "by_mean" / f"{bb.mean_file_stem(mean)}.csv")
            if cand.empty:
                raise ValueError(f"{folder} {frequency}: no eligible {mean} estimate.")
            best = cand.sort_values("loglik", ascending=False).iloc[0].to_dict()
            # The by-mean files hold the eligible estimates; they must agree with the diagnostics.
            check = eligible[eligible["mean_type"] == mean].sort_values("loglik", ascending=False).iloc[0]
            if (int(check["seed"]), int(check["draw"])) != (int(best["seed"]), int(best["draw"])) \
                    or not np.isclose(check["loglik"], best["loglik"], atol=1e-8):
                raise ValueError(f"{folder} {frequency} {mean}: by-mean best differs from selection diagnostics.")
            # Constant BEGE has no shape recursion, hence no stability-constraint column.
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
    out = []
    for name, col in CRITERIA:
        for pool_label, exclude in POOLS:
            pool = table[table["mean_type"] != ANCHORED_MEAN] if exclude else table
            out.append(dict(criterion=name, pool=pool_label, index=pool[col].idxmin()))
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
    min_aic, min_bic = table["AIC"].min(), table["BIC"].min()
    lines = ["**BEGE estimates by specification and mean process**", "",
             "| Specification | Mean | $k$ | LogLik | AIC | BIC |", "|---|---|---:|---:|---:|---:|"]
    for _, r in table.iterrows():
        aic = _red(_fmt(r["AIC"])) if np.isclose(r["AIC"], min_aic) else _fmt(r["AIC"])
        bic = _red(_fmt(r["BIC"])) if np.isclose(r["BIC"], min_bic) else _fmt(r["BIC"])
        lines.append(f"| {r['specification']} | {mean_label(r['mean_type'])} | {r['k']} | "
                     f"{_fmt(r['loglik'])} | {aic} | {bic} |")
    return lines


def selection_table(table: pd.DataFrame, chosen: list[dict]) -> list[str]:
    lines = ["**Selected BEGE models**", "",
             "| Criterion | Candidate means | Specification | Mean | $k$ | LogLik | AIC | BIC |",
             "|---|---|---|---|---:|---:|---:|---:|"]
    for s in chosen:
        r = table.loc[s["index"]]
        lines.append(f"| {s['criterion']} | {s['pool']} | {r['specification']} | {mean_label(r['mean_type'])} | "
                     f"{r['k']} | {_fmt(r['loglik'])} | {_fmt(r['AIC'])} | {_fmt(r['BIC'])} |")
    return lines


def _selected_by(index: int, chosen: list[dict]) -> str:
    scopes = {}
    for name, _ in CRITERIA:
        pools = [s["pool"] for s in chosen if s["criterion"] == name and s["index"] == index]
        if len(pools) == 2:
            scopes[name] = "over all means and with the Constant mean excluded"
        elif pools == ["All means"]:
            scopes[name] = "over all means"
        elif pools:
            scopes[name] = "with the Constant mean excluded"
    if len(scopes) == 2 and len(set(scopes.values())) == 1:
        return f"AIC and BIC, {scopes['AIC']}"
    return " and by ".join(f"{name}, {scope}" for name, scope in scopes.items())


def selection_summary(table: pd.DataFrame, chosen: list[dict]) -> str:
    sentences = []
    for name, _ in CRITERIA:
        best_all, best_ex = (s["index"] for s in chosen if s["criterion"] == name)
        r = table.loc[best_all]
        text = f"{name} selects {r['specification']} with the {mean_label(r['mean_type'])} mean"
        if best_all == best_ex:
            text += ", which does not use the Constant mean."
        else:
            e = table.loc[best_ex]
            text += (f"; excluding the Constant mean, it selects {e['specification']} with the "
                     f"{mean_label(e['mean_type'])} mean.")
        sentences.append(text)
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


def run(frequency: str) -> None:
    os.environ["BEGE_FREQUENCY"] = frequency
    nobs, period = bb.effective_sample_period(ROOT)
    table = best_pairs(frequency, nobs)
    chosen = selections(table)

    out = OUT_DIR / ("results" if frequency == "quarterly" else "results_monthly")
    out.mkdir(parents=True, exist_ok=True)
    columns = ["specification", "mean_type", "k", "loglik", "AIC", "BIC", "seed", "draw"]
    table[columns].assign(mean_type=table["mean_type"].map(mean_label)).to_csv(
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
    lines = [PREAMBLE, *(bb.MONTHLY_TYPST_STYLE if monthly else []),
             f"# BEGE Model Selection{' (Monthly)' if monthly else ''}", "",
             f"Effective sample: {period} ({nobs} observations).", "",
             "Each BEGE specification is estimated with each of the five mean processes, from 10,000 "
             "starting points per pair. For every pair, the table below reports the highest log "
             "likelihood among the saved results that pass the collection checks: optimizer "
             "convergence, parameter bounds, BEGE stability, finite and positive shape and variance "
             "paths, and mean-process stationarity. $k$ counts all estimated parameters; "
             "$\\mathrm{AIC}=2k-2\\,\\mathrm{LogLik}$ and $\\mathrm{BIC}=k\\ln N-2\\,\\mathrm{LogLik}$, "
             "and lower values are preferred. All pairs use the same effective sample and residual "
             "definition, so their log likelihoods are comparable. The lowest AIC and the lowest BIC "
             "are shown in red.", "",
             "## All Specifications and Mean Processes", "",
             *all_pairs_table(table), "",
             "## Selected Models", "",
             "The Constant mean uses the professional forecast as the conditional mean and estimates "
             "no mean coefficients. The OLS regressions reject it, and its residuals remain "
             "autocorrelated, so the selection is also reported with the Constant mean excluded "
             "from the candidates. " + selection_summary(table, chosen), "",
             *selection_table(table, chosen), "",
             "## Estimates of the Selected Models", "",
             "Standard errors are computed for the selected estimates only, as described under "
             "Standard Errors.", ""]
    for row in selected_rows:
        lines.extend(selected_model_section(row, row["selected_by"], nobs, period))
    readme = OUT_DIR / ("README_monthly.md" if monthly else "README.md")
    readme.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(f"Wrote {readme}, {out / 'all_combinations.csv'}, {out / 'selected_models_with_se.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--frequency", choices=["quarterly", "monthly", "both"], default="both")
    args = parser.parse_args()
    for frequency in (["quarterly", "monthly"] if args.frequency == "both" else [args.frequency]):
        run(frequency)


if __name__ == "__main__":
    main()
