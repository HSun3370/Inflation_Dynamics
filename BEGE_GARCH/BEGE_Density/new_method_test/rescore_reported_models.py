"""Rescore the stabilized-density BEGE estimates with the new density.

The estimates are those of the stabilized-density searches, committed in git commit
6d826e4 (2026-12-19) and superseded on 2026-12-21 by the exact-density searches (see
Archive/StabilizedDensity_20261221); they are read from that commit with `git show`.
For every specification in model_selection/select_bege_models.py, both
frequencies, and every mean process with a by-mean CSV, take the 10
highest-likelihood admissible estimates and recompute their log likelihood
with (i) the stabilized density, which must reproduce the stored value,
(ii) the new density (the coauthor's package), and (iii) the project's fixed copy of it
(BEGE_density_exact.py, column loglik_exact). Residuals and shape paths come from the collectors' own
functions (bege_batch), so only the density changes. Then redo the AIC/BIC
selection with the rescored likelihoods.

Writes outputs/rescored_reported_models.csv and outputs/rescored_selection.csv.
"""

from __future__ import annotations

import importlib
import io
import os
import subprocess

import numpy as np
import pandas as pd

from common import OUTPUT_DIR, PROJECT_ROOT, new_logpdf, stabilized_logpdf
from BEGE_GARCH.BEGE_Density import BEGE_density_exact as fixed

TOP_K = 10
STABILIZED_COMMIT = "6d826e4"  # last commit with the stabilized-density BEGE results


def stabilized_by_mean(folder, frequency, stem):
    """By-mean CSV of the stabilized-density search, from STABILIZED_COMMIT (None if absent)."""
    results = "results" if frequency == "quarterly" else "results_monthly"
    spec = f"{STABILIZED_COMMIT}:BEGE_GARCH/{folder}/{results}/by_mean/{stem}.csv"
    out = subprocess.run(["git", "-C", str(PROJECT_ROOT), "show", spec], capture_output=True, text=True)
    return pd.read_csv(io.StringIO(out.stdout)) if out.returncode == 0 else None


def main():
    from BEGE_GARCH import bege_batch as bb
    from BEGE_GARCH.model_selection import select_bege_models as sel

    const_mod = importlib.import_module("BEGE_GARCH.Constant_BEGE.collect_constant_results")
    rows = []
    for frequency in ("quarterly", "monthly"):
        os.environ["BEGE_FREQUENCY"] = frequency
        data = bb.load_effective_sample(PROJECT_ROOT)
        specs = {s["mean_type"]: s for s in bb.build_model_specs(data, include_arx22=True)}
        nobs = len(data)
        for folder, (title, family) in sel.SPECS.items():
            for mean in bb.MEAN_PARAM_NAMES:
                stored = stabilized_by_mean(folder, frequency, bb.mean_file_stem(mean))
                if stored is None:
                    continue
                cand = stored.sort_values("loglik", ascending=False).head(TOP_K)
                for rank, (_, row) in enumerate(cand.iterrows()):
                    resid = bb._mean_residuals_from_row(row, specs)
                    if family == "constant":
                        _, theta = const_mod._parameter_vector_from_row(row)
                        shape_p, shape_n, sp, sn = theta[-4:]
                        p = np.full(resid.shape, shape_p)
                        n = np.full(resid.shape, shape_n)
                    else:
                        _, theta = bb._parameter_vector_from_row(row, family)
                        init = bb._badgood_recursion_initial_states(row) if family == "badgood" else None
                        p, n, sp, sn, _ = bb._vol_paths_from_theta(theta, mean_type=mean, model_family=family,
                                                                   residuals=resid, initial_states=init)
                    with np.errstate(all="ignore"):
                        ll_stab = float(np.sum(stabilized_logpdf(resid, p, n, sp, sn)))
                        ll_new = float(np.sum(new_logpdf(resid, p, n, sp, sn)))
                        ll_exact = float(np.sum(fixed.bege_logpdf(resid, p, n, float(sp), float(sn))))
                    k = int(round((row["AIC"] + 2 * row["loglik"]) / 2))
                    rows.append({
                        "frequency": frequency, "nobs": nobs, "specification": title, "folder": folder,
                        "mean_type": mean, "rank_stored": rank, "seed": int(row["seed"]), "draw": int(row["draw"]),
                        "k": k, "loglik_stored": float(row["loglik"]), "loglik_stabilized": ll_stab,
                        "loglik_new": ll_new, "loglik_exact": ll_exact, "max_total_shape": float(np.max(p + n)),
                        "min_shape": float(min(np.min(p), np.min(n))),
                    })
                print(frequency, folder, mean, "done", flush=True)
    out = pd.DataFrame(rows)
    out["new_minus_stabilized"] = out.loglik_new - out.loglik_stabilized
    out["exact_minus_stabilized"] = out.loglik_exact - out.loglik_stabilized
    out["stabilized_minus_stored"] = out.loglik_stabilized - out.loglik_stored
    out.to_csv(OUTPUT_DIR / "rescored_reported_models.csv", index=False, float_format="%.12g")

    # AIC/BIC selection over the report menu, stored vs rescored likelihoods
    sel_rows = []
    for frequency, g in out.groupby("frequency"):
        nobs = int(g.nobs.iloc[0])
        menu = g[g.mean_type.isin(sel.REPORT_MEANS)]
        for source in ("loglik_stored", "loglik_new"):
            best = menu.loc[menu.groupby(["specification", "mean_type"])[source].idxmax()].copy()
            best["AIC"] = 2 * best.k - 2 * best[source]
            best["BIC"] = np.log(nobs) * best.k - 2 * best[source]
            for crit in ("AIC", "BIC"):
                for pool_label, exclude in sel.POOLS:
                    pool = best[best.mean_type != sel.ANCHORED_MEAN] if exclude else best
                    pick = pool.loc[pool[crit].idxmin()]
                    sel_rows.append({"frequency": frequency, "likelihood": source, "criterion": crit,
                                     "pool": pool_label, "specification": pick.specification,
                                     "mean_type": pick.mean_type, "value": float(pick[crit])})
    pd.DataFrame(sel_rows).to_csv(OUTPUT_DIR / "rescored_selection.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
