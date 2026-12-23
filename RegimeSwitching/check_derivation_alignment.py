"""Check every step of the README derivation against the production estimator.

For every saved Normal estimate at both frequencies, this script implements the
README recursions literally with numpy (README notation: P_{t+1|t}, P_{t|t},
P_{t|T}, Pi with rows S_t and columns S_{t+1}) and compares them with the
statsmodels results that produced the saved estimates:

- the unconditional probabilities P-bar = Pi' P-bar that start the filter;
- Step 1 (P_{t+1|t} = Pi' P_{t|t}) and Step 2 (Bayes update with f_t);
- ln L(theta) = sum_t ln[(f_{t+1} (.) P_{t+1|t})' e] against the saved LogLik;
- the smoother P_{t|T} = P_{t|t} (.) {Pi [P_{t+1|T} (/) P_{t+1|t}]} and the joint
  probabilities p_ij P^i_{t|t} P^j_{t+1|T} / P^j_{t+1|t};
- one EM iteration: the weighted least-squares mean update, the variance update,
  and the transition update of the README against the production EM step;
- variance labeling, AR stationarity, the parameter count k, AIC, and BIC.

The production EM transition update (statsmodels 0.14.2) also counts the
transition into the first observation from a pre-sample regime distributed as
P-bar and divides by the expected time in regime i over all T observations; its
difference from the README formula is reported, not treated as a failure,
because EM only provides starting values for the maximization of ln L.

Nothing is re-estimated. Writes timing_check/derivation_alignment.csv.

Usage:  python RegimeSwitching/check_derivation_alignment.py
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import estimate_regime_switching_models as rs

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
FREQUENCIES = {
    "quarterly": (ROOT / "DataSummary" / "Aggregate_CPI_inflation_Quarterly.pkl", HERE / "results"),
    "monthly": (ROOT / "DataSummary" / "Aggregate_CPI_inflation_Monthly.pkl", HERE / "results_monthly"),
}
TOL_LLF = 1e-8
TOL_PROB = 1e-8


def readme_inputs(model, params):
    """Regime means, variances, and row-stochastic Pi built from the coefficient blocks."""
    k = model.k_regimes
    Pi = np.asarray(model.regime_transition_matrix(params)[:, :, 0], dtype=float).T
    if model.exog is None:
        mu = np.zeros((model.nobs, k))
    else:
        mu = np.column_stack([model.exog @ params[model.parameters[i, "exog"]] for i in range(k)])
    sigma2 = np.array([params[model.parameters[i, "variance"]][0] for i in range(k)])
    return mu, sigma2, Pi


def unconditional(Pi):
    k = Pi.shape[0]
    p = np.linalg.lstsq(np.vstack([Pi.T - np.eye(k), np.ones(k)]), np.r_[np.zeros(k), 1.0], rcond=None)[0]
    return p


def readme_filter(y, mu, sigma2, Pi):
    """Rows r = 0..T-1 hold the observation pi_{r+1}; ex_ante[r] = P_{r+1|r}, filt[r] = P_{r+1|r+1}."""
    n, k = mu.shape
    log_f = -0.5 * (np.log(2 * np.pi * sigma2) + (y[:, None] - mu) ** 2 / sigma2)
    ex_ante, filt = np.empty((n, k)), np.empty((n, k))
    P = unconditional(Pi)                       # P_{1|0} = P-bar
    loglik = 0.0
    for r in range(n):
        ex_ante[r] = P
        scale = log_f[r].max()
        joint = np.exp(log_f[r] - scale) * P     # f (.) P_{t|t-1}
        L = joint.sum()                         # (f (.) P_{t|t-1})' e
        loglik += np.log(L) + scale
        filt[r] = joint / L                     # Step 2
        P = Pi.T @ filt[r]                      # Step 1
    return loglik, ex_ante, filt


def readme_smoother(ex_ante, filt, Pi):
    """P_{t|T} = P_{t|t} (.) {Pi [P_{t+1|T} (/) P_{t+1|t}]}; joint[r][i, j] = Pr(S_r=i, S_{r+1}=j | F_T)."""
    n, k = filt.shape
    smooth = filt.copy()
    joint = np.zeros((n - 1, k, k))
    for r in range(n - 2, -1, -1):
        ratio = np.divide(smooth[r + 1], ex_ante[r + 1], out=np.zeros(k), where=ex_ante[r + 1] > 0)
        joint[r] = filt[r][:, None] * Pi * ratio[None, :]
        smooth[r] = joint[r].sum(axis=1)
    return smooth, joint


def readme_em_step(model, y, mu, sigma2, Pi, smooth, joint, mask_switch):
    """README M-step: transition counts, constrained WLS mean update, variance update."""
    k = Pi.shape[0]
    Pi_new = joint.sum(axis=0) / smooth[:-1].sum(axis=0)[:, None]
    if model.exog is None:
        mu_new = mu
    else:
        X = np.asarray(model.exog)
        cols = []                               # one unknown per shared coefficient
        index = np.empty((k, X.shape[1]), dtype=int)
        for c, switches in enumerate(mask_switch):
            if switches:
                index[:, c] = np.arange(len(cols), len(cols) + k)
                cols += [(c, i) for i in range(k)]
            else:
                index[:, c] = len(cols)
                cols.append((c, None))
        A = np.zeros((k * len(y), len(cols)))
        w = np.sqrt(smooth.T / sigma2[:, None])
        for i in range(k):
            for c in range(X.shape[1]):
                A[i * len(y):(i + 1) * len(y), index[i, c]] = w[i] * X[:, c]
        b = np.linalg.lstsq(A, (w * y[None, :]).ravel(), rcond=None)[0]
        mu_new = np.column_stack([X @ b[index[i]] for i in range(k)])
    switching_variance = len(set(model.parameters[i, "variance"][0] for i in range(k))) == k
    if switching_variance:
        s2_new = (smooth * (y[:, None] - mu_new) ** 2).sum(axis=0) / smooth.sum(axis=0)
    else:
        s2_new = np.repeat((smooth * (y[:, None] - mu_new) ** 2).sum() / len(y), k)
    return Pi_new, mu_new, s2_new


def check_one(df, row, params_rows):
    spec = rs._spec_from_row(row)
    result = rs._reconstruct_result_from_saved_params(df, row, params_rows)
    model, p = result.model, np.asarray(result.params)
    mu, sigma2, Pi = readme_inputs(model, p)
    y = np.asarray(model.endog, dtype=float)
    k = model.k_regimes
    loglik, ex_ante, filt = readme_filter(y, mu, sigma2, Pi)
    smooth, joint = readme_smoother(ex_ante, filt, Pi)
    sm_joint = np.asarray(result.smoothed_joint_probabilities)   # [j, i, r] = Pr(S_r=j, S_{r-1}=i)
    pbar = unconditional(Pi)

    mask_switch = list(model.parameters.switching["exog"]) if model.exog is not None else []
    Pi_new, mu_new, s2_new = readme_em_step(model, y, mu, sigma2, Pi, smooth, joint, mask_switch)
    _, code_params = model._em_iteration(p)
    code_mu, code_s2, code_Pi = readme_inputs(model, np.asarray(code_params))

    mask = rs.exog_switch_mask(spec.mean_process.exog_cols, spec.switch_spec)
    stationary, _ = rs._ar_stationarity_check(result, spec, mask)
    n_params = len(p)
    return {
        "model_label": row["model_label"],
        "reported": bool(row["checks_passed"]),
        "k_regimes": k,
        "saved_llf": float(row["llf"]),
        "readme_llf": loglik,
        "llf_difference": abs(loglik - float(row["llf"])),
        "pbar_invariance": float(np.abs(Pi.T @ pbar - pbar).max()),
        "P_1_0_vs_code": float(np.abs(ex_ante[0] - np.asarray(result.predicted_marginal_probabilities)[0]).max()),
        "ex_ante_vs_code": float(np.abs(ex_ante - np.asarray(result.predicted_marginal_probabilities)).max()),
        "filtered_vs_code": float(np.abs(filt - np.asarray(result.filtered_marginal_probabilities)).max()),
        "smoothed_vs_code": float(np.abs(smooth - np.asarray(result.smoothed_marginal_probabilities)).max()),
        "joint_vs_code": float(max(np.abs(joint[r] - sm_joint[:, :, r + 1].T).max() for r in range(len(y) - 1))),
        "em_mean_vs_code": float(np.abs(mu_new - code_mu).max()),
        "em_variance_vs_code": float(np.abs(s2_new - code_s2).max()),
        "em_transition_vs_code": float(np.abs(Pi_new - code_Pi).max()),
        "sigma_increasing": bool(np.all(np.diff(sigma2) >= 0)),
        "ar_stationary": bool(stationary),
        "n_params": n_params,
        "aic_difference": abs(2 * n_params - 2 * float(row["llf"]) - float(row["aic"])),
        "bic_difference": abs(n_params * np.log(len(y)) - 2 * float(row["llf"]) - float(row["bic"])),
        "min_sigma": float(np.sqrt(sigma2.min())),
    }


def main() -> None:
    rows = []
    for freq, (data_path, res_dir) in FREQUENCIES.items():
        df = rs.load_effective_sample(data_path)
        results = pd.read_csv(res_dir / "regime_switching_results.csv")
        params = pd.read_csv(res_dir / "regime_switching_parameters.csv")
        for _, row in results[results["error_distribution"] == "Normal"].iterrows():
            out = check_one(df, row, params[params["model_label"] == row["model_label"]])
            rows.append({"frequency": freq, **out})
    out = pd.DataFrame(rows)
    path = HERE / "timing_check" / "derivation_alignment.csv"
    path.parent.mkdir(exist_ok=True)
    out.to_csv(path, index=False, float_format="%.6g")

    reported = out[out["reported"]]
    probability_columns = ["P_1_0_vs_code", "ex_ante_vs_code", "filtered_vs_code",
                           "smoothed_vs_code", "joint_vs_code"]
    print(f"{len(reported)} reported and {len(out) - len(reported)} unreported saved estimates")
    print(f"largest |ln L difference|, reported: {reported['llf_difference'].max():.2e}")
    print(f"largest P-bar invariance error: {out['pbar_invariance'].max():.2e}")
    for col in probability_columns + ["em_mean_vs_code", "em_variance_vs_code"]:
        print(f"largest {col}, reported: {reported[col].max():.2e}")
    print(f"largest EM transition-update difference (documented convention), reported: "
          f"{reported['em_transition_vs_code'].max():.2e}")
    print(f"AIC/BIC with k = number of parameters, reported: "
          f"{max(reported['aic_difference'].max(), reported['bic_difference'].max()):.2e}")
    print(f"variance labeling and AR stationarity hold for every reported estimate: "
          f"{bool(reported['sigma_increasing'].all() and reported['ar_stationary'].all())}")
    failures = reported[(reported["llf_difference"] > TOL_LLF) |
                        (reported[probability_columns].max(axis=1) > TOL_PROB) |
                        (reported["em_mean_vs_code"] > 1e-8) | (reported["em_variance_vs_code"] > 1e-8) |
                        ~reported["sigma_increasing"] | ~reported["ar_stationary"] |
                        (reported["aic_difference"] > 1e-8) | (reported["bic_difference"] > 1e-8)]
    for _, f in out[~out["reported"] & (out["llf_difference"] > TOL_LLF)].iterrows():
        print(f"not reported, likelihood not reproducible from stored parameters: "
              f"{f['frequency']} {f['model_label']} (smallest sigma {f['min_sigma']:.1e})")
    print("ALL CHECKS PASSED" if failures.empty else f"FAILURES:\n{failures.to_string()}")
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
