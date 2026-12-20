"""Recompute every saved regime-switching likelihood with the teaching-note filter.

The advisor's teaching notes (Appendix, "RS Models: General Estimation") write
the first-order RS likelihood as

    P_{t+1|t} = Pi' (f_t (.) P_{t|t-1}) / ((f_t (.) P_{t|t-1})' e),
    ln L      = sum_t ln[ (f_{t+1} (.) P_{t+1|t})' e ],

where f_{t+1} stacks f(pi_{t+1} | S_{t+1}=j, I_t), Pi = (p_ij) with
p_ij = Pr(S_{t+1}=j | S_t=i), (.) is the element-by-element product, e is a
vector of ones, and P_{1|0} is the unconditional regime distribution.

The regime that enters the density of pi_{t+1} is S_{t+1}: the observation
row for pi_{t+1} carries the regressors (pi_t, pi_{t-1}, SPF_t, SPF_{t-1}).
This script uses only numpy and the saved parameter CSV (no statsmodels), so
agreement with the saved log likelihoods confirms that the production
estimates are those of the t+1 specification.

It also evaluates the regime-conditional moments on the notes' equity-RS slide,
E[pi_{t+1} | S_t=i, I_t] and Var[pi_{t+1} | S_t=i, I_t], whose variance
contains the jump term sum_j p_ij (mu_{t+1}(j) - e_{i,t})^2.

Usage:  python RegimeSwitching/check_teaching_note_likelihood.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
FREQUENCIES = {
    "quarterly": (ROOT / "DataSummary" / "Aggregate_CPI_inflation_Quarterly.pkl", HERE / "results"),
    "monthly": (ROOT / "DataSummary" / "Aggregate_CPI_inflation_Monthly.pkl", HERE / "results_monthly"),
}
MEAN_COLUMNS = {
    "Zero": (),
    "Constant": (),
    "ARX(1,1)": ("const", "Inflation_lag_1", "SPF"),
    "ARX(2,1)": ("const", "Inflation_lag_1", "Inflation_lag_2", "SPF"),
    "ARX(2,2)": ("const", "Inflation_lag_1", "Inflation_lag_2", "SPF", "SPF_lag_1"),
}


def regime_value(est: dict[str, float], name: str, j: int) -> float:
    """Coefficient of regime j; a shared coefficient is stored without an index."""
    return est[f"{name}[{j}]"] if f"{name}[{j}]" in est else est[name]


def unpack(rows: pd.DataFrame, df: pd.DataFrame):
    mean = rows["mean_process"].iloc[0]
    k = int(rows["k_regimes"].iloc[0])
    est = dict(zip(rows["parameter"], rows["estimate"].astype(float)))

    # Transition matrix Pi with rows = S_t, columns = S_{t+1}; the last column
    # of each row is implied by the row sum.
    Pi = np.zeros((k, k))
    for i in range(k):
        for j in range(k - 1):
            Pi[i, j] = est[f"p[{i}->{j}]"]
        Pi[i, k - 1] = 1.0 - Pi[i, : k - 1].sum()

    sigma2 = np.array([regime_value(est, "sigma2", j) for j in range(k)])

    # mu_{t+1}(j) = E[pi_{t+1} | S_{t+1}=j, I_t], one column per regime.
    n = len(df)
    y = df["Inflation"].to_numpy()
    if mean == "Constant":
        mu = np.repeat(df["SPF"].to_numpy()[:, None], k, axis=1)
    else:
        mu = np.zeros((n, k))
        for col in MEAN_COLUMNS[mean]:
            x = np.ones(n) if col == "const" else df[col].to_numpy()
            mu += x[:, None] * np.array([regime_value(est, col, j) for j in range(k)])[None, :]
    return mean, k, y, mu, sigma2, Pi


def unconditional(Pi: np.ndarray) -> np.ndarray:
    """lim_m (Pi')^m applied to any starting vector: solve P = Pi' P, e'P = 1."""
    k = Pi.shape[0]
    A = np.vstack([Pi.T - np.eye(k), np.ones(k)])
    b = np.r_[np.zeros(k), 1.0]
    p = np.linalg.lstsq(A, b, rcond=None)[0]
    p = np.maximum(p, 0.0)
    return p / p.sum()


def teaching_note_filter(y, mu, sigma2, Pi):
    """Return ln L and the ex-ante probabilities P_{t+1|t} (rows: observation of pi_{t+1})."""
    n, k = mu.shape
    ex_ante = np.empty((n, k))
    P = unconditional(Pi)  # P_{1|0}
    loglik = 0.0
    for t in range(n):
        ex_ante[t] = P
        # f_{t+1}: Gaussian density of pi_{t+1} in each regime S_{t+1}=j, with
        # the largest exponent factored out so small variances cannot underflow.
        z = -0.5 * (np.log(2 * np.pi * sigma2) + (y[t] - mu[t]) ** 2 / sigma2)
        scale = z.max()
        f = np.exp(z - scale)
        joint = f * P  # f (.) P_{t+1|t}
        L = joint @ np.ones(k)  # (f (.) P)' e
        loglik += np.log(L) + scale
        P = Pi.T @ (joint / L)  # P_{t+2|t+1} = Pi' (f (.) P)/((f (.) P)' e)
    return loglik, ex_ante


def jump_moments(mu, sigma2, Pi):
    """Slide-11 moments conditional on the current regime S_t = i and I_t.

    e_{i,t}     = sum_j p_ij mu_{t+1}(j)
    Omega_{i,t} = sum_j p_ij sigma_j^2 + sum_j p_ij (mu_{t+1}(j) - e_{i,t})^2
    """
    e = mu @ Pi.T  # (n, k): column i is e_{i,t}
    innovation = Pi @ sigma2  # (k,)
    jump = np.einsum("ij,tij->ti", Pi, (mu[:, None, :] - e[:, :, None]) ** 2)
    return e, innovation, jump


def main() -> None:
    rows_out = []
    for freq, (data_path, res_dir) in FREQUENCIES.items():
        df = pd.read_pickle(data_path)
        params = pd.read_csv(res_dir / "regime_switching_parameters.csv")
        saved = pd.read_csv(res_dir / "regime_switching_results.csv").set_index("model_label")
        params = params[params["error_distribution"] == "Normal"]
        for label, rows in params.groupby("model_label", sort=False):
            mean, k, y, mu, sigma2, Pi = unpack(rows, df)
            loglik, ex_ante = teaching_note_filter(y, mu, sigma2, Pi)
            _, innovation, jump = jump_moments(mu, sigma2, Pi)
            # Predictive variance given I_t only (ex-ante weights replace Pi rows).
            pi_hat = (ex_ante * mu).sum(axis=1)
            jump_it = (ex_ante * (mu - pi_hat[:, None]) ** 2).sum(axis=1)
            innov_it = ex_ante @ sigma2
            ref = float(saved.loc[label, "llf"])
            rows_out.append(
                {
                    "frequency": freq,
                    "model_label": label,
                    "reported": bool(saved.loc[label, "stability_verified"]),
                    "nobs": len(y),
                    "saved_loglik": ref,
                    "teaching_note_loglik": loglik,
                    "abs_difference": abs(loglik - ref),
                    "avg_innovation_variance": float(innov_it.mean()),
                    "avg_jump_term": float(jump_it.mean()),
                    "max_jump_term_given_S_t": float(jump.max()),
                }
            )
    out = pd.DataFrame(rows_out)
    out_path = HERE / "timing_check" / "teaching_note_likelihood_check.csv"
    out_path.parent.mkdir(exist_ok=True)
    out.to_csv(out_path, index=False, float_format="%.12g")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(out[["frequency", "model_label", "saved_loglik", "teaching_note_loglik", "abs_difference"]].to_string(index=False))
    reported = out[out["reported"]]
    print(f"\nlargest |difference| over the {len(reported)} reported specifications: "
          f"{reported['abs_difference'].max():.3e}")
    for _, row in out[out["abs_difference"] > 1e-6].iterrows():
        status = "reported" if row["reported"] else "not reported (failed final-solution checks)"
        print(f"not reproducible from stored parameters: {row['frequency']} {row['model_label']}, {status}")
    print(f"wrote {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
