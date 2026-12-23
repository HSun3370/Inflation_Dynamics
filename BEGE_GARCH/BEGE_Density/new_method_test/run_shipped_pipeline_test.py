"""Run the coauthor's estimation pipeline as shipped (bege_current.estimate_bege).

Data: Constant mean, u_t = pi_t - SPF_t on the 2026-10-20 vintage (230 obs).
The pipeline's own conventions are kept: zero-shock first state
p_1 = p_bar / (1 - rho_p), no shape floor, L-BFGS-B with the analytical score,
box bounds only (no stability constraint). ``mu`` is fixed at zero through
equal bounds so the model is the Constant-mean Full BEGE.

Two bound sets:
  shipped : bege_current.DEFAULT_BOUNDS (phi <= 0.5, rho <= 0.999, sigma >= 0.01, p_bar <= 5)
  project : the project's Full BEGE bounds (phi <= 2, rho < 1, sigma in [1e-5, 2], p_bar <= 10)

Starts are the first ``n`` starts of run_estimation_test.py, mapped to the
pipeline's parameter order and clipped to each bound set. Final points are
also evaluated under the project's likelihood (backcast first state, floor).
"""

from __future__ import annotations

import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import OUTPUT_DIR, bege_current, new_logpdf
import run_estimation_test as E

TIME_CAP_SECONDS = 900.0
SHIPPED = tuple((0.0, 0.0) if i == 0 else b for i, b in enumerate(bege_current.DEFAULT_BOUNDS))
PROJECT = ((0.0, 0.0), (1e-8, 10.0), (1e-5, 2.0), (0.0, 0.999999), (1e-8, 10.0), (1e-5, 2.0), (0.0, 0.999999),
           (0.0, 2.0), (0.0, 2.0), (0.0, 2.0), (0.0, 2.0))
BOUND_SETS = {"shipped": SHIPPED, "project": PROJECT}


def to_pipeline(theta):
    """Project order -> pipeline order (mu, p_bar, sigma_p, rho_p, n_bar, sigma_n, rho_n, phi_p+, phi_p-, phi_n+, phi_n-)."""
    p0, n0, rho_p, rho_n, ppp, ppm, pnp, pnm, sp, sn = theta
    return np.array([0.0, p0, sp, rho_p, n0, sn, rho_n, ppp, ppm, pnp, pnm])


def to_project(x):
    mu, p_bar, sp, rho_p, n_bar, sn, rho_n, ppp, ppm, pnp, pnm = x
    return np.array([p_bar, n_bar, rho_p, rho_n, ppp, ppm, pnp, pnm, sp, sn])


def run_one(task):
    bound_name, start_id, theta = task
    bounds = BOUND_SETS[bound_name]
    start = np.clip(to_pipeline(theta), [b[0] for b in bounds], [b[1] for b in bounds])
    model = bege_current.BEGEModel()
    t0 = time.perf_counter()

    class Timeout(Exception):
        pass

    original = model.log_likelihood_and_score

    def timed(returns, params):
        if time.perf_counter() - t0 > TIME_CAP_SECONDS:
            raise Timeout
        return original(returns, params)

    object.__setattr__(model, "log_likelihood_and_score", timed)
    row = {"bounds": bound_name, "start_id": start_id}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = bege_current.estimate_bege(E.Y, start, model=model, bounds=bounds)
        x = fit.parameters
        row.update({"message": str(fit.optimizer_result.message), "success": bool(fit.optimizer_result.success),
                    "nit": int(fit.optimizer_result.nit), "nfev": int(fit.optimizer_result.nfev),
                    "loglik_pipeline": fit.log_likelihood})
    except Timeout:
        x, row["message"], row["loglik_pipeline"] = start, "timeout", np.nan
    except Exception as exc:  # noqa: BLE001 - recorded as a failure
        x, row["message"], row["loglik_pipeline"] = start, f"error: {type(exc).__name__}: {exc}", np.nan
    row["seconds"] = time.perf_counter() - t0
    theta_hat = to_project(x)
    row["stable_project"] = E._feasible(theta_hat)
    row["loglik_project_convention"] = E.loglik(theta_hat, new_logpdf)
    row.update({f"param_{k}": float(v) for k, v in zip(E.NAMES, theta_hat)})
    return row


def main():
    n_starts = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    rng = np.random.default_rng(E.MASTER_SEED)
    starts = [E.sample_start(rng) for _ in range(n_starts)]
    tasks = [(b, i, s) for i, s in enumerate(starts) for b in BOUND_SETS]
    with Pool(int(os.environ.get("NSLOTS", "1"))) as pool:
        rows = pool.map(run_one, tasks, chunksize=1)
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_DIR / "shipped_pipeline_runs.csv", index=False, float_format="%.12g")
    print(out.groupby("bounds")[["loglik_pipeline", "loglik_project_convention", "seconds"]].describe().T)


if __name__ == "__main__":
    main()
