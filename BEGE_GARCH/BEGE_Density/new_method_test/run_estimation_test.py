"""Estimation test: does the new density (and its analytical score) estimate BEGE better?

Model: Full BEGE with the Constant mean (u_t = pi_t - SPF_t, no mean
parameters) on the canonical 2026-10-20 quarterly vintage (230 obs). The
likelihood follows the project's canonical settings exactly
(BEGE_GARCH.BEGE_FullGJR_MLE): parameter order
[p0, n0, rho_p, rho_n, phi_p+, phi_p-, phi_n+, phi_n-, sigma_p, sigma_n],
production bounds, stability constraints rho + (phi+ + phi-)/2 < 1 - 1e-6,
backcast first state p_1 = p0 / (1 - rho_p - (phi_p+ + phi_p-)/2), shape floor
1e-4, and README random-start draws. Only the density/gradient differ:

  A  production : stabilized density, SLSQP with finite-difference gradient
  B  new_fd     : new density,        SLSQP with finite-difference gradient
  C  new_score  : new density,        SLSQP with the analytical score

All three run from the same starts. Every final point is rescored with the
new density, which matches the 40-digit reference (see the density tests).

Usage: python run_estimation_test.py [n_starts]   (uses NSLOTS workers)
"""

from __future__ import annotations

import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from common import OUTPUT_DIR, PROJECT_ROOT, load_current_quarterly_sample, new_logpdf, new_logpdf_with_partials, \
    stabilized_logpdf

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]

NAMES = ["p0", "n0", "rho_p", "rho_n", "phi_p_plus", "phi_p_minus", "phi_n_plus", "phi_n_minus", "sigma_p", "sigma_n"]
BOUNDS = [(0.0, 10.0)] * 2 + [(0.0, 1.0)] * 2 + [(0.0, 2.0)] * 4 + [(1e-5, 2.0)] * 2
FLOOR_EPS = 1e-6
SHAPE_FLOOR = 1e-4
BIG_PENALTY = 1e12
MAXITER = 800
FTOL = 1e-8
TIME_CAP_SECONDS = 900.0
METHODS = ("production", "new_fd", "new_score")
MASTER_SEED = 20261219

Y = load_current_quarterly_sample()["SPF_shock"].to_numpy(float)


@njit(cache=True)
def _shape_filter(r, cont, rho, phi_plus, phi_minus, sigma, floor):
    """Production recursion and its sensitivities to (cont, rho, phi+, phi-, sigma)."""
    t_count = r.shape[0]
    s = np.empty(t_count)
    ds = np.zeros((t_count, 5))
    denom = 1.0 - rho - 0.5 * (phi_plus + phi_minus)
    if denom <= 1e-12:
        s[0] = floor
    else:
        s0 = cont / denom
        if s0 > floor:
            s[0] = s0
            ds[0, 0] = 1.0 / denom
            ds[0, 1] = cont / denom**2
            ds[0, 2] = 0.5 * cont / denom**2
            ds[0, 3] = 0.5 * cont / denom**2
        else:
            s[0] = floor
    inv = 1.0 / (2.0 * sigma * sigma)
    for t in range(1, t_count):
        positive = r[t - 1] > 0.0
        phi = phi_plus if positive else phi_minus
        sq = r[t - 1] * r[t - 1]
        val = cont + rho * s[t - 1] + phi * sq * inv
        if val > floor:
            s[t] = val
            for j in range(5):
                ds[t, j] = rho * ds[t - 1, j]
            ds[t, 0] += 1.0
            ds[t, 1] += s[t - 1]
            if positive:
                ds[t, 2] += sq * inv
            else:
                ds[t, 3] += sq * inv
            ds[t, 4] -= phi * sq / sigma**3
        else:
            s[t] = floor
    return s, ds


def _feasible(theta) -> bool:
    p0, n0, rho_p, rho_n, ppp, ppm, pnp, pnm, sp, sn = theta
    return (np.all(np.isfinite(theta))
            and rho_p + 0.5 * (ppp + ppm) < 1.0 - FLOOR_EPS
            and rho_n + 0.5 * (pnp + pnm) < 1.0 - FLOOR_EPS)


def paths(theta, with_sensitivities=False):
    p0, n0, rho_p, rho_n, ppp, ppm, pnp, pnm, sp, sn = map(float, theta)
    p, dp = _shape_filter(Y, p0, rho_p, ppp, ppm, sp, SHAPE_FLOOR)
    n, dn = _shape_filter(Y, n0, rho_n, pnp, pnm, sn, SHAPE_FLOOR)
    if with_sensitivities:
        return p, n, dp, dn
    return p, n


def loglik(theta, density) -> float:
    if not _feasible(theta):
        return -BIG_PENALTY
    p, n = paths(theta)
    with np.errstate(all="ignore"):
        val = float(np.sum(density(Y, p, n, float(theta[8]), float(theta[9]))))
    return val if np.isfinite(val) else -BIG_PENALTY


def loglik_and_score(theta):
    if not _feasible(theta):
        return -BIG_PENALTY, np.zeros(10)
    p, n, dp, dn = paths(theta, with_sensitivities=True)
    with np.errstate(all="ignore"):
        ld, part = new_logpdf_with_partials(Y, p, n, float(theta[8]), float(theta[9]))
    if not (np.all(np.isfinite(ld)) and np.all(np.isfinite(part))):
        return -BIG_PENALTY, np.zeros(10)
    g = np.zeros(10)
    # p-process parameters: p0, rho_p, phi_p+, phi_p-, sigma_p
    gp = part[:, 1] @ dp
    gn = part[:, 2] @ dn
    g[[0, 2, 4, 5, 8]] += gp
    g[[1, 3, 6, 7, 9]] += gn
    g[8] += part[:, 3].sum()
    g[9] += part[:, 4].sum()
    return float(ld.sum()), g


def sample_start(rng) -> np.ndarray:
    """README random-start draws for Full BEGE."""
    out = np.empty(10)
    out[0], out[1] = rng.uniform(0.0, 10.0, 2)
    for rho_i, plus_i, minus_i in ((2, 4, 5), (3, 6, 7)):
        rho = rng.uniform(0.0, 1.0 - FLOOR_EPS)
        cap = 1.0 - FLOOR_EPS - rho
        while True:
            a, b = rng.uniform(0.0, min(1.0, cap), 2)
            if a + b < cap:
                break
        out[rho_i], out[plus_i], out[minus_i] = rho, 2 * a, 2 * b
    out[8], out[9] = rng.uniform(1e-5, 2.0, 2)
    return out


CONSTRAINTS = [
    {"type": "ineq", "fun": lambda t: 1.0 - FLOOR_EPS - (t[2] + 0.5 * (t[4] + t[5])),
     "jac": lambda t: np.array([0, 0, -1, 0, -0.5, -0.5, 0, 0, 0, 0], float)},
    {"type": "ineq", "fun": lambda t: 1.0 - FLOOR_EPS - (t[3] + 0.5 * (t[6] + t[7])),
     "jac": lambda t: np.array([0, 0, 0, -1, 0, 0, -0.5, -0.5, 0, 0], float)},
]


class _Timeout(Exception):
    pass


def run_one(task):
    method, start_id, start = task
    density = stabilized_logpdf if method == "production" else new_logpdf
    t0 = time.perf_counter()
    evals = {"f": 0, "g": 0}
    best = {"f": np.inf, "x": start.copy()}

    def guard():
        if time.perf_counter() - t0 > TIME_CAP_SECONDS:
            raise _Timeout

    def fun(theta):
        guard()
        evals["f"] += 1
        val = -loglik(theta, density)
        if val < best["f"]:
            best["f"], best["x"] = val, theta.copy()
        return val

    def fun_and_jac(theta):
        guard()
        evals["f"] += 1
        evals["g"] += 1
        ll, g = loglik_and_score(theta)
        if -ll < best["f"]:
            best["f"], best["x"] = -ll, theta.copy()
        return -ll, -g

    status, message, success, nit = -1, "", False, 0
    x = start
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if method == "new_score":
                res = minimize(fun_and_jac, start, jac=True, method="SLSQP", bounds=BOUNDS,
                               constraints=CONSTRAINTS, options={"maxiter": MAXITER, "ftol": FTOL})
            else:
                # production: SLSQP with its default finite-difference gradient
                cons = [{"type": c["type"], "fun": c["fun"]} for c in CONSTRAINTS]
                res = minimize(fun, start, method="SLSQP", bounds=BOUNDS, constraints=cons,
                               options={"maxiter": MAXITER, "ftol": FTOL})
        x, status, message, success, nit = res.x, int(res.status), str(res.message), bool(res.success), int(res.nit)
    except _Timeout:
        x, message = best["x"], "timeout"
    seconds = time.perf_counter() - t0
    p, n = paths(x)
    row = {
        "method": method,
        "start_id": start_id,
        "success": success,
        "status": status,
        "message": message,
        "nit": nit,
        "nfev_density": evals["f"],
        "seconds": seconds,
        "objective_loglik": loglik(x, density),
        "loglik_new": loglik(x, new_logpdf),
        "loglik_stabilized": loglik(x, stabilized_logpdf),
        "feasible": _feasible(x),
        "max_total_shape": float(np.max(p + n)),
        "min_shape": float(min(p.min(), n.min())),
    }
    row.update({f"param_{k}": float(v) for k, v in zip(NAMES, x)})
    row.update({f"start_{k}": float(v) for k, v in zip(NAMES, start)})
    return row


def production_benchmark() -> dict:
    """Best stored Full BEGE / Constant-mean estimate from the 10,000-start production search."""
    df = pd.read_csv(PROJECT_ROOT / "BEGE_GARCH" / "Full_BEGE" / "results" / "by_mean" / "constant.csv")
    best = df.loc[df["loglik"].idxmax()]
    theta = np.array([best[f"param_{k}"] for k in
                      ["p0", "n0", "rho_p", "rho_n", "phi_p_plus", "phi_p_minus", "phi_n_plus", "phi_n_minus",
                       "sigma_p", "sigma_n"]], float)
    return {"rows": int(len(df)), "stored_loglik": float(best["loglik"]), "loglik_new": loglik(theta, new_logpdf),
            "loglik_stabilized": loglik(theta, stabilized_logpdf), "seed": int(best["seed"]),
            "draw": int(best["draw"])}


def gradient_check(n_points=5, seed=1):
    """Analytical score vs central differences of the new-density likelihood."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_points):
        theta = sample_start(rng)
        theta[8:] = rng.uniform(0.2, 1.0, 2)
        _, g = loglik_and_score(theta)
        fd = np.empty(10)
        for j in range(10):
            h = 1e-6 * max(1.0, abs(theta[j]))
            up, dn = theta.copy(), theta.copy()
            up[j] += h
            dn[j] -= h
            fd[j] = (loglik(up, new_logpdf) - loglik(dn, new_logpdf)) / (2 * h)
        rows.append(float(np.max(np.abs(g - fd) / np.maximum(1.0, np.abs(fd)))))
    return rows


def main():
    n_starts = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    workers = int(os.environ.get("NSLOTS", "1"))
    rng = np.random.default_rng(MASTER_SEED)
    starts = [sample_start(rng) for _ in range(n_starts)]
    print("gradient check (max rel. error per point):", gradient_check(), flush=True)
    bench = production_benchmark()
    print("production benchmark:", bench, flush=True)
    tasks = [(m, i, s) for i, s in enumerate(starts) for m in METHODS]
    t0 = time.time()
    with Pool(workers) as pool:
        rows = pool.map(run_one, tasks, chunksize=1)
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_DIR / "estimation_runs.csv", index=False, float_format="%.12g")
    pd.Series(bench).to_csv(OUTPUT_DIR / "estimation_benchmark.csv", header=False)
    print(f"{len(tasks)} runs in {time.time() - t0:.1f}s", flush=True)
    print(out.groupby("method")[["loglik_new", "seconds", "nfev_density"]].describe().T, flush=True)


if __name__ == "__main__":
    main()
