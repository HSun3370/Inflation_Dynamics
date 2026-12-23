"""Shared inputs and evaluator wrappers for the new-method density tests.

Inputs reproduce the BEGE Density section of the report exactly:

* the 215-observation 1969Q2--2022Q4 effective sample (2023 vintage) used by
  the density-evaluator accuracy check (AGENTS.md), read from the repository
  history at commit ``6403755`` where the section's diagnostics were generated;
* the BadGood BEGE estimates stored at that commit, including the rows whose
  closed-form likelihoods were spuriously large.

Nothing here modifies production code or data.
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

TEST_DIR = Path(__file__).resolve().parent
DENSITY_DIR = TEST_DIR.parent
PROJECT_ROOT = DENSITY_DIR.parents[1]
NEW_PACKAGE_SRC = DENSITY_DIR / "Justin_Code" / "src"
OUTPUT_DIR = TEST_DIR / "outputs"
FIGURE_DIR = TEST_DIR / "figures"
REPORT_OUTPUTS = DENSITY_DIR / "outputs"
DIAGNOSTIC_COMMIT = "6403755"

# Keep Numba's on-disk cache out of the coauthor's source folder.
os.environ.setdefault(
    "NUMBA_CACHE_DIR",
    str(Path(os.environ.get("TMPDIR", "/tmp")) / f"numba_cache_{os.getuid()}"),
)
for path in (str(PROJECT_ROOT), str(NEW_PACKAGE_SRC)):
    if path not in sys.path:
        sys.path.insert(0, path)

import bege_current  # noqa: E402  (coauthor's package under test)
from BEGE_GARCH.BEGE_Density import BEGE_density as stabilized_module  # noqa: E402
from BEGE_GARCH.BEGE_Density import BEGE_density_Justin as old_closed_form_module  # noqa: E402
from BEGE_GARCH.BEGE_Density.BEGE_density_Numerical_Integration import (  # noqa: E402
    loglikedgam_constant as numerical_constant,
)


# --------------------------------------------------------------------------
# Data and stored estimates from the repository history
# --------------------------------------------------------------------------

def _git_blob(path: str, commit: str = DIAGNOSTIC_COMMIT) -> bytes:
    return subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "show", f"{commit}:{path}"],
        check=True,
        capture_output=True,
    ).stdout


def load_density_sample() -> pd.DataFrame:
    """1969Q2--2022Q4 quarterly effective sample (215 obs, 2023 vintage)."""
    data = pd.read_pickle(io.BytesIO(_git_blob("DataSummary/Aggregate_CPI_inflation_Quarterly.pkl")))
    if len(data) != 215 or str(data.index.min()) != "1969Q2" or str(data.index.max()) != "2022Q4":
        raise RuntimeError("Unexpected density-check sample; expected 215 obs, 1969Q2--2022Q4.")
    return data


def load_current_quarterly_sample() -> pd.DataFrame:
    """Canonical 2026-10-20 vintage quarterly sample (230 obs), for estimation tests."""
    data = pd.read_pickle(PROJECT_ROOT / "DataSummary" / "Aggregate_CPI_inflation_Quarterly.pkl")
    if len(data) != 230:
        raise RuntimeError("Unexpected current-vintage sample size; expected 230 observations.")
    return data


def load_old_badgood_estimates() -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(_git_blob("BEGE_GARCH/BadGood_BEGE/results/all_estimations.csv")))


def arx11_ols_residuals(data: pd.DataFrame) -> np.ndarray:
    """ARX(1,1) OLS residuals, identical to BEGE_density_audit.arx11_residuals."""
    y = data["Inflation"].to_numpy(float)
    x = np.column_stack([np.ones(len(data)), data["Inflation_lag_1"].to_numpy(float), data["SPF"].to_numpy(float)])
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    return y - x @ coef


def old_mean_residuals(data: pd.DataFrame, row: pd.Series) -> np.ndarray:
    """Residuals u_t = pi_t - hat(pi)_t for a stored BadGood row (old mean functions)."""
    mean_type = row["mean_type"]
    y = data["Inflation"].to_numpy(float)
    if mean_type == "constant":
        return data["SPF_shock"].to_numpy(float)
    c, rho_1, phi_1 = float(row.param_c), float(row.param_rho_1), float(row.param_phi_1)
    pred = c + rho_1 * data["Inflation_lag_1"].to_numpy(float) + phi_1 * data["SPF"].to_numpy(float)
    if mean_type in ("ARX(2,1)", "ARX(2,2)"):
        pred = pred + float(row.param_rho_2) * data["Inflation_lag_2"].to_numpy(float)
    if mean_type == "ARX(2,2)":
        pred = pred + float(row.param_phi_2) * data["SPF_lag_1"].to_numpy(float)
    return y - pred


def gjr_shape_path(resids, cont, rho, phi_plus, phi_minus, sigma, initial_state=None, floor=1e-4):
    """Production GJR shape recursion (BEGE_GARCH.gjr_recursion), in plain NumPy."""
    r = np.asarray(resids, float)
    s = np.empty(r.size)
    if initial_state is not None and np.isfinite(initial_state) and initial_state > 0:
        s0 = float(initial_state)
    else:
        denom = 1.0 - rho - 0.5 * (phi_plus + phi_minus)
        s0 = floor if denom <= 1e-12 else cont / denom
    s[0] = max(s0, floor)
    inv = 1.0 / (2.0 * sigma * sigma)
    for t in range(1, r.size):
        phi = phi_plus if r[t - 1] > 0.0 else phi_minus
        s[t] = max(cont + rho * s[t - 1] + phi * r[t - 1] ** 2 * inv, floor)
    return s


def badgood_paths(data: pd.DataFrame, row: pd.Series):
    """Residuals, shape paths and scales for a stored BadGood row."""
    u = old_mean_residuals(data, row)
    sp, sn = float(row.param_sigma_p), float(row.param_sigma_n)
    init_p = row.get("recursion_init_p", np.nan)
    init_n = row.get("recursion_init_n", np.nan)
    p = gjr_shape_path(u, row.param_p0, row.param_rho_p, row.param_phi_p, row.param_phi_p, sp, init_p)
    n = gjr_shape_path(u, row.param_n0, row.param_rho_n, row.param_phi_n, row.param_phi_n, sn, init_n)
    return u, p, n, sp, sn


def find_badgood_row(table: pd.DataFrame, mean_type: str, seed: int, draw: int) -> pd.Series:
    hit = table[(table.mean_type == mean_type) & (table.seed == seed) & (table.draw == draw)]
    if len(hit) != 1:
        raise KeyError(f"Expected one stored BadGood row for {mean_type}, seed {seed}, draw {draw}.")
    return hit.iloc[0]


# --------------------------------------------------------------------------
# Evaluators under test (all return pointwise log densities)
# --------------------------------------------------------------------------

def new_logpdf(x, p, n, sp, sn, route_tracker=None):
    return np.asarray(bege_current.bege_logpdf(x, p, n, float(sp), float(sn), route_tracker=route_tracker), float)


def new_logpdf_with_partials(x, p, n, sp, sn):
    return bege_current.bege_logpdf_with_partials(x, p, n, float(sp), float(sn))


def stabilized_logpdf(x, p, n, sp, sn):
    """Current production evaluator (BEGE_density.py, default settings)."""
    return np.asarray(stabilized_module.BEGE_stabilized_log_density(x, p, n, sp, sn), float)


def old_closed_form_logpdf(x, p, n, sp, sn):
    """Justin's original closed form (BEGE_density_Justin.py), as in the report."""
    with np.errstate(all="ignore"):
        return np.asarray(old_closed_form_module.BEGE_log_density(x, p, n, sp, sn, hyperu_method="scipy"), float)


def saddlepoint_logpdf(x, p, n, sp, sn):
    x, p, n = np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)), np.asarray(p, float), np.asarray(n, float))
    return stabilized_module._bege_saddlepoint_log_density(x, p, n, np.full(x.shape, sp), np.full(x.shape, sn))


def gaussian_logpdf(x, p, n, sp, sn):
    x, p, n = np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)), np.asarray(p, float), np.asarray(n, float))
    return stabilized_module._bege_normal_log_density(x, p, n, sp, sn)


def numerical_logpdf(x, p, n, sp, sn, npoints):
    """Report's convolution integration (constant shapes only)."""
    return np.asarray(numerical_constant(x, float(p), float(n), sp, sn, npoints=int(npoints)), float).ravel()


METHODS = {
    "new": new_logpdf,
    "stabilized": stabilized_logpdf,
    "old_closed_form": old_closed_form_logpdf,
    "saddlepoint": saddlepoint_logpdf,
    "gaussian": gaussian_logpdf,
}

METHOD_LABELS = {
    "reference": "Reference (40-digit)",
    "new": "New (Justin_Code)",
    "stabilized": "Stabilized (current)",
    "old_closed_form": "Old closed-form",
    "saddlepoint": "Saddlepoint",
    "gaussian": "Gaussian",
}


def safe_sum(values) -> float:
    arr = np.asarray(values, float)
    if arr.size and np.all(np.isfinite(arr)):
        return float(arr.sum())
    if np.any(np.isposinf(arr)):
        return float("inf")
    if np.any(np.isneginf(arr)):
        return float("-inf")
    return float("nan")


def time_call(func, repeats=7, min_seconds=0.2):
    """Median wall time per call over repeated batches (after one warm-up call)."""
    func()
    samples = []
    for _ in range(repeats):
        count = 0
        start = time.perf_counter()
        while True:
            func()
            count += 1
            elapsed = time.perf_counter() - start
            if elapsed >= min_seconds / repeats or count >= 1000:
                break
        samples.append(elapsed / count)
    return float(np.median(samples))
