"""Build every evaluation point used by the density tests.

Writes ``outputs/points.csv`` (one row per (experiment, case, observation))
and ``outputs/score_points.csv`` (points for the analytical-score check).
The reference job evaluates the high-precision density at each unique point.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import (
    OUTPUT_DIR,
    REPORT_OUTPUTS,
    arx11_ols_residuals,
    badgood_paths,
    find_badgood_row,
    load_density_sample,
    load_old_badgood_estimates,
)

# Threshold experiment: the report's c grid plus larger c that push total
# shape into the thousands (near-Gaussian regime).
EXTRA_SCALE_C = [2.5, 3.0, 5.0, 10.0, 20.0]
STRESS_POINTS = 3000
SCORE_POINTS = 400
SEED = 20261219


def _frame(experiment, case, x, p, n, sp, sn, **extra):
    x, p, n = np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)), np.asarray(p, float), np.asarray(n, float))
    df = pd.DataFrame(
        {
            "experiment": experiment,
            "case": case,
            "obs": np.arange(x.size),
            "x": x.ravel(),
            "p": p.ravel(),
            "n": n.ravel(),
            "sigma_p": float(sp),
            "sigma_n": float(sn),
        }
    )
    for key, value in extra.items():
        df[key] = value
    return df


def threshold_scales() -> list[float]:
    stored = pd.read_csv(REPORT_OUTPUTS / "BEGE_density_saddlepoint_threshold_experiment.csv")
    return sorted(set(stored["scale_c"].astype(float).tolist()) | set(EXTRA_SCALE_C))


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    data = load_density_sample()
    resid = arx11_ols_residuals(data)
    frames = []

    # 1) report's five fixed-shape sets on ARX(1,1) residuals
    reps = pd.read_csv(REPORT_OUTPUTS / "BEGE_density_representative_sets.csv")
    for _, r in reps.iterrows():
        frames.append(_frame("fixed_sets", r["set"], resid, r.p, r.n, r.sigma_p, r.sigma_n))

    # 2) report's shape-tail consistency grid
    cons = pd.read_csv(REPORT_OUTPUTS / "BEGE_density_consistency.csv")
    base = pd.read_csv(REPORT_OUTPUTS / "BEGE_density_shape_ranges.csv").iloc[0]
    for _, r in cons.iterrows():
        frames.append(
            _frame("consistency", f"{r.vary}={r.value:.6g}", resid, r.p, r.n, base.sigma_p_median, base.sigma_n_median,
                   vary=r.vary, value=float(r.value))
        )

    # 3) variance-preserving rescaling of the seed 45 / draw 25 ARX(2,1) path
    table = load_old_badgood_estimates()
    row = find_badgood_row(table, "ARX(2,1)", 45, 25)
    u, p, n, sp, sn = badgood_paths(data, row)
    for c in threshold_scales():
        frames.append(_frame("threshold", f"c={c:.6g}", u, c * p, c * n, sp / np.sqrt(c), sn / np.sqrt(c), scale_c=c))

    # 4) the eight stored rows with spurious likelihoods
    rows = pd.read_csv(REPORT_OUTPUTS / "BEGE_density_gigantic_loglik_row_diagnostics.csv")
    for _, rr in rows.iterrows():
        row = find_badgood_row(table, rr.mean_type, int(rr.seed), int(rr.draw))
        u, p, n, sp, sn = badgood_paths(data, row)
        frames.append(
            _frame("gigantic_rows", f"{rr.mean_type}|{int(rr.seed)}|{int(rr.draw)}", u, p, n, sp, sn,
                   stored_loglik=float(rr.stored_job_loglik))
        )

    # 5) pointwise worst observations
    pts = pd.read_csv(REPORT_OUTPUTS / "BEGE_density_gigantic_loglik_point_diagnostics.csv")
    for i, r in pts.iterrows():
        df = _frame("pointwise", f"{r.mean_type}|{int(r.seed)}|{int(r.draw)}|{int(r.observation)}",
                    r.residual, r.p_t, r.n_t, r.sigma_p, r.sigma_n)
        df["obs"] = int(r.observation)
        frames.append(df)

    # 6) random stress test over a broad parameter box
    rng = np.random.default_rng(SEED)
    k = STRESS_POINTS
    p = 10 ** rng.uniform(-4, 4, k)
    n = 10 ** rng.uniform(-4, 4, k)
    sp = 10 ** rng.uniform(-3, np.log10(2.0), k)
    sn = 10 ** rng.uniform(-3, np.log10(2.0), k)
    sd = np.sqrt(p * sp**2 + n * sn**2)
    z = np.where(rng.uniform(size=k) < 0.75, rng.uniform(-5, 5, k), rng.uniform(-40, 40, k))
    stress = pd.DataFrame(
        {"experiment": "stress", "case": [f"s{i:04d}" for i in range(k)], "obs": 0,
         "x": z * sd, "p": p, "n": n, "sigma_p": sp, "sigma_n": sn, "z": z}
    )
    frames.append(stress)

    points = pd.concat(frames, ignore_index=True)

    # 7) analytical-score check: realistic estimation region
    k = SCORE_POINTS
    p = 10 ** rng.uniform(-3, 3, k)
    n = 10 ** rng.uniform(-3, 3, k)
    sp = 10 ** rng.uniform(-2, np.log10(2.0), k)
    sn = 10 ** rng.uniform(-2, np.log10(2.0), k)
    sd = np.sqrt(p * sp**2 + n * sn**2)
    z = rng.uniform(-6, 6, k)
    score = pd.DataFrame({"case": [f"g{i:03d}" for i in range(k)], "x": z * sd, "p": p, "n": n,
                          "sigma_p": sp, "sigma_n": sn, "z": z})
    return points, score


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    points, score = build()
    points.to_csv(OUTPUT_DIR / "points.csv", index=False, float_format="%.17g")
    score.to_csv(OUTPUT_DIR / "score_points.csv", index=False, float_format="%.17g")
    print(points.groupby("experiment").size())
    print(f"score points: {len(score)}")
