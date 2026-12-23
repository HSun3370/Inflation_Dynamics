"""High-precision reference values for every test point (run on the CBS Grid).

Outputs
  outputs/reference_points.csv   reference log density, quadrature error
                                  estimate, and (on a subset) mpmath.hyperu
  outputs/reference_scores.csv   reference partial derivatives
                                  (x, p, n, sigma_p, sigma_n) by central
                                  differences inside 40-digit arithmetic

Uses NSLOTS worker processes (1 if unset).
"""

from __future__ import annotations

import os
import time
from multiprocessing import Pool

import mpmath as mp
import numpy as np
import pandas as pd

from common import OUTPUT_DIR
from reference_density import REFERENCE_DPS, hyperu_logpdf_scalar, mp_logpdf, reference_logpdf_scalar

KEY = ["x", "p", "n", "sigma_p", "sigma_n"]
HYPERU_SUBSET_FRACTION = 0.05


def _ref_task(args):
    x, p, n, sp, sn, want_hyperu = args
    start = time.perf_counter()
    try:
        value, rel = reference_logpdf_scalar(x, p, n, sp, sn, return_error=True)
    except Exception:  # noqa: BLE001 - recorded, not hidden
        value, rel = np.nan, np.nan
    seconds = time.perf_counter() - start
    hyp = np.nan
    if want_hyperu:
        try:
            hyp = hyperu_logpdf_scalar(x, p, n, sp, sn)
        except Exception:  # noqa: BLE001
            hyp = np.nan
    return value, rel, seconds, hyp


def _score_task(args):
    x, p, n, sp, sn = args
    out = np.full(5, np.nan)
    try:
        with mp.workdps(REFERENCE_DPS):
            theta = [mp.mpf(float(v)) for v in (x, p, n, sp, sn)]
            for j in range(5):
                h = mp.mpf("1e-12") * max(mp.mpf(1), abs(theta[j]))
                up = list(theta)
                dn = list(theta)
                up[j] += h
                dn[j] -= h
                out[j] = float((mp_logpdf(*up)[0] - mp_logpdf(*dn)[0]) / (2 * h))
    except Exception:  # noqa: BLE001
        pass
    return out


def main():
    workers = int(os.environ.get("NSLOTS", "1"))
    points = pd.read_csv(OUTPUT_DIR / "points.csv")  # default parser: run_density_tests.load_points relies on it
    unique = points[KEY].drop_duplicates().reset_index(drop=True)
    rng = np.random.default_rng(7)
    pointwise_keys = set(map(tuple, points.loc[points.experiment == "pointwise", KEY].to_numpy()))
    want = rng.uniform(size=len(unique)) < HYPERU_SUBSET_FRACTION
    want |= np.array([tuple(r) in pointwise_keys for r in unique[KEY].to_numpy()])
    tasks = [(*row, bool(w)) for row, w in zip(unique[KEY].to_numpy(), want)]
    print(f"{len(tasks)} unique reference points, {int(want.sum())} with hyperu cross-check, {workers} workers", flush=True)

    start = time.time()
    with Pool(workers) as pool:
        results = pool.map(_ref_task, tasks, chunksize=8)
    unique["reference"] = [r[0] for r in results]
    unique["reference_rel_error"] = [r[1] for r in results]
    unique["reference_seconds"] = [r[2] for r in results]
    unique["hyperu_check"] = [r[3] for r in results]
    unique.to_csv(OUTPUT_DIR / "reference_points.csv", index=False, float_format="%.17g")
    print(f"reference points done in {time.time() - start:.1f}s", flush=True)

    score = pd.read_csv(OUTPUT_DIR / "score_points.csv")
    start = time.time()
    with Pool(workers) as pool:
        grads = pool.map(_score_task, [tuple(r) for r in score[KEY].to_numpy()], chunksize=2)
    grads = np.vstack(grads)
    for j, name in enumerate(["d_x", "d_p", "d_n", "d_sigma_p", "d_sigma_n"]):
        score[f"ref_{name}"] = grads[:, j]
    score.to_csv(OUTPUT_DIR / "reference_scores.csv", index=False, float_format="%.17g")
    print(f"reference scores done in {time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
