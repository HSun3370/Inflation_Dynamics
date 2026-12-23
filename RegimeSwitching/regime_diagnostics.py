"""Reporting diagnostics for the regime-switching estimates (no estimation).

- Search hits: the number of initial starts whose admissible optimum lies within
  SEARCH_HIT_TOL of the reported log likelihood.
- Nesting: specification A nests B when B is A with fewer regimes, fewer
  switching coefficients, or fewer mean regressors. At a global maximum
  ln L(A) >= ln L(B), so a reported violation would reveal a local optimum.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from regime_moments import stationary_probabilities

SEARCH_HIT_TOL = 1e-3
NESTING_TOL = 1e-3
# Fixed means (no estimated mean coefficients) are the ARX means with every
# coefficient fixed: SPF forecast has alpha=rho=0 and a unit SPF loading, Zero has all zero.
FIXED_MEANS = {"Constant", "Zero"}
ARX_ORDER = {"ARX(1,1)": 1, "ARX(2,1)": 2, "ARX(2,2)": 3}


def transition_summary(result) -> pd.DataFrame:
    """Row-stochastic Pi (rows S_t), unconditional probabilities, expected durations."""
    p = np.asarray(result.regime_transition[:, :, 0], dtype=float).T
    stay = np.diag(p)
    duration = np.where(stay < 1.0, 1.0 / np.maximum(1.0 - stay, 1e-300), np.inf)
    return pd.DataFrame({"stationary": stationary_probabilities(p), "duration": duration})


def _passed(value) -> bool:
    return value is True or str(value).strip().upper() in {"Y", "TRUE"}


def search_hits(results_df: pd.DataFrame, attempts_df: pd.DataFrame | None) -> pd.DataFrame:
    """Admissible starts and starts that reached the reported optimum, per specification."""
    rows = []
    for _, row in results_df.iterrows():
        hits = valid = np.nan
        if attempts_df is not None and not attempts_df.empty:
            g = attempts_df[attempts_df["model_label"] == row["model_label"]]
            ok = g[g["checks_passed"].map(_passed)]
            llf = pd.to_numeric(ok["llf"], errors="coerce")
            valid = int(len(ok))
            hits = int((np.abs(llf - float(row["llf"])) <= SEARCH_HIT_TOL).sum())
        rows.append({"model_label": row["model_label"], "valid_starts": valid, "search_hits": hits})
    return pd.DataFrame(rows)


def _switch_level(row) -> int:
    """0: only the volatility switches; 1: also intercept and AR; 2: all mean coefficients."""
    if str(row["switching_ar"]) != "Y":
        return 0
    return 2 if str(row["switching_spf"]) == "Y" else 1


def _mean_nests(a: str, b: str) -> bool:
    if a == b:
        return True
    if b in FIXED_MEANS:
        return a in ARX_ORDER
    return a in ARX_ORDER and b in ARX_ORDER and ARX_ORDER[a] >= ARX_ORDER[b]


def nests(a, b) -> bool:
    """True when specification b is a restriction of specification a (a != b)."""
    return (str(a["model_label"]) != str(b["model_label"])
            and str(a["error_distribution"]) == str(b["error_distribution"])
            and str(a["switching_distribution"]) == str(b["switching_distribution"])
            and int(a["k_regimes"]) >= int(b["k_regimes"])
            and _mean_nests(str(a["mean_process"]), str(b["mean_process"]))
            and _switch_level(a) >= _switch_level(b))


def nesting_check(reported: pd.DataFrame) -> tuple[int, list[tuple[str, str, float]]]:
    """Number of nested pairs and the pairs in which the larger model has the lower likelihood."""
    pairs, violations = 0, []
    rows = [r for _, r in reported.iterrows()]
    for a in rows:
        for b in rows:
            if nests(a, b):
                pairs += 1
                gap = float(b["llf"]) - float(a["llf"])
                if gap > NESTING_TOL:
                    violations.append((str(a["model_label"]), str(b["model_label"]), gap))
    return pairs, violations


def parameter_count(row) -> int:
    return int(round((float(row["aic"]) + 2.0 * float(row["llf"])) / 2.0))
