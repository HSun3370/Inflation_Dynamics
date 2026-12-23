from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import re
from typing import Callable

import numpy as np
import pandas as pd

from BEGE_GARCH.full_restrictions import (
    RESTRICTIONS, expand_row, expand_volatility, parameter_names,
)


MEAN_TYPES = ["zero", "constant", "ARX(1,0)", "ARX(1,1)", "ARX(2,0)", "ARX(2,1)", "ARX(2,2)"]
# "zero" (added 2026-11-29) has no conditional mean: inflation itself is the residual,
# pi_{t+1} = u_{t+1}. "constant" anchors the mean at SPF_t, so its residual is pi - SPF.
# Neither has mean parameters; the BEGE estimators treat both through their "constant"
# branch, which takes the supplied series as the residual (see estimator_mean_type).
ESTIMATOR_MEAN_TYPE = {"zero": "constant"}
MEAN_PARAM_NAMES = {
    "zero": [],
    "constant": [],
    "ARX(1,0)": ["c", "rho_1"],
    "ARX(1,1)": ["c", "rho_1", "phi_1"],
    "ARX(2,0)": ["c", "rho_1", "rho_2"],
    "ARX(2,1)": ["c", "rho_1", "rho_2", "phi_1"],
    "ARX(2,2)": ["c", "rho_1", "rho_2", "phi_1", "phi_2"],
}
REPORT_DROP_COLUMNS = {"message"}
# Seed files: draw_<seed>.csv, or draw_<seed>_<means>.csv for a run restricted by BEGE_MEAN_TYPES.
DRAW_FILE_RE = re.compile(r"draw_(\d+)(?:_[A-Za-z0-9]+)?\.csv$")
DEFAULT_HIGH_SHAPE_REFERENCE = 200.0
IMPLAUSIBLY_HIGH_LOGLIK_THRESHOLD = -150.0
BEST_MODELS_PER_REPORT = 1
TOP_MODELS_PER_MEAN = BEST_MODELS_PER_REPORT
SE_REPORTING_ZERO_TOL = 0.5e-4
# Rough standard errors for parameters whose sandwich SE is unavailable (estimate on a
# bound, or not numerically identified): finite-difference step and the likelihood
# drop that defines a one-standard-error half-width.
ROUGH_SE_STEP = 1e-3
ROUGH_SE_LR_DROP = 0.5
ROUGH_SE_NOTE = (
    "\u2020 Rough standard error. The estimate is on the boundary of its admissible range, or its "
    "sandwich standard error is not numerically identified, so the usual normal approximation does "
    "not apply. Method: {methods}."
)
PATH_QUANTILE_LEVELS = (("q05", 0.05), ("median", 0.50), ("q95", 0.95))
PATH_QUANTILE_PREFIXES = (
    "selection_p_t",
    "selection_n_t",
    "selection_cond_var",
    "selection_cond_skewness",
    "selection_cond_excess_kurtosis",
)
MEAN_FILE_STEMS = {
    "zero": "zero",
    "constant": "constant",
    "ARX(1,0)": "ARX_1_0",
    "ARX(1,1)": "ARX_1_1",
    "ARX(2,0)": "ARX_2_0",
    "ARX(2,1)": "ARX_2_1",
    "ARX(2,2)": "ARX_2_2",
}
REPO_ROOT = Path(__file__).resolve().parents[1]
GITHUB_BLOB_BASE = os.environ.get(
    "BEGE_GITHUB_BLOB_BASE",
    "https://github.com/HSun3370/Inflation_Dynamics/blob/main",
)
PARAMETER_LABELS = {
    "c": r"$c$",
    "rho_1": r"$\rho_1$",
    "rho_2": r"$\rho_2$",
    "phi_1": r"$\phi_1$",
    "phi_2": r"$\phi_2$",
    "shape_p": r"$\bar{p}$",
    "shape_n": r"$\bar{n}$",
    "p0": r"$p_0$",
    "n0": r"$n_0$",
    "rho": r"$\rho$",
    "rho_p": r"$\rho_p$",
    "rho_n": r"$\rho_n$",
    "phi_plus": r"$\phi^+$",
    "phi_minus": r"$\phi^-$",
    "phi_p": r"$\phi_p$",
    "phi_n": r"$\phi_n$",
    "phi_p_plus": r"$\phi_p^+$",
    "phi_p_minus": r"$\phi_p^-$",
    "phi_n_plus": r"$\phi_n^+$",
    "phi_n_minus": r"$\phi_n^-$",
    "sigma_p": r"$\sigma_p$",
    "sigma_n": r"$\sigma_n$",
    "omega_p": r"$\omega_p$",
    "omega_n": r"$\omega_n$",
    "beta_p": r"$\beta_p$",
    "beta_n": r"$\beta_n$",
    "alpha_p": r"$\alpha_p$",
    "alpha_n": r"$\alpha_n$",
    "gamma_p": r"$\gamma_p$",
    "gamma_n": r"$\gamma_n$",
}


def model_param_names_for_family(model_family: str) -> list[str]:
    if model_family in RESTRICTIONS:
        return parameter_names(model_family)
    if model_family == "badgood":
        return ["p0", "n0", "rho_p", "rho_n", "phi_p", "phi_n", "sigma_p", "sigma_n"]
    if model_family == "id":
        return ["p0", "n0", "rho_p", "rho_n", "phi_p_plus", "phi_n_minus", "sigma_p", "sigma_n"]
    if model_family == "full":
        return [
            "p0",
            "n0",
            "rho_p",
            "rho_n",
            "phi_p_plus",
            "phi_p_minus",
            "phi_n_plus",
            "phi_n_minus",
            "sigma_p",
            "sigma_n",
        ]
    if model_family == "constant_p":
        return ["p0", "n0", "rho_n", "phi_n_plus", "phi_n_minus", "sigma_p", "sigma_n"]
    if model_family == "constant_n":
        return ["p0", "n0", "rho_p", "phi_p_plus", "phi_p_minus", "sigma_p", "sigma_n"]
    if model_family == "symmetric":
        return ["p0", "n0", "rho", "phi_plus", "phi_minus", "sigma_p", "sigma_n"]
    if model_family == "full_egarch":
        return [
            "omega_p",
            "omega_n",
            "beta_p",
            "beta_n",
            "alpha_p",
            "alpha_n",
            "gamma_p",
            "gamma_n",
            "sigma_p",
            "sigma_n",
        ]
    raise ValueError(f"Unknown model_family {model_family!r}.")


def _resolve_column(df: pd.DataFrame, preferred: str, aliases: tuple[str, ...]) -> str:
    candidates = (preferred, *aliases)
    for col in candidates:
        if col in df.columns:
            return col
    raise KeyError(f"Missing required column. Tried: {candidates}")


def data_frequency() -> str:
    """Sampling frequency of the BEGE run, from BEGE_FREQUENCY (quarterly by default).

    Runners and collectors of one run must see the same value; the submit scripts
    export it into every seed and collector job.
    """
    frequency = os.environ.get("BEGE_FREQUENCY", "quarterly").strip().lower()
    if frequency not in ("quarterly", "monthly"):
        raise ValueError(f"BEGE_FREQUENCY must be 'quarterly' or 'monthly', not {frequency!r}.")
    return frequency


def effective_sample_path(project_root: Path) -> Path:
    return project_root / "DataSummary" / f"Aggregate_CPI_inflation_{data_frequency().capitalize()}.pkl"


def expected_effective_nobs(project_root: Path) -> int:
    """Effective-sample size of the current data vintage at the run's frequency."""
    vintage = json.loads((project_root / "DataSummary" / "data_vintage.json").read_text())
    return vintage[data_frequency()]["nobs"]


def effective_sample_period(project_root: Path | None = None) -> tuple[int, str]:
    """Size and first--last period (e.g. `1969Q2--2026Q3`, `1969M2--2026M9`) of the effective sample."""
    root = Path(__file__).resolve().parents[1] if project_root is None else project_root
    index = pd.read_pickle(effective_sample_path(root)).index
    expected = expected_effective_nobs(root)
    if len(index) != expected:
        raise ValueError(f"Effective sample has {len(index)} observations; data_vintage.json records {expected}.")

    def label(period) -> str:
        period = pd.Period(period)
        return f"{period.year}Q{period.quarter}" if data_frequency() == "quarterly" else f"{period.year}M{period.month}"

    return len(index), f"{label(index[0])}--{label(index[-1])}"


def load_effective_sample(project_root: Path) -> pd.DataFrame:
    data_path = effective_sample_path(project_root)
    if not data_path.exists():
        raise FileNotFoundError(f"Missing effective-sample file: {data_path}")

    df = pd.read_pickle(data_path)
    inflation_col = _resolve_column(df, "Inflation", ("inflation",))
    spf_col = _resolve_column(df, "SPF", ("Forecasted inflation", "forecast", "SPF_t"))

    if "SPF_shock" in df.columns:
        shock = df["SPF_shock"].to_numpy(dtype=float)
    elif "Inflation shock" in df.columns:
        shock = df["Inflation shock"].to_numpy(dtype=float)
    else:
        shock = (df[inflation_col] - df[spf_col]).to_numpy(dtype=float)

    canonical = pd.DataFrame(
        {
            "Inflation": df[inflation_col].to_numpy(dtype=float),
            "SPF": df[spf_col].to_numpy(dtype=float),
            "SPF_shock": shock,
        },
        index=df.index,
    )

    lag_aliases = {
        "Inflation_lag_1": ("Inflation_lag_1", "Inflation.Lag(1)", "Inflation lag 1"),
        "Inflation_lag_2": ("Inflation_lag_2", "Inflation.Lag(2)", "Inflation lag 2"),
        "SPF_lag_1": ("SPF_lag_1", "SPF.lag(1)", "Forecasted inflation lag 1"),
    }
    for canon, aliases in lag_aliases.items():
        for col in aliases:
            if col in df.columns:
                canonical[canon] = df[col].to_numpy(dtype=float)
                break

    return canonical


def build_model_specs(df: pd.DataFrame, include_arx22: bool) -> list[dict]:
    if "Inflation_lag_1" in df.columns:
        x_arx11 = {
            "SPF": df["SPF"].to_numpy(dtype=float),
            "Inflation_lag_1": df["Inflation_lag_1"].to_numpy(dtype=float),
        }
    else:
        x_arx11 = df["SPF"].to_numpy(dtype=float)

    if {"Inflation_lag_1", "Inflation_lag_2"}.issubset(df.columns):
        x_arx21 = {
            "SPF": df["SPF"].to_numpy(dtype=float),
            "Inflation_lag_1": df["Inflation_lag_1"].to_numpy(dtype=float),
            "Inflation_lag_2": df["Inflation_lag_2"].to_numpy(dtype=float),
        }
    else:
        x_arx21 = df["SPF"].to_numpy(dtype=float)

    # Pure AR means need the precomputed inflation lags of the effective sample.
    require_columns(df, ["Inflation_lag_1", "Inflation_lag_2"], "ARX(1,0)/ARX(2,0) mean processes")
    x_arx10 = {"Inflation_lag_1": df["Inflation_lag_1"].to_numpy(dtype=float)}
    x_arx20 = {
        "Inflation_lag_1": df["Inflation_lag_1"].to_numpy(dtype=float),
        "Inflation_lag_2": df["Inflation_lag_2"].to_numpy(dtype=float),
    }

    specs = [
        {"mean_type": "zero", "Y": df["Inflation"].to_numpy(dtype=float), "X": None},
        {"mean_type": "constant", "Y": df["SPF_shock"].to_numpy(dtype=float), "X": None},
        {"mean_type": "ARX(1,0)", "Y": df["Inflation"].to_numpy(dtype=float), "X": x_arx10},
        {"mean_type": "ARX(1,1)", "Y": df["Inflation"].to_numpy(dtype=float), "X": x_arx11},
        {"mean_type": "ARX(2,0)", "Y": df["Inflation"].to_numpy(dtype=float), "X": x_arx20},
        {"mean_type": "ARX(2,1)", "Y": df["Inflation"].to_numpy(dtype=float), "X": x_arx21},
    ]

    if include_arx22:
        if {"Inflation_lag_1", "Inflation_lag_2", "SPF_lag_1"}.issubset(df.columns):
            x_arx22 = {
                "SPF": df["SPF"].to_numpy(dtype=float),
                "Inflation_lag_1": df["Inflation_lag_1"].to_numpy(dtype=float),
                "Inflation_lag_2": df["Inflation_lag_2"].to_numpy(dtype=float),
                "SPF_lag_1": df["SPF_lag_1"].to_numpy(dtype=float),
            }
        else:
            x_arx22 = df["SPF"].to_numpy(dtype=float)
        specs.append({"mean_type": "ARX(2,2)", "Y": df["Inflation"].to_numpy(dtype=float), "X": x_arx22})

    return specs


def require_columns(df: pd.DataFrame, cols: list[str], label: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"{label} requires columns {missing} in the effective sample file.")


def result_to_row(
    result: dict,
    mean_type: str,
    draw: int,
    seed: int,
    random_state: int,
    model_param_names: list[str],
) -> dict:
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "seed": seed,
        "draw": draw,
        "random_state": random_state,
        "mean_type": mean_type,
        "loglik": float(result["loglik"]),
        "AIC": float(result["AIC"]),
        "BIC": float(result["BIC"]),
    }

    opt = result.get("opt")
    row["success"] = bool(getattr(opt, "success", False))
    row["status"] = int(getattr(opt, "status", -1))
    row["message"] = str(getattr(opt, "message", ""))

    params = np.asarray(result.get("params", []), dtype=float)
    ses = np.asarray(result.get("se", []), dtype=float)
    names = MEAN_PARAM_NAMES[mean_type] + model_param_names

    for name, value in zip(names, params):
        row[f"param_{name}"] = float(value)
    for name, value in zip(names, ses):
        row[f"se_{name}"] = float(value)

    return row


def save_seed_csv(rows: list[dict], path: Path) -> None:
    out = pd.DataFrame(rows).sort_values(["mean_type", "draw"])
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    out.to_csv(tmp_path, index=False)
    tmp_path.replace(path)


def run_seed_estimation(
    *,
    estimator: Callable,
    model_label: str,
    script_dir: Path,
    project_root: Path,
    model_param_names: list[str],
    seed: int,
    n_draws: int,
    n_starts: int,
    maxiter: int,
    tol: float,
    include_arx22: bool,
    print_summary: bool,
    density_hyperu_method: str,
    compute_se: bool,
    output_dir: Path | None = None,
    estimator_kwargs: dict | None = None,
) -> None:
    """Random-start search for one seed. ``estimator_kwargs`` are passed on to
    ``estimator`` (none by default; every estimator imposes the variance band itself)."""
    estimator_kwargs = dict(estimator_kwargs or {})
    output_dir = script_dir / "output" if output_dir is None else Path(output_dir)
    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    df = load_effective_sample(project_root)
    expected_nobs = expected_effective_nobs(project_root)
    if len(df) != expected_nobs:
        print(f"[WARN] Effective sample length is {len(df)} (expected {expected_nobs}).")

    require_columns(df, ["Inflation", "SPF", "SPF_shock"], model_label)
    specs = restrict_specs(build_model_specs(df, include_arx22=include_arx22))

    total_starts = len(specs) * n_draws * n_starts
    print(f"Data: {effective_sample_path(project_root)} ({data_frequency()}, {len(df)} observations).")
    print(
        f"Seed {seed}: estimating {model_label} for {len(specs)} mean process(es), "
        f"{n_draws} draws each, {n_starts} starts per draw "
        f"({total_starts:,} optimizer starts)."
    )
    if estimator_kwargs:
        print(f"Estimator options: {estimator_kwargs}")

    all_rows: list[dict] = []
    out_file = raw_dir / seed_output_name(seed)
    for spec in specs:
        mean_type = spec["mean_type"]
        print(f"Estimating mean_type={mean_type} with {n_draws} draws...")

        for draw in range(1, n_draws + 1):
            rs = draw + seed * 10000
            try:
                result = estimator(
                    Y=spec["Y"],
                    X=spec["X"],
                    mean_type=estimator_mean_type(mean_type),
                    n_starts=n_starts,
                    maxiter=maxiter,
                    tol=tol,
                    random_state=rs,
                    compute_se=compute_se,
                    density_hyperu_method=density_hyperu_method,
                    print_summary=print_summary,
                    **estimator_kwargs,
                )
                row = result_to_row(
                    result,
                    mean_type=mean_type,
                    draw=draw,
                    seed=seed,
                    random_state=rs,
                    model_param_names=model_param_names,
                )
            except Exception as exc:
                row = {
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "seed": seed,
                    "draw": draw,
                    "random_state": rs,
                    "mean_type": mean_type,
                    "success": False,
                    "status": -999,
                    "message": f"{type(exc).__name__}: {exc}",
                    "loglik": np.nan,
                    "AIC": np.nan,
                    "BIC": np.nan,
                }

            all_rows.append(row)
            save_seed_csv(all_rows, out_file)

        print(f"Finished mean_type={mean_type}.")

    save_seed_csv(all_rows, out_file)
    print(f"Saved completed seed results to: {out_file}")


def estimator_mean_type(mean_type: str) -> str:
    """Mean type passed to the BEGE estimators and residual functions.

    The estimators' "constant" branch has no mean parameters and uses the supplied series
    as the residual, which is exactly the zero-mean model when that series is inflation.
    """
    return ESTIMATOR_MEAN_TYPE.get(mean_type, mean_type)


def selected_mean_types() -> list[str] | None:
    """Mean processes a seed job estimates, from BEGE_MEAN_TYPES (comma separated).

    Unset means all of them. A restricted run writes draw_<seed>_<means>.csv, so it never
    overwrites the seed files of the full search; the collector merges both.
    """
    raw = os.environ.get("BEGE_MEAN_TYPES", "").strip()
    if not raw:
        return None
    means = [m.strip() for m in raw.split(",") if m.strip()]
    unknown = [m for m in means if m not in MEAN_PARAM_NAMES]
    if unknown:
        raise ValueError(f"BEGE_MEAN_TYPES has unknown mean processes: {unknown}")
    return means


def seed_output_name(seed: int) -> str:
    means = selected_mean_types()
    if means is None:
        return f"draw_{seed:03d}.csv"
    return f"draw_{seed:03d}_{'_'.join(mean_file_stem(m).replace('_', '') for m in means)}.csv"


def restrict_specs(specs: list[dict]) -> list[dict]:
    means = selected_mean_types()
    if means is None:
        return specs
    kept = [spec for spec in specs if spec["mean_type"] in means]
    missing = set(means) - {spec["mean_type"] for spec in kept}
    if missing:
        raise ValueError(f"BEGE_MEAN_TYPES requests mean processes this runner does not build: {sorted(missing)}")
    return kept


def format_value(val: float) -> str:
    if pd.isna(val):
        return "NA"
    return f"{val:.4f}"


def format_se(val: float) -> str:
    """Standard errors below display precision print as <0.0001 rather than 0.0000."""
    if not pd.isna(val) and 0.0 <= float(val) < SE_REPORTING_ZERO_TOL:
        return "<0.0001"
    return format_value(val)


def parameter_label(name: str) -> str:
    return PARAMETER_LABELS.get(name, f"`{name}`")


def github_blob_link(path: Path, label: str | None = None) -> str:
    try:
        rel = path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        rel = path.as_posix()
    return f"[{label or rel}]({GITHUB_BLOB_BASE}/{rel})"


def append_csv_links(lines: list[str], results_dir: Path, *, include_constant_shapes: bool = False) -> None:
    links = [
        ("all estimations", results_dir / "all_estimations.csv"),
        ("best model with SE", results_dir / "best_loglik_with_se.csv"),
        ("selection diagnostics", results_dir / "selection_diagnostics.csv"),
        ("path quantiles", results_dir / "path_quantile_diagnostics.csv"),
    ]
    links.extend(
        (f"{mean_type} cleaned rows", results_dir / "by_mean" / f"{stem}.csv")
        for mean_type, stem in MEAN_FILE_STEMS.items()
    )
    if include_constant_shapes:
        links.append(
            (
                "Constant BEGE shape summary",
                results_dir / "constant_bege_initial_shapes_by_mean.csv",
            )
        )

    lines.extend(["CSV outputs:", ""])
    for label, path in links:
        lines.append(f"- {github_blob_link(path, label)}")
    lines.append("")


def readme_markdown_from_best_model(markdown: str) -> str:
    """Keep folder README focused on by-mean links and reported estimates."""
    out: list[str] = []
    csv_links: list[tuple[str, str]] = []
    in_csv_outputs = False
    in_selection_checks = False
    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith("Selection screen:"):
            continue
        if stripped == "Selection checks:":
            in_selection_checks = True
            continue
        if in_selection_checks:
            if stripped == "" or stripped.startswith("- "):
                continue
            in_selection_checks = False

        if line.strip() == "CSV outputs:":
            in_csv_outputs = True
            out.append(line)
            continue
        if in_csv_outputs:
            if line.startswith("## "):
                if csv_links:
                    out.extend(["```{raw:typst}"])
                    for label, url in csv_links:
                        out.append(f'- #link("{url}")[{label}]')
                    out.extend(["```", ""])
                    csv_links = []
                if out and out[-1] != "":
                    out.append("")
                out.append(line)
                in_csv_outputs = False
                continue
            if re.search(r"/results(?:_monthly)?/by_mean/", line):
                match = re.match(r"- \[([^\]]+)\]\(([^)]+)\)", line)
                if match:
                    csv_links.append((match.group(1), match.group(2)))
            elif line.strip() == "" and out and out[-1] != "":
                out.append(line)
            continue
        out.append(line)
    return "\n".join(out)


def format_int(val: float) -> str:
    if pd.isna(val):
        return "NA"
    return str(int(val))


def success_mask(df: pd.DataFrame) -> pd.Series:
    if "success" not in df.columns:
        return pd.Series(False, index=df.index)

    values = df["success"]
    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False)
    return values.astype(str).str.lower().isin(["true", "1", "yes"])


def optimizer_success_mask(df: pd.DataFrame) -> pd.Series:
    if "optimizer_success" not in df.columns:
        return pd.Series(True, index=df.index)

    values = df["optimizer_success"]
    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False)
    return values.astype(str).str.lower().isin(["true", "1", "yes"])


def strict_success_mask(df: pd.DataFrame) -> pd.Series:
    return success_mask(df) & optimizer_success_mask(df)


def selection_eligible_mask(df: pd.DataFrame) -> pd.Series:
    if "selection_eligible" not in df.columns:
        return pd.Series(False, index=df.index)

    values = df["selection_eligible"]
    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False)
    return values.astype(str).str.lower().isin(["true", "1", "yes"])


def _finite_metric_mask(df: pd.DataFrame) -> pd.Series:
    cols = [col for col in ("loglik", "AIC", "BIC") if col in df.columns]
    if not cols:
        return pd.Series(False, index=df.index)
    mask = pd.Series(True, index=df.index)
    for col in cols:
        mask &= np.isfinite(pd.to_numeric(df[col], errors="coerce"))
    return mask


def _row_float(row: pd.Series, name: str) -> float:
    value = row.get(name, np.nan)
    return float(value)


def _badgood_recursion_initial_states(row: pd.Series | dict) -> tuple[float | None, float | None]:
    def _optional_float(value) -> float:
        if value is None:
            return float("nan")
        return float(value)

    p_init = _optional_float(row.get("recursion_init_p", row.get("shape_init_p", np.nan)))
    n_init = _optional_float(row.get("recursion_init_n", row.get("shape_init_n", np.nan)))
    if np.isfinite(p_init) and p_init > 0.0 and np.isfinite(n_init) and n_init > 0.0:
        return p_init, n_init
    return None, None


def _path_quantile_columns() -> list[str]:
    return [
        f"{prefix}_{suffix}"
        for prefix in PATH_QUANTILE_PREFIXES
        for suffix, _ in PATH_QUANTILE_LEVELS
    ]


def _empty_path_quantile_metrics() -> dict[str, float]:
    return {col: np.nan for col in _path_quantile_columns()}


def _path_quantile_metrics(prefix: str, values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return {f"{prefix}_{suffix}": np.nan for suffix, _ in PATH_QUANTILE_LEVELS}
    quantiles = np.quantile(arr, [level for _, level in PATH_QUANTILE_LEVELS])
    return {
        f"{prefix}_{suffix}": float(value)
        for (suffix, _), value in zip(PATH_QUANTILE_LEVELS, quantiles)
    }


def _mean_residuals_from_row(row: pd.Series, specs_by_mean: dict[str, dict]) -> np.ndarray:
    from BEGE_GARCH.BEGE_GARCH import _make_residual_function

    mean_type = row.get("mean_type")
    if mean_type not in specs_by_mean:
        raise KeyError(f"Unknown mean_type {mean_type!r}.")

    names = MEAN_PARAM_NAMES.get(mean_type, [])
    params = np.asarray([_row_float(row, f"param_{name}") for name in names], dtype=float)
    if not np.all(np.isfinite(params)):
        raise ValueError(f"Missing finite mean parameters for {mean_type}.")

    spec = specs_by_mean[mean_type]
    return _make_residual_function(spec["Y"], spec["X"], estimator_mean_type(mean_type))(params)


def _selection_metrics_for_row(
    row: pd.Series,
    *,
    model_family: str,
    specs_by_mean: dict[str, dict],
) -> dict[str, float]:
    from BEGE_GARCH.BEGE_GARCH import gjr_recursion
    from BEGE_GARCH.BEGE_GARCH import bege_implied_variance, bege_variance_band
    from BEGE_GARCH.BEGE_Density.BEGE_density import BEGE_log_density

    if model_family in RESTRICTIONS:
        metrics = _selection_metrics_for_row(
            expand_row(row, model_family), model_family="full", specs_by_mean=specs_by_mean,
        )
        metrics["corrected_AIC"] -= 2.0
        metrics["corrected_BIC"] -= np.log(len(specs_by_mean[row["mean_type"]]["Y"]))
        return metrics

    residuals = _mean_residuals_from_row(row, specs_by_mean)

    if model_family == "badgood":
        p0 = _row_float(row, "param_p0")
        n0 = _row_float(row, "param_n0")
        rho_p = _row_float(row, "param_rho_p")
        rho_n = _row_float(row, "param_rho_n")
        phi_p = _row_float(row, "param_phi_p")
        phi_n = _row_float(row, "param_phi_n")
        sigma_p = _row_float(row, "param_sigma_p")
        sigma_n = _row_float(row, "param_sigma_n")
        p_init, n_init = _badgood_recursion_initial_states(row)
        pseries = gjr_recursion(residuals, (p0, rho_p, phi_p, phi_p), sigma_p, initial_state=p_init)
        nseries = gjr_recursion(residuals, (n0, rho_n, phi_n, phi_n), sigma_n, initial_state=n_init)
        persistence_p = rho_p + phi_p
        persistence_n = rho_n + phi_n

    elif model_family == "id":
        p0 = _row_float(row, "param_p0")
        n0 = _row_float(row, "param_n0")
        rho_p = _row_float(row, "param_rho_p")
        rho_n = _row_float(row, "param_rho_n")
        phi_p_plus = _row_float(row, "param_phi_p_plus")
        phi_n_minus = _row_float(row, "param_phi_n_minus")
        sigma_p = _row_float(row, "param_sigma_p")
        sigma_n = _row_float(row, "param_sigma_n")
        pseries = gjr_recursion(residuals, (p0, rho_p, phi_p_plus, 0.0), sigma_p)
        nseries = gjr_recursion(residuals, (n0, rho_n, 0.0, phi_n_minus), sigma_n)
        persistence_p = rho_p + 0.5 * phi_p_plus
        persistence_n = rho_n + 0.5 * phi_n_minus

    elif model_family == "full":
        p0 = _row_float(row, "param_p0")
        n0 = _row_float(row, "param_n0")
        rho_p = _row_float(row, "param_rho_p")
        rho_n = _row_float(row, "param_rho_n")
        phi_p_plus = _row_float(row, "param_phi_p_plus")
        phi_p_minus = _row_float(row, "param_phi_p_minus")
        phi_n_plus = _row_float(row, "param_phi_n_plus")
        phi_n_minus = _row_float(row, "param_phi_n_minus")
        sigma_p = _row_float(row, "param_sigma_p")
        sigma_n = _row_float(row, "param_sigma_n")
        pseries = gjr_recursion(residuals, (p0, rho_p, phi_p_plus, phi_p_minus), sigma_p)
        nseries = gjr_recursion(residuals, (n0, rho_n, phi_n_plus, phi_n_minus), sigma_n)
        persistence_p = rho_p + 0.5 * (phi_p_plus + phi_p_minus)
        persistence_n = rho_n + 0.5 * (phi_n_plus + phi_n_minus)

    elif model_family == "constant_p":
        p0 = _row_float(row, "param_p0")
        n0 = _row_float(row, "param_n0")
        rho_n = _row_float(row, "param_rho_n")
        phi_n_plus = _row_float(row, "param_phi_n_plus")
        phi_n_minus = _row_float(row, "param_phi_n_minus")
        sigma_p = _row_float(row, "param_sigma_p")
        sigma_n = _row_float(row, "param_sigma_n")
        pseries = np.full_like(residuals, p0, dtype=float)
        nseries = gjr_recursion(residuals, (n0, rho_n, phi_n_plus, phi_n_minus), sigma_n)
        persistence_p = 0.0
        persistence_n = rho_n + 0.5 * (phi_n_plus + phi_n_minus)

    elif model_family == "constant_n":
        p0 = _row_float(row, "param_p0")
        n0 = _row_float(row, "param_n0")
        rho_p = _row_float(row, "param_rho_p")
        phi_p_plus = _row_float(row, "param_phi_p_plus")
        phi_p_minus = _row_float(row, "param_phi_p_minus")
        sigma_p = _row_float(row, "param_sigma_p")
        sigma_n = _row_float(row, "param_sigma_n")
        pseries = gjr_recursion(residuals, (p0, rho_p, phi_p_plus, phi_p_minus), sigma_p)
        nseries = np.full_like(residuals, n0, dtype=float)
        persistence_p = rho_p + 0.5 * (phi_p_plus + phi_p_minus)
        persistence_n = 0.0

    elif model_family == "symmetric":
        p0 = _row_float(row, "param_p0")
        n0 = _row_float(row, "param_n0")
        rho = _row_float(row, "param_rho")
        phi_plus = _row_float(row, "param_phi_plus")
        phi_minus = _row_float(row, "param_phi_minus")
        sigma_p = _row_float(row, "param_sigma_p")
        sigma_n = _row_float(row, "param_sigma_n")
        pseries = gjr_recursion(residuals, (p0, rho, phi_plus, phi_minus), sigma_p)
        nseries = gjr_recursion(residuals, (n0, rho, phi_plus, phi_minus), sigma_n)
        persistence_p = rho + 0.5 * (phi_plus + phi_minus)
        persistence_n = persistence_p

    elif model_family == "full_egarch":
        from BEGE_GARCH.BEGE_GARCH import bege_egarch_recursion

        omega_p = _row_float(row, "param_omega_p")
        omega_n = _row_float(row, "param_omega_n")
        beta_p = _row_float(row, "param_beta_p")
        beta_n = _row_float(row, "param_beta_n")
        alpha_p = _row_float(row, "param_alpha_p")
        alpha_n = _row_float(row, "param_alpha_n")
        gamma_p = _row_float(row, "param_gamma_p")
        gamma_n = _row_float(row, "param_gamma_n")
        sigma_p = _row_float(row, "param_sigma_p")
        sigma_n = _row_float(row, "param_sigma_n")
        pseries, nseries = bege_egarch_recursion(
            residuals,
            (omega_p, beta_p, alpha_p, gamma_p),
            (omega_n, beta_n, alpha_n, gamma_n),
            sigma_p,
            sigma_n,
        )
        persistence_p = beta_p
        persistence_n = beta_n

    else:
        raise ValueError(f"Unknown model_family {model_family!r}.")

    cond_var = bege_implied_variance(pseries, nseries, sigma_p, sigma_n)
    cond_skewness = 2.0 * (sigma_p**3 * pseries - sigma_n**3 * nseries)
    cond_excess_kurtosis = 6.0 * (sigma_p**4 * pseries + sigma_n**4 * nseries)
    ll_vec = BEGE_log_density(residuals, pseries, nseries, sigma_p, sigma_n)
    if not np.all(np.isfinite(ll_vec)):
        corrected_loglik = np.nan
    else:
        corrected_loglik = float(np.sum(ll_vec))

    mean_type = row.get("mean_type")
    k_params = len(MEAN_PARAM_NAMES.get(mean_type, [])) + len(model_param_names_for_family(model_family))
    n_obs = int(residuals.shape[0])
    corrected_aic = 2.0 * k_params - 2.0 * corrected_loglik
    corrected_bic = np.log(n_obs) * k_params - 2.0 * corrected_loglik
    recursion_init_p, recursion_init_n = (
        _badgood_recursion_initial_states(row) if model_family == "badgood" else (None, None)
    )

    metrics = {
        "corrected_loglik": float(corrected_loglik),
        "corrected_AIC": float(corrected_aic),
        "corrected_BIC": float(corrected_bic),
        "selection_recursion_init_p": np.nan if recursion_init_p is None else float(recursion_init_p),
        "selection_recursion_init_n": np.nan if recursion_init_n is None else float(recursion_init_n),
        "selection_persistence_p": float(persistence_p),
        "selection_persistence_n": float(persistence_n),
        "selection_sigma_min": float(min(sigma_p, sigma_n)),
        "selection_max_p_t": float(np.max(pseries)),
        "selection_max_n_t": float(np.max(nseries)),
        "selection_shape_max": float(max(np.max(pseries), np.max(nseries))),
        "selection_cond_var_min": float(np.min(cond_var)),
        "selection_cond_var_median": float(np.median(cond_var)),
        "selection_cond_var_max": float(np.max(cond_var)),
        "selection_cond_var_mean": float(np.mean(cond_var)),
    }
    band_lower, band_upper = bege_variance_band(residuals)
    metrics["selection_variance_band_lower"] = float(band_lower)
    metrics["selection_variance_band_upper"] = float(band_upper)
    metrics["selection_variance_band_ok"] = bool(
        np.all(np.isfinite(cond_var))
        and np.all(cond_var >= band_lower)
        and np.all(cond_var <= band_upper)
    )
    metrics.update(_path_quantile_metrics("selection_p_t", pseries))
    metrics.update(_path_quantile_metrics("selection_n_t", nseries))
    metrics.update(_path_quantile_metrics("selection_cond_var", cond_var))
    metrics.update(_path_quantile_metrics("selection_cond_skewness", cond_skewness))
    metrics.update(_path_quantile_metrics("selection_cond_excess_kurtosis", cond_excess_kurtosis))
    return metrics


def _parameter_names_for_row(row: pd.Series, model_family: str) -> list[str]:
    mean_type = row.get("mean_type")
    return MEAN_PARAM_NAMES[mean_type] + model_param_names_for_family(model_family)


def _parameter_vector_from_row(row: pd.Series, model_family: str) -> tuple[list[str], np.ndarray]:
    names = _parameter_names_for_row(row, model_family)
    params = np.asarray([_row_float(row, f"param_{name}") for name in names], dtype=float)
    if not np.all(np.isfinite(params)):
        raise ValueError(f"Missing finite parameter values for {row.get('mean_type')}.")
    return names, params


def _bounds_for_row(spec: dict, mean_type: str, model_family: str) -> list[tuple[float | None, float | None]]:
    y = np.asarray(spec["Y"], dtype=float)
    ymin = float(np.min(y))
    ymax = float(np.max(y))

    if mean_type in ("zero", "constant"):
        bounds_mean: list[tuple[float | None, float | None]] = []
    elif mean_type == "ARX(1,0)":
        bounds_mean = [(ymin, ymax), (-1.0, 1.0)]
    elif mean_type == "ARX(1,1)":
        bounds_mean = [(ymin, ymax), (-1.0, 1.0), (-10.0, 10.0)]
    elif mean_type == "ARX(2,0)":
        bounds_mean = [(ymin, ymax), (-2.0, 2.0), (-1.0, 1.0)]
    elif mean_type == "ARX(2,1)":
        bounds_mean = [(ymin, ymax), (-2.0, 2.0), (-1.0, 1.0), (-10.0, 10.0)]
    elif mean_type == "ARX(2,2)":
        bounds_mean = [
            (ymin, ymax),
            (-2.0, 2.0),
            (-1.0, 1.0),
            (-10.0, 10.0),
            (-10.0, 10.0),
        ]
    else:
        raise ValueError(f"Unknown mean_type {mean_type!r}.")

    p0_bounds = (0.0, 10.0)
    rho_bounds = (0.0, 1.0)
    phi_bounds = (0.0, 2.0)
    sigma_bounds = (1e-5, 2.0)

    if model_family in {"badgood", "id"}:
        bounds_vol = [
            p0_bounds,
            p0_bounds,
            rho_bounds,
            rho_bounds,
            phi_bounds,
            phi_bounds,
            sigma_bounds,
            sigma_bounds,
        ]
    elif model_family in {"constant_p", "constant_n"}:
        bounds_vol = [
            p0_bounds,
            p0_bounds,
            rho_bounds,
            phi_bounds,
            phi_bounds,
            sigma_bounds,
            sigma_bounds,
        ]
    elif model_family == "full":
        bounds_vol = [
            p0_bounds,
            p0_bounds,
            rho_bounds,
            rho_bounds,
            phi_bounds,
            phi_bounds,
            phi_bounds,
            phi_bounds,
            sigma_bounds,
            sigma_bounds,
        ]
    elif model_family in RESTRICTIONS:
        bounds_vol = [p0_bounds, p0_bounds, rho_bounds, rho_bounds,
                      phi_bounds, phi_bounds, phi_bounds, sigma_bounds, sigma_bounds]
    elif model_family == "symmetric":
        bounds_vol = [p0_bounds, p0_bounds, rho_bounds, phi_bounds, phi_bounds, sigma_bounds, sigma_bounds]
    elif model_family == "full_egarch":
        omega_bounds = (-5.0, 5.0)
        beta_bounds = (0.0, 1.0)
        alpha_bounds = (0.0, 2.0)
        gamma_bounds = (-2.0, 2.0)
        bounds_vol = [
            omega_bounds,
            omega_bounds,
            beta_bounds,
            beta_bounds,
            alpha_bounds,
            alpha_bounds,
            gamma_bounds,
            gamma_bounds,
            sigma_bounds,
            sigma_bounds,
        ]
    else:
        raise ValueError(f"Unknown model_family {model_family!r}.")

    return bounds_mean + bounds_vol


def _project_to_bounds(theta: np.ndarray, bounds: list[tuple[float | None, float | None]]) -> np.ndarray:
    out = np.asarray(theta, dtype=float).copy()
    tiny = 1e-10
    for idx, (lo, hi) in enumerate(bounds):
        if lo is not None:
            out[idx] = max(out[idx], lo + tiny)
        if hi is not None:
            out[idx] = min(out[idx], hi - tiny)
    return out


def _sym_matrix(mat: np.ndarray) -> np.ndarray:
    return 0.5 * (mat + mat.T)


def _safe_inv_with_ridge(mat: np.ndarray, ridge0: float = 1e-8, max_tries: int = 6):
    mat = _sym_matrix(np.asarray(mat, dtype=float))
    eye = np.eye(mat.shape[0])
    ridge = float(ridge0)
    for _ in range(max_tries):
        try:
            return np.linalg.inv(mat + ridge * eye), ridge, False
        except np.linalg.LinAlgError:
            ridge *= 10.0
    return np.linalg.pinv(mat), ridge, True


def _vol_paths_from_theta(
    theta: np.ndarray,
    *,
    mean_type: str,
    model_family: str,
    residuals: np.ndarray,
    initial_states: tuple[float | None, float | None] | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float, dict[str, float]]:
    from BEGE_GARCH.BEGE_GARCH import gjr_recursion

    num_m = len(MEAN_PARAM_NAMES[mean_type])
    vol = theta[num_m:]
    if model_family in RESTRICTIONS:
        vol = expand_volatility(vol, model_family)
        model_family = "full"

    if model_family == "badgood":
        p0, n0, rho_p, rho_n, phi_p, phi_n, sigma_p, sigma_n = vol
        p_init, n_init = initial_states if initial_states is not None else (None, None)
        pseries = gjr_recursion(residuals, (p0, rho_p, phi_p, phi_p), sigma_p, initial_state=p_init)
        nseries = gjr_recursion(residuals, (n0, rho_n, phi_n, phi_n), sigma_n, initial_state=n_init)
        persistence_p = rho_p + phi_p
        persistence_n = rho_n + phi_n

    elif model_family == "id":
        p0, n0, rho_p, rho_n, phi_p_plus, phi_n_minus, sigma_p, sigma_n = vol
        pseries = gjr_recursion(residuals, (p0, rho_p, phi_p_plus, 0.0), sigma_p)
        nseries = gjr_recursion(residuals, (n0, rho_n, 0.0, phi_n_minus), sigma_n)
        persistence_p = rho_p + 0.5 * phi_p_plus
        persistence_n = rho_n + 0.5 * phi_n_minus

    elif model_family == "full":
        (
            p0,
            n0,
            rho_p,
            rho_n,
            phi_p_plus,
            phi_p_minus,
            phi_n_plus,
            phi_n_minus,
            sigma_p,
            sigma_n,
        ) = vol
        pseries = gjr_recursion(residuals, (p0, rho_p, phi_p_plus, phi_p_minus), sigma_p)
        nseries = gjr_recursion(residuals, (n0, rho_n, phi_n_plus, phi_n_minus), sigma_n)
        persistence_p = rho_p + 0.5 * (phi_p_plus + phi_p_minus)
        persistence_n = rho_n + 0.5 * (phi_n_plus + phi_n_minus)

    elif model_family == "constant_p":
        p0, n0, rho_n, phi_n_plus, phi_n_minus, sigma_p, sigma_n = vol
        pseries = np.full_like(residuals, p0, dtype=float)
        nseries = gjr_recursion(residuals, (n0, rho_n, phi_n_plus, phi_n_minus), sigma_n)
        persistence_p = 0.0
        persistence_n = rho_n + 0.5 * (phi_n_plus + phi_n_minus)

    elif model_family == "constant_n":
        p0, n0, rho_p, phi_p_plus, phi_p_minus, sigma_p, sigma_n = vol
        pseries = gjr_recursion(residuals, (p0, rho_p, phi_p_plus, phi_p_minus), sigma_p)
        nseries = np.full_like(residuals, n0, dtype=float)
        persistence_p = rho_p + 0.5 * (phi_p_plus + phi_p_minus)
        persistence_n = 0.0

    elif model_family == "symmetric":
        p0, n0, rho, phi_plus, phi_minus, sigma_p, sigma_n = vol
        pseries = gjr_recursion(residuals, (p0, rho, phi_plus, phi_minus), sigma_p)
        nseries = gjr_recursion(residuals, (n0, rho, phi_plus, phi_minus), sigma_n)
        persistence_p = rho + 0.5 * (phi_plus + phi_minus)
        persistence_n = persistence_p

    elif model_family == "full_egarch":
        from BEGE_GARCH.BEGE_GARCH import bege_egarch_recursion

        (
            omega_p,
            omega_n,
            beta_p,
            beta_n,
            alpha_p,
            alpha_n,
            gamma_p,
            gamma_n,
            sigma_p,
            sigma_n,
        ) = vol
        pseries, nseries = bege_egarch_recursion(
            residuals,
            (omega_p, beta_p, alpha_p, gamma_p),
            (omega_n, beta_n, alpha_n, gamma_n),
            sigma_p,
            sigma_n,
        )
        persistence_p = beta_p
        persistence_n = beta_n
        # No shape intercepts in the EGARCH parameterization; report the
        # unconditional log-shape backcasts in the p0/n0 diagnostic slots.
        p0 = float(np.exp(omega_p / (1.0 - beta_p))) if beta_p < 1.0 else np.nan
        n0 = float(np.exp(omega_n / (1.0 - beta_n))) if beta_n < 1.0 else np.nan

    else:
        raise ValueError(f"Unknown model_family {model_family!r}.")

    diagnostics = {
        "p0": float(p0),
        "n0": float(n0),
        "persistence_p": float(persistence_p),
        "persistence_n": float(persistence_n),
    }
    return pseries, nseries, float(sigma_p), float(sigma_n), diagnostics


def _constraints_ok_for_theta(theta: np.ndarray, *, mean_type: str, model_family: str) -> bool:
    num_m = len(MEAN_PARAM_NAMES[mean_type])
    vol = np.asarray(theta[num_m:], dtype=float)
    if not np.all(np.isfinite(vol)):
        return False
    if model_family in RESTRICTIONS:
        vol = expand_volatility(vol, model_family)
        model_family = "full"

    if model_family == "badgood":
        p0, n0, rho_p, rho_n, phi_p, phi_n, sigma_p, sigma_n = vol
        stable = (rho_p + phi_p < 1.0 - 1e-6) and (rho_n + phi_n < 1.0 - 1e-6)
    elif model_family == "id":
        p0, n0, rho_p, rho_n, phi_p_plus, phi_n_minus, sigma_p, sigma_n = vol
        stable = (rho_p + 0.5 * phi_p_plus < 1.0 - 1e-6) and (
            rho_n + 0.5 * phi_n_minus < 1.0 - 1e-6
        )
    elif model_family == "full":
        (
            p0,
            n0,
            rho_p,
            rho_n,
            phi_p_plus,
            phi_p_minus,
            phi_n_plus,
            phi_n_minus,
            sigma_p,
            sigma_n,
        ) = vol
        stable = (rho_p + 0.5 * (phi_p_plus + phi_p_minus) < 1.0 - 1e-6) and (
            rho_n + 0.5 * (phi_n_plus + phi_n_minus) < 1.0 - 1e-6
        )
    elif model_family == "constant_p":
        p0, n0, rho_n, phi_n_plus, phi_n_minus, sigma_p, sigma_n = vol
        stable = (p0 > 0.0) and (n0 > 0.0) and (
            rho_n + 0.5 * (phi_n_plus + phi_n_minus) < 1.0 - 1e-6
        )
    elif model_family == "constant_n":
        p0, n0, rho_p, phi_p_plus, phi_p_minus, sigma_p, sigma_n = vol
        stable = (p0 > 0.0) and (n0 > 0.0) and (
            rho_p + 0.5 * (phi_p_plus + phi_p_minus) < 1.0 - 1e-6
        )
    elif model_family == "symmetric":
        p0, n0, rho, phi_plus, phi_minus, sigma_p, sigma_n = vol
        stable = rho + 0.5 * (phi_plus + phi_minus) < 1.0 - 1e-6
    elif model_family == "full_egarch":
        (
            omega_p,
            omega_n,
            beta_p,
            beta_n,
            alpha_p,
            alpha_n,
            gamma_p,
            gamma_n,
            sigma_p,
            sigma_n,
        ) = vol
        stable = (beta_p < 1.0 - 1e-6) and (beta_n < 1.0 - 1e-6)
    else:
        raise ValueError(f"Unknown model_family {model_family!r}.")

    if not stable:
        return False
    return True


def _mean_stationarity_ok(theta: np.ndarray, mean_type: str) -> bool:
    theta = np.asarray(theta, dtype=float)
    if mean_type in ("zero", "constant"):
        return True
    if mean_type in {"ARX(1,0)", "ARX(1,1)"}:
        if theta.size < 2 or not np.isfinite(theta[1]):
            return False
        return bool(abs(theta[1]) < 1.0)
    if mean_type in {"ARX(2,0)", "ARX(2,1)", "ARX(2,2)"}:
        if theta.size < 3 or not np.all(np.isfinite(theta[1:3])):
            return False
        rho_1, rho_2 = theta[1], theta[2]
        companion = np.array([[rho_1, rho_2], [1.0, 0.0]], dtype=float)
        roots = np.linalg.eigvals(companion)
        return bool(np.all(np.abs(roots) < 1.0))
    raise ValueError(f"Unknown mean_type {mean_type!r}.")


def _row_likelihood_functions(
    *,
    spec: dict,
    mean_type: str,
    model_family: str,
    initial_states: tuple[float | None, float | None] | None = None,
    big_penalty: float = 1e12,
    big_vec_penalty: float = 1e6,
):
    from BEGE_GARCH.BEGE_GARCH import _make_residual_function
    from BEGE_GARCH.BEGE_Density.BEGE_density import BEGE_log_density

    residual_function = _make_residual_function(spec["Y"], spec["X"], estimator_mean_type(mean_type))
    n_obs = int(np.asarray(spec["Y"], dtype=float).shape[0])
    num_m = len(MEAN_PARAM_NAMES[mean_type])

    def _ind_negloglik(theta: np.ndarray) -> np.ndarray:
        theta = np.asarray(theta, dtype=float)
        if not _constraints_ok_for_theta(theta, mean_type=mean_type, model_family=model_family):
            return np.full(n_obs, float(big_vec_penalty), dtype=float)

        residuals = residual_function(theta[:num_m])
        pseries, nseries, sigma_p, sigma_n, _ = _vol_paths_from_theta(
            theta,
            mean_type=mean_type,
            model_family=model_family,
            residuals=residuals,
            initial_states=initial_states,
        )
        if (
            not np.all(np.isfinite(pseries))
            or not np.all(np.isfinite(nseries))
            or np.any(pseries <= 0.0)
            or np.any(nseries <= 0.0)
        ):
            return np.full(n_obs, float(big_vec_penalty), dtype=float)

        values = -BEGE_log_density(residuals, pseries, nseries, sigma_p, sigma_n)
        values = np.asarray(values, dtype=float).reshape(-1)
        if values.shape[0] != n_obs:
            values = np.full(n_obs, float(values.ravel()[0]))
        if not np.all(np.isfinite(values)):
            values = np.full(n_obs, float(big_vec_penalty), dtype=float)
        return values

    def _negloglik(theta: np.ndarray) -> float:
        values = _ind_negloglik(theta)
        val = float(np.sum(values))
        if not np.isfinite(val) or val >= big_vec_penalty * n_obs:
            return float(big_penalty)
        return val

    return _negloglik, _ind_negloglik


def _central_diff_scores(
    theta: np.ndarray,
    f_per_obs: Callable[[np.ndarray], np.ndarray],
    bounds: list[tuple[float | None, float | None]],
    n_obs: int,
    rel: float = 1e-4,
    absmin: float = 1e-6,
) -> np.ndarray:
    theta = np.asarray(theta, dtype=float)
    k_params = theta.size
    f0 = np.asarray(f_per_obs(theta), dtype=float).reshape(-1)
    scores = np.empty((n_obs, k_params), dtype=float)
    steps = np.maximum(absmin, rel * np.maximum(1.0, np.abs(theta)))

    for idx in range(k_params):
        theta_plus = theta.copy()
        theta_minus = theta.copy()
        theta_plus[idx] += steps[idx]
        theta_minus[idx] -= steps[idx]
        theta_plus = _project_to_bounds(theta_plus, bounds)
        theta_minus = _project_to_bounds(theta_minus, bounds)

        f_plus = np.asarray(f_per_obs(theta_plus), dtype=float).reshape(-1)
        f_minus = np.asarray(f_per_obs(theta_minus), dtype=float).reshape(-1)
        if f_plus.shape[0] != n_obs:
            f_plus = np.full(n_obs, float(f_plus.ravel()[0]))
        if f_minus.shape[0] != n_obs:
            f_minus = np.full(n_obs, float(f_minus.ravel()[0]))

        denom = float(theta_plus[idx] - theta_minus[idx])
        if denom == 0.0:
            theta_plus = theta.copy()
            theta_plus[idx] += steps[idx]
            theta_plus = _project_to_bounds(theta_plus, bounds)
            f_plus = np.asarray(f_per_obs(theta_plus), dtype=float).reshape(-1)
            if f_plus.shape[0] != n_obs:
                f_plus = np.full(n_obs, float(f_plus.ravel()[0]))
            f_minus = f0
            denom = float(theta_plus[idx] - theta[idx])
            if denom == 0.0:
                scores[:, idx] = 0.0
                continue

        scores[:, idx] = (f_plus - f_minus) / denom

    return scores


def _active_bound_mask(
    theta: np.ndarray,
    bounds: list[tuple[float | None, float | None]],
    *,
    tol: float = 1e-5,
) -> np.ndarray:
    theta = np.asarray(theta, dtype=float)
    active = np.zeros(theta.size, dtype=bool)
    for idx, (value, bound) in enumerate(zip(theta, bounds)):
        lo, hi = bound
        scale = max(1.0, abs(float(value)))
        if lo is not None and value <= lo + tol * scale:
            active[idx] = True
        if hi is not None and value >= hi - tol * scale:
            active[idx] = True
    return active


def _covariance_to_se(covariance: np.ndarray) -> np.ndarray:
    covariance = _sym_matrix(np.asarray(covariance, dtype=float))
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    covariance = (eigenvectors * eigenvalues) @ eigenvectors.T
    diag = np.diag(covariance)
    return np.sqrt(np.maximum(diag, 0.0))


def _standard_error_result(
    *,
    names: list[str],
    theta: np.ndarray,
    bounds: list[tuple[float | None, float | None]],
    hessian: np.ndarray,
    scores: np.ndarray,
    negloglik: Callable[[np.ndarray], float],
) -> dict:
    hessian = _sym_matrix(hessian)
    hessian_inv, used_hessian_ridge, used_hessian_pseudo = _safe_inv_with_ridge(hessian)

    scores = np.asarray(scores, dtype=float)
    opg = _sym_matrix(scores.T @ scores)
    opg_scale = np.linalg.norm(opg) / max(1, opg.size)
    used_opg_fallback = (not np.isfinite(opg_scale)) or opg_scale < 1e-8

    if used_opg_fallback:
        covariance = hessian_inv.copy()
        se_method = "observed information"
        used_opg_ridge = np.nan
        used_opg_pseudo = False
    else:
        covariance = hessian_inv @ opg @ hessian_inv
        se_method = "sandwich"
        used_opg_ridge = np.nan
        used_opg_pseudo = False

    active_bounds = _active_bound_mask(theta, bounds)
    standard_errors = _covariance_to_se(covariance)
    free = ~active_bounds
    bad_free_se = free & (
        ~np.isfinite(standard_errors)
        | (standard_errors < SE_REPORTING_ZERO_TOL)
    )

    if bad_free_se.any() and not used_opg_fallback:
        opg_inv, used_opg_ridge, used_opg_pseudo = _safe_inv_with_ridge(opg)
        opg_se = _covariance_to_se(opg_inv)
        opg_bad_free = free & (~np.isfinite(opg_se) | (opg_se < SE_REPORTING_ZERO_TOL))
        if opg_bad_free.sum() < bad_free_se.sum():
            standard_errors = opg_se
            se_method = "OPG inverse fallback"

    standard_errors = standard_errors.astype(float)
    rough_methods: dict[str, str] = {}
    for idx, name in enumerate(names):
        if active_bounds[idx] or not np.isfinite(standard_errors[idx]) or standard_errors[idx] <= 0.0:
            se, how = _rough_standard_error(
                theta, idx, bounds, negloglik,
                sandwich_se=float(standard_errors[idx]), at_bound=bool(active_bounds[idx]),
            )
            standard_errors[idx] = se
            rough_methods[name] = how

    message = se_method
    if rough_methods:
        message += "; rough SE for " + ", ".join(rough_methods)

    result = {
        "se_message": message,
        "se_method": se_method,
        "se_hessian_ridge": float(used_hessian_ridge),
        "se_used_pseudoinverse": bool(used_hessian_pseudo),
        "se_used_opg_fallback": bool(used_opg_fallback),
        "se_opg_ridge": float(used_opg_ridge) if np.isfinite(used_opg_ridge) else np.nan,
        "se_used_opg_pseudoinverse": bool(used_opg_pseudo),
        "se_rough_parameters": ",".join(rough_methods),
    }
    for name, se in zip(names, standard_errors):
        result[f"se_{name}"] = float(se) if np.isfinite(se) else np.nan
    for name, how in rough_methods.items():
        result[f"se_method_{name}"] = how
    return result


def _rough_standard_error(
    theta: np.ndarray,
    idx: int,
    bounds: list[tuple[float | None, float | None]],
    negloglik: Callable[[np.ndarray], float],
    *,
    sandwich_se: float,
    at_bound: bool,
    penalty: float = 1e12,
) -> tuple[float, str]:
    """Always-finite rough standard error for parameter ``idx``.

    1. On a bound, keep the sandwich SE when the likelihood is finite just outside
       the bound, so that the two-sided Hessian behind it is valid.
    2. Otherwise use the curvature of the negative log likelihood in this
       coordinate alone (one-sided, into the admissible range, on a bound),
       holding the other parameters at their estimates.
    3. Otherwise use the likelihood-ratio half-width: the smallest move into the
       admissible range that raises the negative log likelihood by 0.5.
    4. If the likelihood is flat over the whole range, report the range width.
    """
    theta = np.asarray(theta, dtype=float)
    x0 = float(theta[idx])
    lo, hi = bounds[idx]
    lo = -np.inf if lo is None else float(lo)
    hi = np.inf if hi is None else float(hi)
    f0 = float(negloglik(theta))
    h = ROUGH_SE_STEP * max(1.0, abs(x0))

    def f_at(value: float) -> float:
        trial = theta.copy()
        trial[idx] = value
        val = float(negloglik(trial))
        return val if np.isfinite(val) and val < penalty else np.nan

    if at_bound and np.isfinite(sandwich_se) and sandwich_se > 0.0:
        outward = x0 - h if x0 - lo <= hi - x0 else x0 + h
        if np.isfinite(f_at(outward)):
            return sandwich_se, "sandwich SE with the likelihood extended across the bound"

    if at_bound:
        directions = [1.0] if x0 - lo <= hi - x0 else [-1.0]
    else:
        directions = [1.0, -1.0]

    if len(directions) == 1:
        d = directions[0]
        f1, f2 = f_at(x0 + d * h), f_at(x0 + 2.0 * d * h)
        curvature = (f2 - 2.0 * f1 + f0) / h**2
    else:
        curvature = (f_at(x0 + h) - 2.0 * f0 + f_at(x0 - h)) / h**2
    if np.isfinite(curvature) and curvature > 0.0:
        return 1.0 / np.sqrt(curvature), "curvature of the likelihood in this parameter, others held fixed"

    widths, flat = [], []
    for d in directions:
        limit = (hi - x0) if d > 0 else (x0 - lo)
        limit = limit if np.isfinite(limit) else 10.0 * max(1.0, abs(x0))
        step = h
        found = np.nan
        while step <= limit:
            val = f_at(x0 + d * step)
            if not np.isfinite(val) or val - f0 >= ROUGH_SE_LR_DROP:
                found = step
                break
            step *= 2.0
        flat.append(not np.isfinite(found))
        widths.append(found if np.isfinite(found) else limit)
    width = float(np.mean(widths))
    if not np.isfinite(width) or width <= 0.0:
        width = float(hi - lo) if np.isfinite(hi - lo) else 1.0
    if all(flat):
        return width, "distance to the end of the admissible range (likelihood flat)"
    return width, "likelihood-ratio half-width (log likelihood falls by 0.5)"


def compute_standard_errors_for_row(
    row: pd.Series,
    *,
    spec: dict,
    model_family: str,
) -> dict:
    from statsmodels.tools.numdiff import approx_hess

    mean_type = row["mean_type"]
    names, theta = _parameter_vector_from_row(row, model_family)
    bounds = _bounds_for_row(spec, mean_type, model_family)
    theta_eval = _project_to_bounds(theta, bounds)
    n_obs = int(np.asarray(spec["Y"], dtype=float).shape[0])
    negloglik, ind_negloglik = _row_likelihood_functions(
        spec=spec,
        mean_type=mean_type,
        model_family=model_family,
        initial_states=_badgood_recursion_initial_states(row) if model_family == "badgood" else None,
    )

    obj_value = negloglik(theta_eval)
    if not np.isfinite(obj_value) or obj_value >= 1e12:
        raise ValueError("Corrected likelihood is not finite at the supplied estimate.")

    scores = _central_diff_scores(theta_eval, ind_negloglik, bounds, n_obs)
    hessian = approx_hess(theta_eval, negloglik, epsilon=1e-5)
    return _standard_error_result(
        names=names,
        theta=theta_eval,
        bounds=bounds,
        hessian=hessian,
        scores=scores,
        negloglik=negloglik,
    )


def add_standard_errors_for_rows(
    rows: list[pd.Series],
    *,
    project_root: Path,
    model_family: str,
) -> list[dict]:
    specs_by_mean = {
        spec["mean_type"]: spec
        for spec in build_model_specs(load_effective_sample(project_root), include_arx22=True)
    }

    enriched_rows: list[dict] = []
    for row in rows:
        enriched = row.to_dict()
        try:
            se_values = compute_standard_errors_for_row(
                row,
                spec=specs_by_mean[row["mean_type"]],
                model_family=model_family,
            )
            enriched.update(se_values)
        except Exception as exc:
            enriched["se_message"] = f"{type(exc).__name__}: {exc}"
        enriched_rows.append(enriched)
    return enriched_rows


def add_selection_diagnostics(
    df: pd.DataFrame,
    *,
    project_root: Path,
    model_family: str,
    shape_reference: float = DEFAULT_HIGH_SHAPE_REFERENCE,
) -> pd.DataFrame:
    out = df.copy()
    diagnostics = []
    specs_by_mean = {
        spec["mean_type"]: spec
        for spec in build_model_specs(load_effective_sample(project_root), include_arx22=True)
    }

    converged = strict_success_mask(out)
    # The plausibility flag is calibrated to quarterly log likelihoods; it is
    # diagnostic only and left blank for monthly runs.
    loglik_threshold = IMPLAUSIBLY_HIGH_LOGLIK_THRESHOLD if data_frequency() == "quarterly" else np.nan

    for idx, row in out.iterrows():
        diag = {
            "stored_loglik": _row_float(row, "stored_loglik") if "stored_loglik" in row else _row_float(row, "loglik"),
            "stored_AIC": _row_float(row, "stored_AIC") if "stored_AIC" in row else _row_float(row, "AIC"),
            "stored_BIC": _row_float(row, "stored_BIC") if "stored_BIC" in row else _row_float(row, "BIC"),
            "corrected_loglik": np.nan,
            "corrected_AIC": np.nan,
            "corrected_BIC": np.nan,
            "corrected_loglik_delta": np.nan,
            "selection_shape_reference": float(shape_reference),
            "selection_high_shape_density": False,
            "selection_loglik_upper_threshold": float(loglik_threshold),
            "selection_loglik_plausible": False if np.isfinite(loglik_threshold) else np.nan,
            "selection_bounds_ok": False,
            "selection_constraints_ok": False,
            "selection_mean_stationary": False,
            "selection_recursion_init_p": np.nan,
            "selection_recursion_init_n": np.nan,
            "selection_eligible": False,
            "selection_reason": "",
            "selection_persistence_p": np.nan,
            "selection_persistence_n": np.nan,
            "selection_sigma_min": np.nan,
            "selection_max_p_t": np.nan,
            "selection_max_n_t": np.nan,
            "selection_shape_max": np.nan,
            "selection_cond_var_min": np.nan,
            "selection_cond_var_median": np.nan,
            "selection_cond_var_max": np.nan,
            "selection_cond_var_mean": np.nan,
            "selection_variance_band_lower": np.nan,
            "selection_variance_band_upper": np.nan,
            "selection_variance_band_ok": False,
        }
        diag.update(_empty_path_quantile_metrics())

        reasons = []
        if not bool(converged.loc[idx]):
            reasons.append("optimizer did not converge")

        try:
            metrics = _selection_metrics_for_row(
                row,
                model_family=model_family,
                specs_by_mean=specs_by_mean,
            )
            diag.update(metrics)
            diag["corrected_loglik_delta"] = diag["corrected_loglik"] - diag["stored_loglik"]
            corrected_finite = all(
                np.isfinite(diag[col])
                for col in ("corrected_loglik", "corrected_AIC", "corrected_BIC")
            )
            if not corrected_finite:
                reasons.append("nonfinite corrected information criterion")
            elif np.isfinite(loglik_threshold):
                diag["selection_loglik_plausible"] = bool(diag["corrected_loglik"] <= loglik_threshold)
            if not np.isfinite(diag["selection_shape_max"]):
                reasons.append("nonfinite shape path")
            elif diag["selection_shape_max"] >= shape_reference:
                diag["selection_high_shape_density"] = True
            if not np.isfinite(diag["selection_cond_var_min"]) or diag["selection_cond_var_min"] <= 0.0:
                reasons.append("nonpositive conditional variance path")
            if not diag["selection_variance_band_ok"]:
                reasons.append("conditional variance outside [1e-5, 1e5] x residual variance")

            names, theta = _parameter_vector_from_row(row, model_family)
            bounds = _bounds_for_row(specs_by_mean[row["mean_type"]], row["mean_type"], model_family)
            bounds_ok = all(
                (lo is None or value >= lo - 1e-8) and (hi is None or value <= hi + 1e-8)
                for value, (lo, hi) in zip(theta, bounds)
            )
            constraints_ok = _constraints_ok_for_theta(
                theta,
                mean_type=row["mean_type"],
                model_family=model_family,
            )
            mean_stationary = _mean_stationarity_ok(theta, row["mean_type"])
            diag["selection_bounds_ok"] = bool(bounds_ok)
            diag["selection_constraints_ok"] = bool(constraints_ok)
            diag["selection_mean_stationary"] = bool(mean_stationary)
            if not bounds_ok:
                reasons.append("parameter outside documented bounds")
            if not constraints_ok:
                reasons.append("violates documented stability/variance constraints")
            if not mean_stationary:
                reasons.append("mean process is not stationary")
        except Exception as exc:
            reasons.append(f"diagnostics failed: {type(exc).__name__}: {exc}")

        diag["selection_eligible"] = len(reasons) == 0
        diag["selection_reason"] = "eligible" if diag["selection_eligible"] else "; ".join(reasons)
        diagnostics.append(diag)

    out = pd.concat([out.reset_index(drop=True), pd.DataFrame(diagnostics)], axis=1)
    for metric in ("loglik", "AIC", "BIC"):
        corrected_col = f"corrected_{metric}"
        out[metric] = pd.to_numeric(out[corrected_col], errors="coerce")
    return out


def analysis_rows(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    if metric not in df.columns:
        return pd.DataFrame()

    valid = df.dropna(subset=[metric]).copy()
    if valid.empty:
        return valid

    if "selection_eligible" in valid.columns:
        return valid.loc[valid["selection_eligible"].fillna(False)].copy()

    if "success" in valid.columns:
        successful = valid.loc[strict_success_mask(valid)].copy()
        if not successful.empty:
            valid = successful

    return valid


def best_by_metric(df: pd.DataFrame, metric: str) -> pd.Series:
    valid = analysis_rows(df, metric)
    if valid.empty:
        return pd.Series(dtype=object)
    ascending = metric != "loglik"
    return valid.sort_values(metric, ascending=ascending).iloc[0]


def best_by_mean(df: pd.DataFrame, metric: str = "AIC") -> list[pd.Series]:
    valid = analysis_rows(df, metric)
    if valid.empty or "mean_type" not in valid.columns:
        return []

    rows = []
    for mean_type in MEAN_TYPES:
        group = valid.loc[valid["mean_type"] == mean_type]
        if group.empty:
            continue
        ascending = metric != "loglik"
        rows.append(group.sort_values(metric, ascending=ascending).iloc[0])
    return rows


def mean_file_stem(mean_type: str) -> str:
    return MEAN_FILE_STEMS.get(mean_type, re.sub(r"[^A-Za-z0-9]+", "_", str(mean_type)).strip("_"))


def write_mean_split_csvs(df: pd.DataFrame, results_dir: Path) -> list[Path]:
    split_dir = results_dir / "by_mean"
    split_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for mean_type in MEAN_TYPES:
        path = split_dir / f"{mean_file_stem(mean_type)}.csv"
        df.loc[df.get("mean_type") == mean_type].to_csv(path, index=False)
        written.append(path)
    return written


def eligible_result_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[optimizer_success_mask(df) & selection_eligible_mask(df)].copy()


def top_n_by_mean(df: pd.DataFrame, metric: str = "loglik", n: int = TOP_MODELS_PER_MEAN) -> list[pd.Series]:
    valid = analysis_rows(df, metric)
    if valid.empty or "mean_type" not in valid.columns:
        return []

    ascending = metric != "loglik"
    rows: list[pd.Series] = []
    for mean_type in MEAN_TYPES:
        group = valid.loc[valid["mean_type"] == mean_type].sort_values(metric, ascending=ascending)
        for rank, (_, row) in enumerate(group.head(n).iterrows(), start=1):
            ranked = row.copy()
            ranked["rank"] = rank
            rows.append(ranked)
    return rows


def best_overall(df: pd.DataFrame, metric: str = "loglik") -> pd.Series:
    valid = analysis_rows(df, metric)
    if valid.empty:
        return pd.Series(dtype=object)
    ascending = metric != "loglik"
    row = valid.sort_values(metric, ascending=ascending).iloc[0].copy()
    row["rank"] = 1
    return row


def _math_param(row: dict, name: str) -> str:
    estimate = row.get(f"param_{name}", np.nan)
    return format_value(estimate)


def _math_scalar(row: dict, name: str) -> str:
    estimate = row.get(name, np.nan)
    return format_value(estimate)


def _signed_terms(lines: list[str]) -> list[str]:
    """Write a negative coefficient after "+" as a subtraction (`+ -0.1` becomes `- 0.1`)."""
    return [line.replace("+ -", "- ") for line in lines]


def _mean_equation(row: dict) -> list[str]:
    mean_type = row["mean_type"]
    if mean_type == "zero":
        return [
            "$$",
            r"\pi_{t+1} = u_{t+1}",
            "$$",
            "",
            "No conditional mean: inflation itself is the residual.",
        ]
    if mean_type == "constant":
        return [
            "$$",
            r"\pi_{t+1} = SPF_t + u_{t+1}",
            "$$",
            "",
            "No estimated mean-process coefficients.",
        ]
    if mean_type == "ARX(1,0)":
        return [
            "$$",
            rf"\pi_{{t+1}} = {_math_param(row, 'c')} + {_math_param(row, 'rho_1')}\,\pi_t + u_{{t+1}}",
            "$$",
        ]
    if mean_type == "ARX(2,0)":
        return [
            "$$",
            rf"\pi_{{t+1}} = {_math_param(row, 'c')} + {_math_param(row, 'rho_1')}\,\pi_t + {_math_param(row, 'rho_2')}\,\pi_{{t-1}} + u_{{t+1}}",
            "$$",
        ]
    if mean_type == "ARX(1,1)":
        return [
            "$$",
            rf"\pi_{{t+1}} = {_math_param(row, 'c')} + {_math_param(row, 'rho_1')}\,\pi_t + {_math_param(row, 'phi_1')}\,SPF_t + u_{{t+1}}",
            "$$",
        ]
    if mean_type == "ARX(2,1)":
        return [
            "$$",
            rf"\pi_{{t+1}} = {_math_param(row, 'c')} + {_math_param(row, 'rho_1')}\,\pi_t + {_math_param(row, 'rho_2')}\,\pi_{{t-1}} + {_math_param(row, 'phi_1')}\,SPF_t + u_{{t+1}}",
            "$$",
        ]
    if mean_type == "ARX(2,2)":
        return [
            "$$",
            rf"\pi_{{t+1}} = {_math_param(row, 'c')} + {_math_param(row, 'rho_1')}\,\pi_t + {_math_param(row, 'rho_2')}\,\pi_{{t-1}} + {_math_param(row, 'phi_1')}\,SPF_t + {_math_param(row, 'phi_2')}\,SPF_{{t-1}} + u_{{t+1}}",
            "$$",
        ]
    raise ValueError(f"Unknown mean_type {mean_type!r}.")


def _volatility_equation(row: dict, model_family: str) -> list[str]:
    if model_family in RESTRICTIONS:
        lines = _volatility_equation(expand_row(row, model_family), "full")
        sp = _math_param(row, "sigma_p")
        loading = "phi_p" if model_family == "symmetric_p" else "phi_p_plus"
        shock = r"u_{t-1}^2" if model_family == "symmetric_p" else r"(u_{t-1}^+)^2"
        for i, line in enumerate(lines):
            if line.startswith("p_t &="):
                lines[i] = (rf"p_t &= {_math_param(row, 'p0')} + {_math_param(row, 'rho_p')}\,p_{{t-1}}"
                            rf" + \frac{{{_math_param(row, loading)}}}{{2({sp})^2}}\,{shock},\\")
        return lines
    sp = _math_param(row, "sigma_p")
    sn = _math_param(row, "sigma_n")
    lines = [
        "$$",
        r"\begin{aligned}",
        rf"u_t &= {sp}\,\omega_{{p,t}} - {sn}\,\omega_{{n,t}},\\",
        r"\omega_{p,t} &\sim \tilde{\Gamma}(p_t,1),\qquad \omega_{n,t}\sim \tilde{\Gamma}(n_t,1).",
        r"\end{aligned}",
        "$$",
        "",
        "$$",
        r"\begin{aligned}",
    ]

    if model_family == "badgood":
        lines.extend(
            [
                rf"p_t &= {_math_param(row, 'p0')} + {_math_param(row, 'rho_p')}\,p_{{t-1}} + \frac{{{_math_param(row, 'phi_p')}}}{{2({sp})^2}}\,u_{{t-1}}^2,\\",
                rf"n_t &= {_math_param(row, 'n0')} + {_math_param(row, 'rho_n')}\,n_{{t-1}} + \frac{{{_math_param(row, 'phi_n')}}}{{2({sn})^2}}\,u_{{t-1}}^2",
            ]
        )
    elif model_family == "id":
        lines.extend(
            [
                rf"p_t &= {_math_param(row, 'p0')} + {_math_param(row, 'rho_p')}\,p_{{t-1}} + \frac{{{_math_param(row, 'phi_p_plus')}}}{{2({sp})^2}}\,(u_{{t-1}}^+)^2,\\",
                rf"n_t &= {_math_param(row, 'n0')} + {_math_param(row, 'rho_n')}\,n_{{t-1}} + \frac{{{_math_param(row, 'phi_n_minus')}}}{{2({sn})^2}}\,(u_{{t-1}}^-)^2",
            ]
        )
    elif model_family == "full":
        lines.extend(
            [
                rf"p_t &= {_math_param(row, 'p0')} + {_math_param(row, 'rho_p')}\,p_{{t-1}} + \frac{{{_math_param(row, 'phi_p_plus')}}}{{2({sp})^2}}\,(u_{{t-1}}^+)^2 + \frac{{{_math_param(row, 'phi_p_minus')}}}{{2({sp})^2}}\,(u_{{t-1}}^-)^2,\\",
                rf"n_t &= {_math_param(row, 'n0')} + {_math_param(row, 'rho_n')}\,n_{{t-1}} + \frac{{{_math_param(row, 'phi_n_plus')}}}{{2({sn})^2}}\,(u_{{t-1}}^+)^2 + \frac{{{_math_param(row, 'phi_n_minus')}}}{{2({sn})^2}}\,(u_{{t-1}}^-)^2",
            ]
        )
    elif model_family == "constant_p":
        lines.extend(
            [
                rf"p_t &= {_math_param(row, 'p0')},\\",
                rf"n_t &= {_math_param(row, 'n0')} + {_math_param(row, 'rho_n')}\,n_{{t-1}} + \frac{{{_math_param(row, 'phi_n_plus')}}}{{2({sn})^2}}\,(u_{{t-1}}^+)^2 + \frac{{{_math_param(row, 'phi_n_minus')}}}{{2({sn})^2}}\,(u_{{t-1}}^-)^2",
            ]
        )
    elif model_family == "constant_n":
        lines.extend(
            [
                rf"p_t &= {_math_param(row, 'p0')} + {_math_param(row, 'rho_p')}\,p_{{t-1}} + \frac{{{_math_param(row, 'phi_p_plus')}}}{{2({sp})^2}}\,(u_{{t-1}}^+)^2 + \frac{{{_math_param(row, 'phi_p_minus')}}}{{2({sp})^2}}\,(u_{{t-1}}^-)^2,\\",
                rf"n_t &= {_math_param(row, 'n0')}",
            ]
        )
    elif model_family == "symmetric":
        lines.extend(
            [
                rf"p_t &= {_math_param(row, 'p0')} + {_math_param(row, 'rho')}\,p_{{t-1}} + \frac{{{_math_param(row, 'phi_plus')}}}{{2({sp})^2}}\,(u_{{t-1}}^+)^2 + \frac{{{_math_param(row, 'phi_minus')}}}{{2({sp})^2}}\,(u_{{t-1}}^-)^2,\\",
                rf"n_t &= {_math_param(row, 'n0')} + {_math_param(row, 'rho')}\,n_{{t-1}} + \frac{{{_math_param(row, 'phi_plus')}}}{{2({sn})^2}}\,(u_{{t-1}}^+)^2 + \frac{{{_math_param(row, 'phi_minus')}}}{{2({sn})^2}}\,(u_{{t-1}}^-)^2",
            ]
        )
    elif model_family == "full_egarch":
        lines.extend(
            [
                rf"\ln p_t &= {_math_param(row, 'omega_p')} + {_math_param(row, 'beta_p')}\,\ln p_{{t-1}} + {_math_param(row, 'alpha_p')}\,\left(|z_{{t-1}}| - \sqrt{{2/\pi}}\right) + {_math_param(row, 'gamma_p')}\,z_{{t-1}},\\",
                rf"\ln n_t &= {_math_param(row, 'omega_n')} + {_math_param(row, 'beta_n')}\,\ln n_{{t-1}} + {_math_param(row, 'alpha_n')}\,\left(|z_{{t-1}}| - \sqrt{{2/\pi}}\right) + {_math_param(row, 'gamma_n')}\,z_{{t-1}},\\",
                rf"z_t &= u_t/\sigma_t,\qquad \sigma_t^2 = ({sp})^2\,p_t + ({sn})^2\,n_t",
            ]
        )
    else:
        raise ValueError(f"Unknown model_family {model_family!r}.")

    lines.extend([r"\end{aligned}", "$$"])
    return lines


def _append_parameter_table(lines: list[str], row: dict, names: list[str]) -> None:
    lines.extend(
        [
            "| Parameter | Estimate | Std. Error |",
            "|---|---:|---:|",
        ]
    )
    rough = {name: row.get(f"se_method_{name}") for name in names
             if isinstance(row.get(f"se_method_{name}"), str) and row.get(f"se_method_{name}")}
    for name in names:
        lines.append(
            f"| {parameter_label(name)} | {format_value(row.get(f'param_{name}'))} | "
            f"{format_se(row.get(f'se_{name}'))}{chr(0x2020) if name in rough else ''} |"
        )
    lines.append("")
    if rough:
        methods = "; ".join(f"{parameter_label(name)}: {how}" for name, how in rough.items())
        lines.extend([ROUGH_SE_NOTE.format(methods=methods), ""])


def _append_top20_section(
    lines: list[str],
    mean_type: str,
    rows: list[dict],
    *,
    model_family: str,
    model_param_names: list[str],
) -> None:
    lines.extend([f"## {mean_type}", ""])
    if not rows:
        lines.extend(["No eligible estimates found for this mean process.", ""])
        return

    lines.extend(
        [
            f"Top {len(rows)} admissible estimates ranked by corrected log likelihood.",
            "",
            "| Rank | Seed | Draw | LogLik | AIC | BIC |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {format_int(row.get('rank'))} | {format_int(row.get('seed'))} | {format_int(row.get('draw'))} | "
            f"{format_value(row.get('loglik'))} | {format_value(row.get('AIC'))} | {format_value(row.get('BIC'))} |"
        )
    lines.append("")

    names = MEAN_PARAM_NAMES[mean_type] + model_param_names
    for row in rows:
        lines.extend(
            [
                f"### Rank {format_int(row.get('rank'))}: Seed {format_int(row.get('seed'))}, Draw {format_int(row.get('draw'))}",
                "",
                f"- LogLik: `{format_value(row.get('loglik'))}`; AIC: `{format_value(row.get('AIC'))}`; BIC: `{format_value(row.get('BIC'))}`",
                f"- Selection diagnostics: `{row.get('selection_reason', 'NA')}`",
                "",
                "Mean process:",
                "",
            ]
        )
        lines.extend(_signed_terms(_mean_equation(row)))
        lines.extend(["", "BEGE volatility process:", ""])
        lines.extend(_signed_terms(_volatility_equation(row, model_family)))
        lines.extend(["", "Parameter table:", ""])
        _append_parameter_table(lines, row, names)


def _bool_text(value) -> str:
    if pd.isna(value):
        return "NA"
    return "yes" if bool(value) else "no"


def _append_path_quantile_table(lines: list[str], row: dict) -> None:
    rows = [
        (r"$p_t$", "selection_p_t"),
        (r"$n_t$", "selection_n_t"),
        (r"$\sigma_t^2$", "selection_cond_var"),
        (r"$\kappa_{3,t}$", "selection_cond_skewness"),
        (r"$\kappa_{4,t}$", "selection_cond_excess_kurtosis"),
    ]
    if not any(f"{prefix}_median" in row for _, prefix in rows):
        return

    lines.extend(
        [
            "Empirical path quantiles:",
            "",
            "| Series | 5% | Median | 95% |",
            "|---|---:|---:|---:|",
        ]
    )
    for label, prefix in rows:
        lines.append(
            f"| {label} | {format_value(row.get(f'{prefix}_q05'))} | "
            f"{format_value(row.get(f'{prefix}_median'))} | {format_value(row.get(f'{prefix}_q95'))} |"
        )
    lines.append("")


def _append_best_model_section(
    lines: list[str],
    row: dict | None,
    *,
    model_family: str,
    model_param_names: list[str],
) -> None:
    lines.extend(["## Selected Best Model", ""])
    if not row:
        lines.extend(["No eligible estimates found for best-model selection.", ""])
        return

    mean_type = row["mean_type"]
    nobs, period = effective_sample_period()
    lines.extend(
        [
            "Best admissible estimate ranked by corrected log likelihood.",
            "",
            "| Mean | Seed | Draw | LogLik | AIC | BIC | N | Sample |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
            f"| {mean_type} | {format_int(row.get('seed'))} | {format_int(row.get('draw'))} | "
            f"{format_value(row.get('loglik'))} | {format_value(row.get('AIC'))} | {format_value(row.get('BIC'))} | "
            f"{nobs} | {period} |",
            "",
        ]
    )
    _append_path_quantile_table(lines, row)
    lines.extend(["Mean process:", ""])
    lines.extend(_signed_terms(_mean_equation(row)))
    lines.extend(["", "BEGE volatility process:", ""])
    lines.extend(_signed_terms(_volatility_equation(row, model_family)))
    lines.extend(["", "Parameter table:", ""])
    _append_parameter_table(lines, row, MEAN_PARAM_NAMES[mean_type] + model_param_names)


def write_markdown_summary(
    df: pd.DataFrame,
    summary_path: Path,
    title: str,
    model_param_names: list[str],
    best_loglik_row: dict | None = None,
    model_family: str | None = None,
) -> None:
    model_family = model_family or ""
    observed_means = set(df.get("mean_type", pd.Series(dtype=str)).dropna().unique())
    missing_means = [mean_type for mean_type in MEAN_TYPES if mean_type not in observed_means]
    eligible_count = int(df.get("selection_eligible", pd.Series(False, index=df.index)).fillna(False).sum())
    converged_count = int(strict_success_mask(df).sum())

    lines = [
        "```{raw:typst}",
        "#set page(margin: auto)",
        "```",
        "",
        f"# {title}",
        "",
        f"Generated: `{datetime.now().isoformat(timespec='seconds')}`",
        f"Total estimations: `{len(df)}`",
        f"Converged estimations: `{converged_count}`",
        f"Eligible estimations for best-model selection: `{eligible_count}`",
        "",
        "This report shows only the single likelihood-best admissible estimate. "
        "Standard errors are computed at the reporting stage and reported in the parameter table.",
        "",
    ]
    append_csv_links(lines, summary_path.parent)

    if missing_means:
        lines.extend(
            [
                "```{warning}",
                "Missing expected mean process results: " + ", ".join(missing_means),
                "```",
                "",
            ]
        )

    _append_best_model_section(
        lines,
        best_loglik_row,
        model_family=model_family,
        model_param_names=model_param_names,
    )

    summary_path.write_text("\n".join(lines), encoding="utf-8")


def cleaned_csv_view(df: pd.DataFrame, *, include_path_quantiles: bool = False) -> pd.DataFrame:
    retained_selection_cols = set(_path_quantile_columns()) if include_path_quantiles else set()
    drop_cols = [
        col
        for col in df.columns
        if col in REPORT_DROP_COLUMNS
        or col.startswith("se_")
        or (col.startswith("selection_") and col not in retained_selection_cols)
        or col.startswith("corrected_")
    ]
    return df.drop(columns=drop_cols, errors="ignore")


def selection_diagnostics_view(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "seed",
        "draw",
        "mean_type",
        "success",
        "optimizer_success",
        "status",
        "loglik",
        "AIC",
        "BIC",
        "stored_loglik",
        "stored_AIC",
        "stored_BIC",
        "corrected_loglik",
        "corrected_AIC",
        "corrected_BIC",
        "corrected_loglik_delta",
        "selection_eligible",
        "selection_reason",
        "selection_shape_reference",
        "selection_high_shape_density",
        "selection_loglik_upper_threshold",
        "selection_loglik_plausible",
        "selection_bounds_ok",
        "selection_constraints_ok",
        "selection_mean_stationary",
        "selection_variance_band_ok",
        "selection_variance_band_lower",
        "selection_variance_band_upper",
        "selection_recursion_init_p",
        "selection_recursion_init_n",
        "selection_shape_max",
        "selection_max_p_t",
        "selection_max_n_t",
        "selection_sigma_min",
        "selection_persistence_p",
        "selection_persistence_n",
        "selection_cond_var_min",
        "selection_cond_var_median",
        "selection_cond_var_max",
        "selection_cond_var_mean",
        *_path_quantile_columns(),
    ]
    return df[[col for col in dict.fromkeys(cols) if col in df.columns]]


def path_quantile_diagnostics_view(df: pd.DataFrame) -> pd.DataFrame:
    id_cols = [
        "seed",
        "draw",
        "random_state",
        "mean_type",
        "success",
        "optimizer_success",
        "status",
        "loglik",
        "AIC",
        "BIC",
        "corrected_loglik",
        "corrected_AIC",
        "corrected_BIC",
        "selection_eligible",
        "selection_reason",
        "recursion_init_p",
        "recursion_init_n",
    ]
    param_cols = [col for col in df.columns if col.startswith("param_")]
    cols = id_cols + param_cols + _path_quantile_columns()
    return df[[col for col in cols if col in df.columns]]


def seed_range_from_env():
    start_raw = os.environ.get("START_ID")
    end_raw = os.environ.get("END_ID")
    start = int(start_raw) if start_raw else None
    end = int(end_raw) if end_raw else None
    return start, end


def seed_from_path(path: Path):
    match = DRAW_FILE_RE.match(path.name)
    if match is None:
        return None
    return int(match.group(1))


def filter_csv_files(csv_files: list[Path], start_seed, end_seed) -> list[Path]:
    if start_seed is None and end_seed is None:
        return csv_files

    selected = []
    for path in csv_files:
        seed = seed_from_path(path)
        if seed is None:
            continue
        if start_seed is not None and seed < start_seed:
            continue
        if end_seed is not None and seed > end_seed:
            continue
        selected.append(path)
    return selected


def collect_results(
    script_dir: Path,
    title: str,
    model_param_names: list[str],
    model_family: str,
    report_mean_types: list[str] | None = None,
) -> None:
    frequency = data_frequency()
    default_results_dir = script_dir / ("results" if frequency == "quarterly" else "results_monthly")
    readme_path = script_dir / ("README.md" if frequency == "quarterly" else "README_monthly.md")
    if frequency == "monthly":
        title = f"{title} (Monthly)"
    output_root = Path(os.environ.get("BEGE_COLLECT_OUTPUT_DIR", script_dir / "output"))
    results_dir = Path(os.environ.get("BEGE_COLLECT_RESULTS_DIR", default_results_dir))
    raw_dir = output_root / "raw"
    results_dir.mkdir(parents=True, exist_ok=True)
    print(f"Data: {effective_sample_path(script_dir.parents[1])} ({frequency}); raw: {raw_dir}; results: {results_dir}")

    start_seed, end_seed = seed_range_from_env()
    csv_files = filter_csv_files(sorted(raw_dir.glob("draw_*.csv")), start_seed, end_seed)
    used_merged_results = False
    if not csv_files:
        range_note = ""
        if start_seed is not None or end_seed is not None:
            range_note = f" for START_ID={start_seed}, END_ID={end_seed}"
            raise FileNotFoundError(f"No per-seed CSV files found in: {raw_dir}{range_note}")
        merged_path = results_dir / "all_estimations.csv"
        if not merged_path.exists():
            raise FileNotFoundError(f"No per-seed CSV files found in: {raw_dir}")
        all_results = pd.read_csv(merged_path)
        used_merged_results = True
    else:
        frames = [pd.read_csv(path) for path in csv_files]
        all_results = pd.concat(frames, ignore_index=True)

    key_cols = ["seed", "draw", "mean_type"]
    if set(key_cols).issubset(all_results.columns):
        all_results = all_results.drop_duplicates(subset=key_cols, keep="last")

    all_results = all_results.sort_values(["mean_type", "seed", "draw"]).reset_index(drop=True)

    all_results_with_diagnostics = add_selection_diagnostics(
        all_results,
        project_root=script_dir.parents[1],
        model_family=model_family,
    )
    path_quantile_path = results_dir / "path_quantile_diagnostics.csv"
    path_quantile_diagnostics_view(all_results_with_diagnostics).to_csv(
        path_quantile_path,
        index=False,
    )
    report_candidates = all_results_with_diagnostics
    if report_mean_types is not None:
        report_candidates = report_candidates.loc[report_candidates["mean_type"].isin(report_mean_types)]
    selected_best = best_overall(report_candidates, "loglik")
    best_loglik_rows = []
    if not selected_best.empty:
        best_loglik_rows = add_standard_errors_for_rows(
            [selected_best],
            project_root=script_dir.parents[1],
            model_family=model_family,
        )

    split_paths: list[Path] = []
    if not used_merged_results:
        cleaned_results = cleaned_csv_view(all_results_with_diagnostics)
        cleaned_results.to_csv(results_dir / "all_estimations.csv", index=False)
        by_mean_results = cleaned_csv_view(
            eligible_result_rows(all_results_with_diagnostics),
            include_path_quantiles=True,
        )
        split_paths = write_mean_split_csvs(by_mean_results, results_dir)
        selection_diagnostics_view(all_results_with_diagnostics).to_csv(
            results_dir / "selection_diagnostics.csv",
            index=False,
        )
    stale_se_path = results_dir / "best_loglik_top20_with_se.csv"
    if stale_se_path.exists():
        stale_se_path.unlink()
    best_se_path = results_dir / "best_loglik_with_se.csv"
    pd.DataFrame(best_loglik_rows).to_csv(best_se_path, index=False)
    summary_path = results_dir / "best_model.md"
    write_markdown_summary(
        all_results_with_diagnostics,
        summary_path,
        title,
        model_param_names,
        best_loglik_row=best_loglik_rows[0] if best_loglik_rows else None,
        model_family=model_family,
    )
    if report_mean_types is not None:
        summary_path.write_text(
            summary_path.read_text(encoding="utf-8").replace(
                "This report shows only the single likelihood-best admissible estimate.",
                "This report shows the single likelihood-best admissible estimate among "
                + ", ".join("SPF forecast" if mean == "constant" else mean for mean in report_mean_types)
                + ". The CSV files retain the complete research search.",
            ), encoding="utf-8",
        )
    if results_dir.resolve() == default_results_dir.resolve():
        readme_path.write_text(
            readme_markdown_from_best_model(summary_path.read_text(encoding="utf-8")),
            encoding="utf-8",
        )

    if start_seed is not None or end_seed is not None:
        print(f"Seed file filter: START_ID={start_seed}, END_ID={end_seed}")
    if used_merged_results:
        print(f"Read existing merged results from {results_dir / 'all_estimations.csv'}")
    else:
        print(f"Read {len(csv_files)} raw file(s).")
        print(f"Wrote {results_dir / 'all_estimations.csv'}")
        print(f"Wrote {len(split_paths)} mean-process CSV file(s) under {results_dir / 'by_mean'}")
        print(f"Wrote {results_dir / 'selection_diagnostics.csv'}")
    print(f"Wrote {path_quantile_path}")
    print(f"Wrote {best_se_path}")
    print(f"Wrote {summary_path}")
    if results_dir.resolve() == default_results_dir.resolve():
        print(f"Wrote {readme_path}")
