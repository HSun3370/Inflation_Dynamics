# AGENTS.md

This file defines mandatory context and consistency rules for Codex contributions in this repository.

## Scope
These instructions apply to the entire project tree.

## Mandatory Context Loading
Before making or reviewing any model-related change, read these files listed in myst.yml--project--exports--articles first. If one of these files is empty or incomplete, do not invent missing model settings. Keep existing code behavior unchanged for that component and note the gap.

## Canonical Project Settings
When implementing, refactoring, documenting, or testing estimation code, keep these settings consistent unless the user explicitly requests a change.

### Shared Data and Residual Definitions
- Use common notation from `README.md`: inflation `pi_t`, expectation `hat(pi)_t`, residual `u_t`, and split residuals `u_t+`, `u_t-`.
- Keep residual definition consistent across modules: `u_t = pi_t - hat(pi)_t`.

### Effective Sample and Initialization
- Always use the newest data vintage: the trimmed effective samples in `DataSummary/Aggregate_CPI_inflation_Quarterly.pkl` and `DataSummary/Aggregate_CPI_inflation_Monthly.pkl`, whose windows and sizes are recorded in `DataSummary/data_vintage.json` and the Current Vintage block of `DataSummary/README.md`. Current vintage (2026-10-20): quarterly `1969Q2` to `2026Q3` (`230` observations); monthly `1969M2` to `2026M9` (`692` months, no missing values). Never estimate from the 2023 reference workbook or an older workbook.
- Data decision (approved by the user on 2026-10-20): CPIAUCSL months that BLS did not publish inside the sample are filled by geometric (log-linear) interpolation between the nearest published months. Currently this applies only to `2025M10` (no October 2025 CPI because of the federal shutdown), so monthly inflation in `2025M10`--`2025M11` is constructed rather than observed; the quarterly series is unaffected. Do not change this convention or drop these months without the user's approval, and keep the data-decision box in `DataSummary/README.md` in sync (the PDF prints that box as a footnote to the monthly-inflation construction rule, built from it by `scripts/build_report.py`; user request 2026-12-21).
- Refresh the data only through the routine in `DataSummary/README.md` (`update_inflation_data.py`, then `data_summary.py`), which verifies the construction against the reference workbook `DataSummary/Aggregate_CPI_inflation_20230513.xls`. Keep that reference workbook unchanged.
- Committed results and vintages: all committed estimation results (OLS mean processes, GARCH family, regime switching, BEGE; quarterly and monthly) are estimated on the 2026-10-20 vintage. The exception is the BEGE density-evaluator accuracy check in `BEGE_GARCH/BEGE_Density/`, which uses ARX(1,1) residuals from `1969Q2`--`2022Q4` (`215` observations, 2023 vintage). Likelihoods are not comparable across vintages.
- Use the same estimation sample across mean and volatility specifications unless the task explicitly studies sample sensitivity.
- For all estimation exercises, treat the effective sample size at a given frequency and data vintage as fixed and comparable across models.
- If lagged regressors (for example `Inflation_lag_1`, `Inflation_lag_2`, `SPF_lag_1`) are already precomputed in the effective-sample dataset, use them directly rather than trimming observations again.
- For GARCH-type pre-sample recursion terms, initialize missing pre-sample variance states with the model-implied unconditional variance where applicable.

### Mean Process Menu
From `MeanProcess/README.md`, keep mean-model options aligned with:
- Zero
- SPF forecast (internal key `constant` / `Constant` / `Constant_anchor`)
- ARX(1,0)
- ARX(1,1)
- ARX(2,0)
- ARX(2,1)
- ARX(2,2)

Name of the SPF mean (user decision 2026-12-22): the mean $\hat\pi_{t+1}=SPF_t$ with no estimated mean coefficients is called **SPF forecast** in every report, table, generated markdown, and document, because the former name "Constant" was confused with a constant expected inflation and with the Constant BEGE volatility specification. The internal keys and saved-result names are unchanged, so committed results still load: BEGE `mean_type="constant"` and `by_mean/constant.csv`, GARCH `Constant_anchor` (and the saved `mean_label` column), regime-switching `mean_process="Constant"`, and the `mean_type` column of `BEGE_GARCH/model_selection/results*/all_combinations.csv`. Generators map these keys to the label when they write markdown. Do not rename the volatility specifications Constant BEGE, Constant-p Full BEGE, or Constant-n Full BEGE, and keep "constant" where it means an intercept or a time-invariant quantity. Notes written before 2026-12-22 (audits, density test records, `Archive/`) keep the old name.

ARX(1,0) and ARX(2,0) (pure AR, no SPF terms) were added by the user on 2026-11-10 for all volatility models (GARCH family and BEGE); they use the precomputed inflation-lag columns. Regime-switching keeps its own menu (see `RegimeSwitching/README.md`). In the GARCH script, model ids and seeds follow `MEAN_ADDITION_ROUNDS`, so the earlier 144 combinations keep their ids `M001`--`M144` and the new means are `M145`--`M216`.

Zero (no conditional mean, $\pi_{t+1}=u_{t+1}$: inflation itself is the residual, no mean parameters) was added by the user on 2026-11-29 for the OLS benchmark and every volatility model, and was part of the report menu until 2026-12-22. It was estimated without re-running the other means: GARCH ids `M217`--`M252` (third `MEAN_ADDITION_ROUNDS` round); regime-switching `R18`--`R19` (variance-only switching, appended last so `R01`--`R17` keep their ids and label-based seeds); BEGE seed jobs restricted with `BEGE_MEAN_TYPES=zero`, which write `draw_<seed>_zero.csv` beside the six-mean `draw_<seed>.csv` and draw the same starts as a full search. The BEGE estimators handle Zero through their no-parameter `constant` branch (`bege_batch.estimator_mean_type`). Report menu (user decision 2026-12-22): Zero is no longer reported. Its estimates stay in the result CSVs (and in the research tables that list every estimated mean, as for ARX(1,0) and ARX(2,0)), and `scripts/report_scope.py` removes it from the PDF, which stops if Zero remains. The report menu is SPF forecast, ARX(1,1), ARX(2,1), ARX(2,2).

Model selection with and without the SPF forecast mean (user decision 2026-12-22, restoring the 2026-11-25 advisor request; the 2026-12-21 decision to report only selections over all means was a misreading of that request and is withdrawn): every reported model selection (GARCH family, regime switching, BEGE, and the cross-class Model Comparison) is reported for two candidate sets, side by side: all report means, and the report means without the SPF forecast mean ($\hat\pi_{t+1}=SPF_t$, no estimated mean coefficients), which the OLS regressions reject and whose residuals remain autocorrelated. The generators are `GARCH/estimate_garch_results.py` (overall table plus per-family tables for both sets), `RegimeSwitching/estimate_regime_switching_models.py` (`build_selection_markdown`), `BEGE_GARCH/model_selection/select_bege_models.py` (`CANDIDATE_SETS`; standard errors for every distinct pick), and `ModelComparison/compare_models.py` (`model_comparison.md`, the Model Comparison section of the PDF, after the BEGE results). GARCH selection tables report LogLik, AIC, and BIC.

For BEGE runs, default to skipping ARX(2,2) unless explicitly requested, matching documented practice.

### GARCH Family Settings
From `GARCH/README.md`:
- Supported volatility families: GARCH, GJR-GARCH, EGARCH.
- Supported innovation distributions: Normal, standardized Student's t, and two-component Gaussian mixture.
- Enforce stationarity/positivity constraints appropriate to each model form.
- Keep EGARCH centering convention consistent with project documentation (fixed `sqrt(2/pi)` convention unless explicitly changed project-wide).
- Random starts (see `GARCH/README.md`): 5,000 starts per model combination (start 1 is the `arch` default), one CBS Grid job per combination via `GARCH/submit_garch_grid.sh`. Every random start is drawn inside `arch`'s bounds/constraints and the stationary region; do not narrow the documented draw ranges without the user's approval.
- Admissibility of a reported GARCH-family estimate: SLSQP success and `arch` convergence flag 0; first-order (KKT) residual at most `0.005*T` (after up to five SLSQP restarts from the candidate's own solution); volatility stationarity with margin `1e-6`; inflation-lag AR roots inside the unit circle; and, for the Gaussian mixture, component-variance ratio `min/max >= 0.01` (user-approved 2026-10-20). If none passes, report the best converged first-order-valid fit and flag it in `selection_status`.
- For GJR-GARCH, report both the `arch` indicator coefficient (`gamma_i - alpha_i`) and the README negative-shock coefficient `gamma_i = alpha_i + (gamma_i - alpha_i)`, whose standard error uses the delta method on the robust covariance including the covariance term.

### BEGE Model Specification Menu

For `BEGE_GARCH`, the canonical BEGE volatility specification menu consists of exactly five specifications unless the user explicitly requests otherwise:

1. `BadGood_BEGE`
2. `Constant_BEGE`
3. `Full_BEGE`
4. `InflationDeflation_BEGE`
5. `Symmetric_BEGE`

When implementing, refactoring, documenting, or testing BEGE estimation code:

* Keep these five BEGE specifications aligned across code, scripts, result collection, and documentation.
* Do not silently add, remove, rename, or merge BEGE specifications.
* If a BEGE specification is intentionally excluded from a run, state the reason explicitly in the script output, logs, or accompanying documentation.
* For BEGE runs, continue to run all seven mean processes (six before 2026-11-29, plus Zero) unless explicitly requested, consistent with documented practice.
* When submitting jobs in server, don't compute SE of paramters. When reporting the best results, compute SE for the best models and report them in md file. 
User-requested extensions (2026-11-14): `SymmetricP_BEGE` imposes
`phi_p_plus = phi_p_minus = phi_p`; `PositiveOnlyP_BEGE` imposes `phi_p_minus = 0`.
Both retain the full n recursion, use nine free volatility parameters, and follow
the same bounds, initialization, 10-job/40-draw/25-start protocol, collection checks,
and quarterly/monthly samples as Full BEGE. Their six-mean research searches retain
pure-AR results; the PDF excludes those two means as previously requested.

### BEGE Random-Start Estimation Protocol

BEGE likelihood maximization uses randomized initial starts. For server-side production runs, the canonical search protocol is:

* Submit `10` independent jobs for each BEGE volatility specification and frequency (reduced from `50` by the user on 2026-11-10 to save computation).
* Within each job, use:

  ```python
  parser.add_argument("--n-draws", type=int, default=40, help="Number of random draws per mean specification")
  parser.add_argument("--n-starts", type=int, default=25, help="MLE restarts per draw")
  ```
* Therefore, for each mean-model and BEGE-volatility-specification pair, the intended production search covers:

  ```text
  10 jobs × 40 draws per job × 25 starts per draw = 10,000 starting points
  ```

When modifying estimation scripts:

* Preserve this job/draw/start interpretation unless the user explicitly requests a change.
* Do not reinterpret `--n-draws` or `--n-starts` in a way that changes the total number of candidate starting points.
* Ensure job-level random seeds or job identifiers generate independent randomized starts across the 10 jobs.
* Result aggregation must treat the 10 jobs as one combined search for the same model, mean process, and BEGE specification.
* Mean-parameter starting values are drawn uniformly from OLS-centered intervals `theta_hat ± 2 SE` computed on the estimation sample at run time (HAC(12) standard errors, as in `MeanProcess/`); do not hard-code them.
* BEGE is estimated at both frequencies. `FREQUENCY=quarterly|monthly` in the submit scripts (exported to Python as `BEGE_FREQUENCY`) selects the effective-sample pickle, writes raw output to a scratch folder named by frequency and data vintage, and writes collected results to `results/` and `README.md` (quarterly) or `results_monthly/` and `README_monthly.md` (monthly). `BEGE_GARCH/submit_bege_grid.sh` submits every specification at both frequencies.

### BEGE Best-Model Collection Checks

When collecting, ranking, or summarizing best BEGE estimates, do not rely only on optimizer convergence or likelihood value. The best-model collection stage must also check the relevant admissibility conditions below.

#### Mean-Process Stationarity

For any estimated mean process with autoregressive inflation lags, impose the AR stationarity condition using the estimated coefficients on inflation lags.

* For `ARX(1,n)`, use the coefficient on `Inflation_lag_1`.
* For `ARX(2,n)`, use the coefficients on `Inflation_lag_1` and `Inflation_lag_2`.
* Conduct the unit-circle check for the implied AR polynomial.
* Reject or flag estimates whose AR roots do not satisfy the stationarity condition.
* Use only the inflation-lag coefficients for this check; do not include SPF or other exogenous-regressor coefficients in the AR stationarity polynomial.

#### BEGE Shape-Process Checks

For BEGE shape processes, compute the recursive shape states `p_t` and `n_t` from the estimated recursion. The implied conditional variance at time `t` is:

```text
Var_t = sigma_p^2 * p_t + sigma_n^2 * n_t
```

The collection stage must verify that the shape states and the implied variance are finite and positive for all effective-sample observations `t`.

Do not impose an EWMA implied-variance bound on `Var_t`, either in optimization or in post-estimation filtering. The user dropped it on 2026-11-10. A paired test with the full 50,000 starts on the 2026-10-20 vintage showed that it never binds at a converged estimate. The parameter bounds and stability restrictions below already keep `Var_t` finite. The estimators keep `enforce_variance_bounds` only as an off-by-default option for replicating that test, and the collectors no longer check the bound.

Variance band (user decisions 2026-12-21): the implied conditional variance `Var_t` must stay within `[1e-5 V, 1e5 V]` at every date, where `V` is the sample variance of that model's residuals `u_t` (`bege_variance_band` in `BEGE_GARCH/BEGE_GARCH.py`). Every BEGE estimator imposes the band during estimation, as a penalty (`enforce_variance_band=True`, the default; at a trial point `V` uses that point's residuals), and every BEGE collector, for both densities, rejects an estimate that leaves it. Of the committed searches, only BEGE-EGARCH ran with the penalty: with the exact density its log-shape recursion otherwise reaches shapes near `exp(50)`. The band binds at no estimate of the other nine committed searches, so the user decided not to re-estimate them. It is not the EWMA bound above, which stays off.

When changing BEGE shape-process logic:

* Keep `sigma_p`, `sigma_n`, shape states, persistence terms, and shock-load terms within their documented bounds.
* Preserve documented BEGE stability restrictions, including persistence-plus-loading restrictions where applicable.
* If the optimizer imposes these constraints directly, the collection stage should still re-check them before reporting final best estimates.

### BEGE Result Aggregation and Reporting

When summarizing BEGE results across random-start jobs:

* Aggregate all valid estimates across the 10 jobs for the same mean process and BEGE specification.
* Rank admissible estimates by maximized log likelihood within each mean process.
* Write cleaned estimation outputs split by mean process under `results/`, using stable filenames:
  * `zero.csv`
  * `constant.csv`
  * `ARX_1_0.csv`
  * `ARX_1_1.csv`
  * `ARX_2_0.csv`
  * `ARX_2_1.csv`
  * `ARX_2_2.csv`
* In `results/best_model.md`, report only the single best admissible estimate for each BEGE specification, ranked by maximized log likelihood.
* Cross-specification selection (user-requested 2026-11-25): because the likelihood-best estimate favors the richest mean, the report compares BEGE models by AIC and BIC instead of printing the per-specification pages. `BEGE_GARCH/model_selection/select_bege_models.py` tabulates, for every reported specification and report mean, the best admissible estimate with k, LogLik, AIC, and BIC; selects the AIC- and BIC-best pairs over all report means and over the report means without the SPF forecast mean; computes standard errors for those selected estimates only; and writes `BEGE_GARCH/model_selection/README.md` and `README_monthly.md`. Rerun it after every BEGE collection.
* Compute standard errors only at the result-reporting stage for the reported best estimate; do not compute standard errors in server-side raw search jobs unless the user explicitly requests it.
* In generated `results/best_model.md` markdown, format reported numeric estimates, standard errors, likelihood criteria, and diagnostic table values with exactly four digits after the decimal point.
* In every BEGE best-model summary table, report the number of observations `N` and the sample period (first--last period of the effective sample, e.g. `1969Q2--2026Q3`) next to LogLik, AIC, and BIC. This replaces the `sigma_p`, `sigma_n`, and `sqrt(Var(u))` summary columns used earlier on 2026-11-11 (user-requested 2026-11-11); `sigma_p` and `sigma_n` remain in the parameter table.
* Report whether the selected estimate passed:

  * optimizer convergence checks,
  * parameter-bound checks,
  * BEGE stability checks,
  * and mean-process stationarity checks.
* If the likelihood-best estimate fails an admissibility check, select the best admissible estimate and clearly record why the likelihood-best estimate was rejected or flagged.
* Do not compare likelihoods across models unless they use the same effective sample, residual definition, and initialization conventions required by this file.


### BEGE Density

- Default likelihood density (user decision 2026-12-21): the exact density of `BEGE_GARCH/BEGE_Density/BEGE_density_exact.py`, returned by `BEGE_log_density` unless `BEGE_DENSITY=stabilized` is set. It is a fixed copy of the coauthor's package in `BEGE_Density/Justin_Code` (leave the package unchanged; the differences are in `BEGE_Density/new_method_test/bege_current_fix.patch`). The committed BEGE results (`results/`, `results_monthly/`, `model_selection/README.md`, `README_monthly.md`) and `Inflation-Dynamics.pdf` use it; its raw output is in `output_<frequency>_<vintage>_exact` on scratch. The report states only that the density implementation is adapted from the new exact evaluator and prints no density evaluation (user decision 2026-12-21); the evaluation and its tests are in `BEGE_Density/BEGE_Density_Exact.md` (`new_method_test/write_exact_appendix.py`) and `new_method_test/README.md`.
- Stabilized density (`BEGE_DENSITY=stabilized`): the guarded closed form of `BEGE_GARCH/BEGE_Density/BEGE_density.py` (`BEGE_stabilized_log_density`), the density of the results reported until 2026-12-21. Those results and the report built from them are archived in `Archive/StabilizedDensity_20261221` (complete result folders: git commit `6d826e4`; raw output: `output_<frequency>_<vintage>` on scratch). A stabilized run keeps the protocol and seeds above and writes only to `results_stabilized/`, `results_stabilized_monthly/`, and `model_selection/README_stabilized.md` and `README_stabilized_monthly.md` (`select_bege_models.py --density stabilized`). Never write stabilized-density output into the default folders, READMEs, or PDF. Compare likelihoods across the two densities only as a paired density comparison.
- Large shapes in the exact density (2026-12-21): the closed form adds terms of size `(p+n) log(p+n)` that cancel to order one, so its rounding error is about `eps (p+n) log(p+n)` and it carries no information near shape `1e21`. When `max(p, n) >= 1e5`, `BEGE_density_exact.py` instead integrates the gamma convolution in centred coordinates (`_log_density_large_shape_scalar`), checked against a 60-digit `mpmath` convolution (`new_method_test/`). Keep this route; do not let the exact density fall back to the closed form at large shapes.

### Regime Switching
- Treat `RegimeSwitching/README.md` as the canonical regime-switching specification document.
- Timing and notation (advisor request, user-requested 2026-12-19; presentation revised by the user 2026-12-22 and twice on 2026-12-23): all parameters of the equation for `pi_{t+1}` depend on the regime at t+1. `RegimeSwitching/README.md` states only the general model (K regimes, any mean process), following the appendix (General Estimation, slides 67--71) of `RegimeSwitching/BGLectureNotes/EAPINonLinRSMod-2026.pptx` for a single dependent variable, shifted forward one period, in this report's notation. User decisions 2026-12-23: the general model follows slide 67 line by line, univariate: the 1x1 dependent variable `pi_{t+1}` (slides' L x 1 `y_t`), the exogenous variable `SPF_t` (slides' `z_t`), `F_t = {pi_t,...,pi_0; SPF_t,...,SPF_0}` (slides' `I_{t-1}`), the parameter set `theta`, the latent chain `S_{t+1}` in `{1,...,K}`, then the function form `pi_{t+1} = mu(S_{t+1}, F_t; theta) + sigma(S_{t+1}; theta) z_{t+1}` with the 1x1 noise `z_{t+1} ~ N(0,1)` (the residual given the regime over its volatility, `u/sigma` when the mean does not switch, as in the teaching notes and the GARCH sections); the bullet list after it defines the regime values `mu_{s,t+1} = E[pi_{t+1} | S_{t+1}=s, F_t]` and `sigma_s`, and no compact equation follows (user request 2026-12-23: redundant). Directly after it, the conditional mean of every estimated specification is written out for ARX(1,1), ARX(2,1), and ARX(2,2) in each switching setting, (a) every mean coefficient switches, (b) intercept and AR coefficients switch with common SPF coefficients, (c) no mean coefficient switches, with the subscript `S_{t+1}` on each switching coefficient (e.g. ARX(2,1)(b): `alpha_{S_{t+1}} + rho_{1,S_{t+1}} pi_t + rho_{2,S_{t+1}} pi_{t-1} + phi SPF_t`), plus SPF forecast `mu = SPF_t` (and Zero `mu = 0`, removed from the PDF); the settings list notes that (a) is estimated with two regimes and (b), (c) with two and three. User requests 2026-12-23 (later the same day): no paragraphs on the estimated specifications or on timing, no parameter-count formula under Parameters, the partial-switching block (its two odds equations included) is removed, and the filtering section reminds the reader that `pi_t` is inflation, not a transition probability (the transition matrix is the capital `Pi`). There are no ARX(1,1) illustrations (the grey illustrations of earlier on 2026-12-23 were removed at the user's request; `scripts/build_report.py` stops if an illustration marker remains) and no regime-switching appendix. Never use the slides' `y`, `h`, `eta`, `I_t`, or `\mathcal{L}`, nor `eps` for the shock; `z` is the shock only (SPF is never `z`). From the slides the README keeps the probability notation: `P_{t+1|t} = g(P_{t|t-1}, F_t; theta)` with element i written `P^i_{t+1|t}`; Step 1 `P_{t+1|t} = Pi' P_{t|t}`; Step 2 `P_{t|t} = (f_t ⊙ P_{t|t-1}) / ((f_t ⊙ P_{t|t-1})'e)` with `f_t` the regime densities of `pi_t`; the combined map; and `ln L(theta) = sum_{t=0}^{T-1} ln[(f_{t+1} ⊙ P_{t+1|t})'e]` conditional on `F_0`. The transition matrix is `Pi` with elements `p_ij = Pr(S_{t+1}=j | S_t=i)` (the slides' `pi` would denote inflation). The slides have no smoother; the README derives it in the same notation (joint `Pr(S_t=i, S_{t+1}=j | F_T) = p_ij P^i_{t|t} P^j_{t+1|T} / P^j_{t+1|t}` from the first-order property and Bayes' rule, then `P_{t|T} = P_{t|t} ⊙ {Pi [P_{t+1|T} ⊘ P_{t+1|t}]}`). Source-only material goes in the README's final Implementation Notes section. Regimes are numbered `1,...,K` in the README, generated pages, and figures (regime 1 = lowest volatility); the estimator and CSV files keep 0-based indices. A coefficient's lag subscript is dropped when its block has one term (ARX(1,1): `rho_{S_{t+1}}`, `phi`; ARX(2,2): `rho_{1,S_{t+1}}`, `phi_1`). User decision 2026-12-22: the regime enters only as a subscript of a coefficient (`alpha_{S_{t+1}}` in the methodology, `alpha_s` in the regime-value tables); never write the indicator form `alpha_1 + alpha_2 S_{t+1}`, which would make a coefficient a shift rather than the regime value reported in the tables, nor `alpha(s)` (the generated pages write `P^s_{t+1|T}`, not `P_{t+1|T}(s)`); the function form is used only for the conditional mean and volatility, `mu(S_{t+1}, F_t; theta)` and `sigma(S_{t+1}; theta)`, as on slide 67. The conditional moments (mean, variance with the jump term including `Var(pi_{t+1} | S_t=i, F_t)`, skewness, kurtosis) come after the specification, filtering, smoothing, and estimation. This is the timing of the statsmodels `MarkovRegression` estimates; the earlier `Z_t` notation denoted the same regime. `RegimeSwitching/check_teaching_note_likelihood.py` reproduces the saved likelihoods with this recursion, and `RegimeSwitching/check_derivation_alignment.py` (2026-12-23) checks every step of the README (P-bar, Steps 1 and 2, ln L, smoother and joint probabilities, EM mean and variance updates, labeling, stationarity, k, AIC, BIC) against the production estimator for all saved estimates. The EM transition update of statsmodels 0.14.2 also counts the pre-sample transition into the first observation and divides by the expected time in regime i over all T observations; the README states this (difference below 5e-3 at the reported estimates, EM starting values only), and the code is not changed because the saved estimates must stay reproducible. Do not reintroduce `Z_t`/`Q_t` notation in reports.
- Monthly log-likelihood footnote (user request 2026-12-23): the monthly regime-switching results page carries a footnote, written by `monthly_likelihood_note` in `RegimeSwitching/estimate_regime_switching_models.py` from the saved estimates, explaining why the monthly log likelihoods are high: positive levels because monthly inflation is in percent per month with regime volatilities 0.13--0.67; the three-regime switching-AR gain (about 24 over two regimes) from two calm regimes with different persistence (late 1970s versus 1990--2006); and the rejected degenerate ARX(1,1) three-regime optimum (118.18, volatility 0.003) that fits 1969M10--1970M4, when CPIAUCSL, published to one decimal from 1967 through 2006, rose by exactly 0.2 index points per month. Each claim is checked against the estimates before it is printed; a warning asks for revision if a new search changes them. The analysis is in the README's Implementation Notes (Monthly likelihood levels).
- Gaussian EM initialization jointly updates shared and switching mean coefficients by weighted least squares with weights equal to smoothed regime probabilities divided by the preceding innovation variances (corrected 2026-11-12 after comparing the QuantMFR implementation). Preserve coefficient-sharing restrictions, use no ridge penalty, and retain the full joint BFGS/L-BFGS optimization afterward. The optional Student-t initializer is unchanged.
- Random starts: 5,000 starts per Gaussian specification, including start 1, drawn uniformly from full-sample OLS coefficient estimates ± 2 HAC(12) standard errors, with independent draws for switching coefficients and a single draw for each shared coefficient. Draw each sigma from the positive part of its full-sample residual RMS ± 2 delta-method HAC(12) standard errors, then square it for the variance parameter. Draw each transition row independently from Dirichlet(1,...,1), uniform on the simplex (user-approved 2026-11-14). The optional Student-t starts are unchanged. Searches are run on the CBS Grid via `RegimeSwitching/submit_regime_switching_grid.sh` as blocks of 1,000 starts, one job per block. Each start keeps its own seed, so the selected estimate does not depend on the block size. Each start runs up to 1,000 EM iterations before BFGS/L-BFGS (raised from 50 by the user on 2026-11-11); raw blocks from searches with different settings are not merged.
- Identification and optimization follow Bekaert, Engstrom and Ermolov (2015), Section 4.1.2 and Appendix B: initialize regime probabilities at their unconditional distribution, label selected estimates and reports by increasing innovation variance, and perturb/refit the selected provisional optimum after combining the search blocks. Permute switching mean parameters, both transition-matrix axes, and regime-probability paths together.
- Final-solution verification uses 20 additional perturbation refits per batch in unrestricted coordinates (scale `0.05 * max(1, abs(parameter))`), with an absolute likelihood return tolerance of `1e-4` and at most three batches. A higher admissible maximum becomes the new center and requires a fresh verification batch. Report only estimates for which every refit in the final batch converges, passes the model checks, and returns within tolerance. Record all refits separately from the 5,000 initial starts. These numerical choices are this project's implementation; the paper does not specify them.
- User-approved 2026-11-10: remove the extra transition cutoff `(1e-4, 1-1e-4)` and the sample-scaled variance floor. Require finite positive innovation variances and valid stochastic transition probabilities, and retain the inflation application's regime-specific AR stationarity check. User decision 2026-11-12: keep the variance floor removed even though the Gaussian likelihood is then unbounded (degenerate optima with a regime variance near zero). Final-solution verification rejects such optima, and a selected optimum whose saved parameters do not reproduce its likelihood is recorded as `likelihood_not_reproducible`. A specification without a verified estimate is retained in diagnostic CSVs and omitted from the results tables (user-requested 2026-11-14); it is not replaced by a lower optimum. Saved searches selected using the former cutoffs must be identified as such until a fresh search is run under the updated rules.
- Transition probabilities (user decision 2026-12-22): `p_ij` is constant and does not depend on inflation, SPF, or any other observed state variable. Do not add time-varying (state-dependent) transition probabilities unless the user asks; `RegimeSwitching/README.md` (Model Specification, Transition probabilities) and every best-model page state this.
- Reporting diagnostics (aligned with the advisor's teaching notes, 2026-12-22; reporting only, no estimation change): the results pages report, for every reported estimate, the number of starts within `1e-3` of the reported log likelihood (the regime classification measure RCM and the methodology's description of the regime classification were removed at the user's request on 2026-12-23; do not reintroduce them), plus a nesting check across reported estimates; the best-model pages add the comparison with the reported specifications the selected model nests, unconditional regime probabilities and expected durations `1/(1-p_ii)`, and a smoothed-probability panel. User requests 2026-12-23: no unconditional mean or volatility of each regime (added and then removed the same day as not clearly defined), and no results given the current regime: the README writes the current-regime moments only as `E[pi_{t+1} | S_t=i, F_t]` and `Var[pi_{t+1} | S_t=i, F_t]` (never the symbols `e_{i,t}` or `Omega_{i,t}`), and the best-model pages print no table of them; `regime_moments.jump_decomposition` still computes them to check the law of total variance. The PDF best-model sections also print the distribution over dates of the conditional mean, variance, skewness, and kurtosis (restored 2026-12-22 so the reported statistics match the methodology), but not the sample-averaged moments or the empirical-CDF figure. `RegimeSwitching/regime_diagnostics.py` computes them; `RegimeSwitching/report_regime_moments.py` regenerates both frequencies' pages without rewriting the saved estimates. Monthly results (every section, both frequencies' generators) are printed in black like all other text (user request 2026-12-23; they were grey before): no generator writes a text-colour rule, and `scripts/build_report.py` stops if one reaches the Typst export. Advisor responses R1–R5 in `RevisionResponses/responses.json` answer the 2026-11-23 regime-switching remarks.
- Do not introduce new regime-switching assumptions in code or docs unless requested.
- If regime-switching settings change, update `RegimeSwitching/README.md` and implementation together in the same change.

## Conflict Resolution Rule
If settings appear inconsistent across files:
1. Treat the most specific model folder README as authoritative for that model.
2. Use `README.md` for global notation and shared definitions.
3. If conflict remains unresolved, stop and ask the user before changing behavior.

## Change Hygiene
When changing any model setting:
- Update all affected docs and code paths in the same change.
- Briefly state which canonical setting was applied or intentionally changed.
- Avoid silent drift in parameter bounds, sample windows, or initialization conventions.

## Markdown Output For Jupyter Book
- For generated report markdown files intended for Jupyter Book inclusion, always add this block at the very top of the file:
  ```{raw:typst}
  #set page(margin: auto)
  ```
- If a script writes markdown outputs, enforce this preamble in the script so regenerated files stay consistent automatically.
