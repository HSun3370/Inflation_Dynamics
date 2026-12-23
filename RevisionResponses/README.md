```{raw:typst}
#set page(margin: auto)
```

# Revision response audit

Reviewed on 2026-11-14. Q1–Q11 refer to Questions/Remarks; B1–B5 refer to Bigger Picture/Finalization in the supplied letter. R1–R5 (added 2026-12-22) answer the regime-switching remarks of the advisor email of 2026-11-23: the regime at $t+1$, the jump term, the likelihood of the teaching notes, BIC and switching means, and the monthly winner. Since 2026-12-21 the PDF prints no response footnotes; the responses are recorded only here. This audit distinguishes completed work, explanations added in this revision, changes from the proposed method, and remaining work. The initial audit used saved estimates. Subsequent restricted Full BEGE estimation is tracked in Q11 and its supporting run records.

| Item | Concern or suggestion | Status | Remaining work |
|---|---|---|---|
| Q1 | BEGE density evaluation and technical paper | Evaluation documented outside the report; publication deferred | Separate technical article with Justin and coordinated website release remain future work. |
| Q2 | GARCH search size and parameter ranges | Completed | None for documenting the current search size and ranges. |
| Q3 | EGARCH local optima and standard errors | Search checked; inference qualification remains | No global-optimum proof or independent bootstrap/profile validation of the standard errors. |
| Q4 | GJR coefficients and their own standard errors | Completed | None; boundary estimates retain the stated inference qualification. |
| Q5 | Regime counts, parameter spaces, and preliminary search | Larger searches completed; screening not implemented | The proposed large likelihood-only screen followed by optimization of the top starts is absent. |
| Q6 | Identification of regimes | Completed and scope clarified | Mean-only switching remains an algebraic illustration, not an estimated specification. |
| Q7 | Report volatility rather than variance | Completed | None. |
| Q8 | AR(2) equivalence and the scope of stationarity | Derivation and scope clarified in this revision | No joint inflation–SPF VAR or full switched-system stationarity analysis has been estimated. |
| Q9 | EWMA initialization and explosive variance paths | Investigated; EWMA envelope removed; variance band added 2026-12-21 | The suggested tighter envelope and full joint-process stationarity proof are not supplied. |
| Q10 | BEGE jobs, starts, and computational screening | Start hierarchy clarified; screening not implemented | No likelihood-screening benchmark or screened-versus-random search comparison. |
| Q11 | Full BEGE fit and proposed shape restrictions | Restricted-model results withdrawn from PDF at user request | Correct and validate numerical standard errors before reconsidering these results; archived Full BEGE search reconciliation remains outstanding. |
| B1 | Model selection excluding the SPF-only mean | Done: every selection reported with and without the SPF forecast mean (restored 2026-12-22) | None. |
| B2 | Add BEGE-EGARCH | Completed | None for adding and estimating this extension. |
| B3 | Extend the data beyond 2022 | Completed beyond the requested endpoint | None for the data extension; the density accuracy benchmark intentionally retains its older sample. |
| B4 | Monthly estimation and SPF timing | Monthly estimates completed; convention differs | Literal division by three and a preceding-quarter SPF regressor for every month have not been estimated as alternatives. |
| B5 | PCE and core-inflation extensions | Deferred; not estimated | PCE, core PCE, and core CPI estimates with SPF predictors remain future work. |
| R1 | Parameters that depend on the regime at t+1 | Completed: notation aligned with the lecture slides and teaching notes; estimates already used this timing | None. |
| R2 | Conditional variance with the jump term | Completed | None. |
| R3 | EM and the likelihood of the teaching notes | Completed | None. |
| R4 | BIC and regime-switching means under the t+1 timing | Checked: the selections are unchanged | None. |
| R5 | The monthly three-regime ARX(2,1) winner | Diagnosed: optimum reached repeatedly and not degenerate; other searches consistent | No proof of global maximization; no bootstrap test for the number of regimes. |


## Responses and supporting evidence


### Q1: BEGE density evaluation and technical paper

Every BEGE estimate has used the exact BEGE density since 2026-12-21. The report states only that its implementation is adapted from the new exact density evaluator; at the user's decision of 2026-12-21 it no longer prints the density evaluation. That evaluation, which compares the density's accuracy and speed with a 40-digit numerical integration and with the earlier stabilized evaluator and compares the BEGE estimates of the two densities, is kept in the project documentation. Its accuracy benchmarks use the older 215-observation sample and are separate from the updated estimation results. The proposed joint technical article and coordinated website release remain future work.

**Evidence:** [BEGE_GARCH/BEGE_Density/BEGE_Density_Exact.md](../BEGE_GARCH/BEGE_Density/BEGE_Density_Exact.md); [BEGE_GARCH/BEGE_Density/new_method_test/README.md](../BEGE_GARCH/BEGE_Density/new_method_test/README.md).


### Q2: GARCH search size and parameter ranges

Each GARCH-family combination now uses 5,000 optimizer starts, rather than 50: one default start and 4,999 random starts. The parameter-bounds and random-draw table in the quarterly GARCH results gives the ranges, and applies at both frequencies. Starting-value ranges are distinguished from optimization bounds and final selection restrictions.

**Evidence:** [GARCH/README.md](../GARCH/README.md); [GARCH/results_garch_distributions/garch_family_best_models.md](../GARCH/results_garch_distributions/garch_family_best_models.md); [GARCH/estimate_garch_results.py](../GARCH/estimate_garch_results.py).


### Q3: EGARCH local optima and standard errors

The current quarterly AIC-selected EGARCH(2,1), ARX(1,1), Gaussian-mixture fit was reached within 0.01 log-likelihood units by 1,518 of 5,000 starts. It passes convergence, first-order, AR, volatility, and mixture checks; its KKT residual is 0.0020. Its robust standard errors are finite and reported below. This is evidence against an isolated numerical solution, not a proof of global optimality or an independent validation of the standard errors. Profile-likelihood or bootstrap inference has not been supplied.

**Evidence:** [GARCH/results_garch_distributions/garch_family_estimation_summary.csv](../GARCH/results_garch_distributions/garch_family_estimation_summary.csv); [GARCH/results_garch_distributions/garch_family_best_models.md](../GARCH/results_garch_distributions/garch_family_best_models.md).


### Q4: GJR coefficients and their own standard errors

Both positive-shock loadings $\alpha_i$ and negative-shock loadings $\gamma_i$ now have their own standard errors, at both frequencies. The difference $\gamma_i-\alpha_i$ is also retained. Its covariance with $\alpha_i$ is included when calculating $SE(\hat\gamma_i)$: $\operatorname{Var}(\hat\gamma_i)=\operatorname{Var}(\hat\alpha_i)+\operatorname{Var}(\widehat{\gamma_i-\alpha_i})+2\operatorname{Cov}(\hat\alpha_i,\widehat{\gamma_i-\alpha_i})$. Normal inference remains qualified at active bounds.

**Evidence:** [GARCH/results_garch_distributions/garch_family_best_models.md](../GARCH/results_garch_distributions/garch_family_best_models.md); [GARCH/results_garch_distributions_monthly/garch_family_best_models.md](../GARCH/results_garch_distributions_monthly/garch_family_best_models.md); [GARCH/estimate_garch_results.py](../GARCH/estimate_garch_results.py).


### Q5: Regime counts, parameter spaces, and preliminary search

Both $K=2$ and $K=3$ are estimated: 19 specifications at each frequency, of which the report shows 17 (the two zero-mean specifications are estimated but not reported since 2026-12-22). All switch innovation variance; two-regime ARX models allow all mean coefficients, the intercept/AR block alone, or no mean coefficients to switch; three-regime ARX models use the latter two cases. The SPF forecast mean and the zero mean each contribute a variance-only model at each $K$. The table gives the bounds and OLS-based draws. Each of 5,000 starts receives EM initialization and joint MLE, followed by verification of the selected solution. The suggested likelihood-only screening of, for example, 10,000 draws to retain the best 50 has not been implemented in either regime switching or GARCH.

**Evidence:** [RegimeSwitching/README.md](../RegimeSwitching/README.md); [RegimeSwitching/estimate_regime_switching_models.py](../RegimeSwitching/estimate_regime_switching_models.py); [RegimeSwitching/ols_initialization.py](../RegimeSwitching/ols_initialization.py); [RegimeSwitching/results/regime_switching_run_audit.json](../RegimeSwitching/results/regime_switching_run_audit.json).


### Q6: Identification of regimes

Every specification in the estimated menu switches innovation variance, so increasing $\sigma_s$ orders all reported regimes. The same permutation is applied to coefficients, both transition-matrix axes, and probability paths. Mean-only switching with a shared variance is discussed only to illustrate the algebra; variance ordering would not identify those regimes. Exact variance ties likewise leave the tied labels unidentified.

**Evidence:** [RegimeSwitching/README.md](../RegimeSwitching/README.md); [RegimeSwitching/estimate_regime_switching_models.py](../RegimeSwitching/estimate_regime_switching_models.py).


### Q7: Report volatility rather than variance

The quarterly and monthly regime parameter tables now report $\sigma_i=\sqrt{\sigma_i^2}$, in percentage points per period, rather than the innovation variance. The likelihood still uses $\sigma_i^2$. This is volatility conditional on a regime; when means switch, the predictive variance also includes uncertainty about the regime mean, so $\sigma_i$ is not the unconditional standard deviation of inflation.

**Evidence:** [RegimeSwitching/results/regime_switching_best_model.md](../RegimeSwitching/results/regime_switching_best_model.md); [RegimeSwitching/results_monthly/regime_switching_best_model.md](../RegimeSwitching/results_monthly/regime_switching_best_model.md).


### Q8: AR(2) equivalence and the scope of stationarity

No sign restriction is needed. Let $r_1,r_2$ solve $p(r)=r^2-\rho_1r-\rho_2=0$; these are companion-matrix eigenvalues, reciprocal to roots of the lag polynomial. If $|r_j|<1$, then $p(1)>0$, $p(-1)>0$, and $r_1r_2=-\rho_2<1$, giving the three stated inequalities. Conversely, for conjugate roots, $|r_j|^2=-\rho_2<1$. For real roots, $p(1)>0$ places both on the same side of 1, and $p(-1)>0$ places both on the same side of $-1$; $r_1r_2<1$ rules out both being above 1 or below $-1$. Hence both are inside the unit circle. The report collects mean and volatility restrictions beside the GARCH equations and in the regime-switching and BEGE bounds tables. These checks restrict the inflation AR block conditional on observed SPF; they do not establish joint inflation–SPF stationarity. No SPF law of motion is estimated. Regime-by-regime stability alone also does not prove stability of an arbitrary switching AR system.

**Evidence:** [GARCH/report_model_equations.md](../GARCH/report_model_equations.md); [RegimeSwitching/README.md](../RegimeSwitching/README.md); [BEGE_GARCH/README.md](../BEGE_GARCH/README.md).


### Q9: EWMA initialization and explosive variance paths

I no longer impose the EWMA bound on the implied variance. Estimations with and without the bound gave essentially the same results, and the bound was never active at a converged estimate. Since 2026-12-21, every BEGE estimation instead keeps the implied conditional variance between $10^{-5}$ and $10^{5}$ times the sample variance of the residuals. The band binds at no reported estimate; it is needed for BEGE-EGARCH, whose log-shape recursion otherwise drives a shape to its numerical cap.

**Evidence:** [BEGE_GARCH/BEGE_GARCH.py](../BEGE_GARCH/BEGE_GARCH.py); [BEGE_GARCH/README.md](../BEGE_GARCH/README.md); [summary.md](/scratch/hs3370/Inflation_Dynamics/BEGE_GARCH/ewma_bound_test/analysis/summary.md).


### Q10: BEGE jobs, starts, and computational screening

A seed job is an independently seeded batch. The current protocol is 10 jobs, each with 40 batches of 25 optimizer starts: 10,000 starts per mean/specification/frequency, reduced from the earlier 50-job protocol. Each of the 25 starts draws both mean and volatility parameters anew, then optimizes them jointly; the mean is not held at one draw for all 25 starts. Only the best eligible result of each batch is saved. Parallel jobs distribute the cost, but all starts are optimized. The proposed likelihood screen, retained pure-random fraction, and timing comparison with that alternative remain unimplemented.

**Evidence:** [BEGE_GARCH/bege_batch.py](../BEGE_GARCH/bege_batch.py); [BEGE_GARCH/BEGE_GARCH.py](../BEGE_GARCH/BEGE_GARCH.py); [BEGE_GARCH/README.md](../BEGE_GARCH/README.md).


### Q11: Full BEGE fit and proposed shape restrictions

The symmetric-p/full-n and positive-only-p/full-n searches finished at both frequencies. Their results and comparison were withdrawn from the PDF at the user’s request after the quarterly positive-only-p standard errors were found to differentiate penalty values across the stability boundary. Saved estimates are retained for investigation; the PDF retains the earlier result set.

**Evidence:** [BEGE_GARCH/Full_BEGE/README.md](../BEGE_GARCH/Full_BEGE/README.md); [BEGE_GARCH/ConstantP_BEGE/README.md](../BEGE_GARCH/ConstantP_BEGE/README.md); [BEGE_GARCH/ConstantN_BEGE/README.md](../BEGE_GARCH/ConstantN_BEGE/README.md); [RevisionResponses/archived_full_candidate_check.csv](../RevisionResponses/archived_full_candidate_check.csv); [BEGE_GARCH/restricted_full_comparison.md](../BEGE_GARCH/restricted_full_comparison.md); [BEGE_GARCH/SymmetricP_BEGE/README.md](../BEGE_GARCH/SymmetricP_BEGE/README.md); [BEGE_GARCH/SymmetricP_BEGE/README_monthly.md](../BEGE_GARCH/SymmetricP_BEGE/README_monthly.md); [BEGE_GARCH/PositiveOnlyP_BEGE/README.md](../BEGE_GARCH/PositiveOnlyP_BEGE/README.md); [BEGE_GARCH/PositiveOnlyP_BEGE/README_monthly.md](../BEGE_GARCH/PositiveOnlyP_BEGE/README_monthly.md).


### B1: Model selection excluding the SPF-only mean

Every model selection is reported for two candidate sets, side by side: all mean processes, and all mean processes without the SPF forecast mean (the SPF-only mean, labeled Constant until 2026-12-22). This covers the GARCH-family tables (an overall table and one table per distribution and family for each criterion), the regime-switching and BEGE selections, and a new Model Comparison section across all model classes. Excluding the SPF forecast mean changes only the quarterly BIC selections: overall, GARCH(2,1) with Student's $t$ innovations and the SPF forecast mean (BIC 396.0444) gives way to EGARCH(1,1) with Student's $t$ innovations and an ARX(1,1) mean (BIC 397.5303); within BEGE, Constant-p Full BEGE with the SPF forecast mean (399.0462) gives way to Constant-p Full BEGE with ARX(1,1) (401.5119). The AIC selections and all monthly selections are unchanged. The comparison had been removed on 2026-12-21 after a misreading of the request; the user restored it on 2026-12-22 and dropped the Zero mean (no conditional mean), which the request did not ask for, from the report. Mean coefficients remain jointly estimated with volatility.

**Evidence:** [ModelComparison/model_comparison.md](../ModelComparison/model_comparison.md); [GARCH/results_garch_distributions/garch_family_best_models.md](../GARCH/results_garch_distributions/garch_family_best_models.md); [ModelComparison/model_ranking_quarterly.csv](../ModelComparison/model_ranking_quarterly.csv); [ModelComparison/model_ranking_monthly.csv](../ModelComparison/model_ranking_monthly.csv); [DataSummary/README.md](../DataSummary/README.md); [GARCH/results_garch_distributions_monthly/garch_family_best_models.md](../GARCH/results_garch_distributions_monthly/garch_family_best_models.md); [RegimeSwitching/results/regime_switching_results.md](../RegimeSwitching/results/regime_switching_results.md); [BEGE_GARCH/model_selection/README.md](../BEGE_GARCH/model_selection/README.md); [BEGE_GARCH/model_selection/README_monthly.md](../BEGE_GARCH/model_selection/README_monthly.md).


### B2: Add BEGE-EGARCH

BEGE-EGARCH is specified and estimated at both frequencies, using coupled log-shape recursions. The report shows their equivalence to EGARCH recursions for the component volatilities. Its quarterly ARX(1,1) AIC is 361.9389. The PDF retains the result set preceding the two restricted Full BEGE searches.

**Evidence:** [BEGE_GARCH/BEGE_EGARCH/SPECIFICATION.md](../BEGE_GARCH/BEGE_EGARCH/SPECIFICATION.md); [BEGE_GARCH/BEGE_EGARCH/README.md](../BEGE_GARCH/BEGE_EGARCH/README.md); [BEGE_GARCH/BEGE_EGARCH/README_monthly.md](../BEGE_GARCH/BEGE_EGARCH/README_monthly.md); [ModelComparison/model_ranking_quarterly.csv](../ModelComparison/model_ranking_quarterly.csv).


### B3: Extend the data beyond 2022

All production estimates now use the October 20, 2026 vintage, extending beyond the requested end of 2025: quarterly 1969Q2–2026Q3 (230 observations) and monthly 1969M2–2026M9 (692 observations). The construction is checked against the original workbook over the overlap. The unpublished October 2025 monthly CPI is interpolated as documented; the quarterly series is unaffected. The older BEGE density accuracy benchmark is separately labeled and is not used for model ranking.

**Evidence:** [DataSummary/data_vintage.json](../DataSummary/data_vintage.json); [DataSummary/README.md](../DataSummary/README.md).


### B4: Monthly estimation and SPF timing

Monthly OLS, GARCH-family, regime-switching, and BEGE results are included. The forecast is repeated within each target quarter, but uses exact geometric de-compounding, $100[(1+q/100)^{1/3}-1]$, rather than $q/3$, matching the supplied workbook. The second SPF regressor is lagged one month: April uses the March and December survey forecasts; May and June use the March forecast in both SPF columns. If the intended second regressor is instead the previous quarterly survey throughout April–June, that alternative has not been estimated. The current convention is preserved, and the proposed monthly comparison is now available for review.

**Evidence:** [DataSummary/README.md](../DataSummary/README.md); [DataSummary/update_inflation_data.py](../DataSummary/update_inflation_data.py); [MeanProcess/OLS_Results_Monthly.md](../MeanProcess/OLS_Results_Monthly.md); [RegimeSwitching/results_monthly/regime_switching_best_model.md](../RegimeSwitching/results_monthly/regime_switching_best_model.md).


### B5: PCE and core-inflation extensions

The current report estimates headline CPI inflation only. PCE, core PCE, and core CPI have not been added to the data construction or estimation results. These remain proposed extensions after evaluating the monthly CPI evidence. The present SPF predictor is a GDP/GNP deflator forecast; using it for another inflation measure would retain that distinction.

**Evidence:** [DataSummary/README.md](../DataSummary/README.md); [DataSummary/data_vintage.json](../DataSummary/data_vintage.json).


### R1: Parameters that depend on the regime at t+1

The methodology states the general model ($K$ regimes, any mean process) as on the appendix slide of the lecture slides, for a single dependent variable shifted to the timing of the teaching notes: the $1\times1$ inflation rate $\pi_{t+1}$, the exogenous forecast $SPF_t$, $\pi_{t+1}=\mu(S_{t+1},\mathcal{F}_t;\theta)+\sigma(S_{t+1};\theta)z_{t+1}$ with the $1\times1$ standard normal shock $z_{t+1}$, so the mean $\mu_{s,t+1}=E[\pi_{t+1}\mid S_{t+1}=s,\mathcal{F}_t]$ and volatility $\sigma_s$ of the equation for $\pi_{t+1}$ are those of the regime $S_{t+1}$. The conditional mean of every estimated specification is then written out with the subscript $S_{t+1}$ on each switching coefficient, for example $\alpha_{S_{t+1}}+\rho_{S_{t+1}}\pi_t+\phi\,SPF_t$ for ARX(1,1) with a switching intercept and AR coefficient, so $\alpha_{S_{t+1}}$ is the intercept of the regime in effect (in the indicator form of the email, $\alpha_0+\alpha_1S_{t+1}$, $\alpha_1$ would instead be the shift between regimes). With $p_{ij}=\Pr(S_{t+1}=j\mid S_t=i)$, the filter ($P_{t+1\mid t}=\Pi'P_{t\mid t}$ and the Bayes update of $P_{t\mid t}$), the likelihood, and the smoother are derived for the general model in terms of $\Pr(S_t=s\mid\mathcal{F}_t)$, $\Pr(S_{t+1}=s\mid\mathcal{F}_t)$, $f(\pi_{t+1}\mid S_{t+1}=s,\mathcal{F}_t)$, and $f(\pi_{t+1}\mid\mathcal{F}_t)$. The estimator has always evaluated the equation for $\pi_{t+1}$ with the regime of that observation; the earlier report called this regime $Z_t$, which read as the regime at $t$. Only the notation changed (2026-12-19), so the estimates and likelihoods are unchanged. Because the density of $\pi_{t+1}$ depends on the regimes only through $S_{t+1}$, the model is a first-order regime-switching model: the likelihood is a time-varying mixture of $K$ normals weighted by the ex-ante probabilities. Relabelling the same regime with date $t$ would leave this likelihood unchanged; the dating determines which regime is current at $t$, and therefore that moments given the current regime contain the jump term (R2). The transition probabilities are constant and do not depend on observed state variables (user decision 2026-12-22); time-varying transition probabilities are not estimated.

**Evidence:** [RegimeSwitching/README.md](../RegimeSwitching/README.md); [RegimeSwitching/check_teaching_note_likelihood.py](../RegimeSwitching/check_teaching_note_likelihood.py); [RegimeSwitching/timing_check/teaching_note_likelihood_check.csv](../RegimeSwitching/timing_check/teaching_note_likelihood_check.csv).


### R2: Conditional variance with the jump term

The methodology derives, for a known current regime, $E[\pi_{t+1}\mid S_t=i,\mathcal{F}_t]=\sum_jp_{ij}\mu_{j,t+1}$ and $\operatorname{Var}[\pi_{t+1}\mid S_t=i,\mathcal{F}_t]=\sum_jp_{ij}\sigma_j^2+\sum_jp_{ij}(\mu_{j,t+1}-E[\pi_{t+1}\mid S_t=i,\mathcal{F}_t])^2$, and, given only observed information, $\operatorname{Var}(\pi_{t+1}\mid\mathcal{F}_t)=\sum_jP^j_{t+1\mid t}\sigma_j^2+\sum_jP^j_{t+1\mid t}[\mu_{j,t+1}-\hat\pi_{t+1}]^2$. The jump term vanishes when the mean does not switch and varies with $\pi_t$ when the AR coefficient switches. Each best-model section reports the distribution of the conditional variance over the sample and its jump-term part (on average 15.0% of the conditional variance quarterly and 10.2% monthly).

**Evidence:** [RegimeSwitching/README.md](../RegimeSwitching/README.md); [RegimeSwitching/results/regime_switching_best_model.md](../RegimeSwitching/results/regime_switching_best_model.md); [RegimeSwitching/results_monthly/regime_switching_best_model.md](../RegimeSwitching/results_monthly/regime_switching_best_model.md).


### R3: EM and the likelihood of the teaching notes

Each of the 5,000 starts per specification runs up to 1,000 EM iterations, which only initialize the search; BFGS or L-BFGS then maximizes the likelihood of the teaching notes, $\ln L=\sum_t\ln[(f_{t+1}\odot P_{t+1\mid t})'e]$, started at the unconditional regime probabilities. A separate implementation of that recursion, using only the saved parameters, reproduces the saved log likelihood of every reported specification to within $10^{-11}$. Following the teaching notes, regimes are labelled by increasing variance, smoothed probabilities use Kim's algorithm, and the results of the selected model include a plot of its smoothed probabilities.

**Evidence:** [RegimeSwitching/README.md](../RegimeSwitching/README.md); [RegimeSwitching/check_teaching_note_likelihood.py](../RegimeSwitching/check_teaching_note_likelihood.py); [RegimeSwitching/regime_diagnostics.py](../RegimeSwitching/regime_diagnostics.py); [RegimeSwitching/results/regime_switching_results.md](../RegimeSwitching/results/regime_switching_results.md); [RegimeSwitching/results_monthly/regime_switching_results.md](../RegimeSwitching/results_monthly/regime_switching_results.md).


### R4: BIC and regime-switching means under the t+1 timing

The reported estimates already use the regime at $t+1$ (R1), so the selections stand. BIC selects ARX(1,1) with $K=2$ and only the volatility switching at both frequencies (quarterly BIC 403.8779, monthly $-134.1354$). AIC selects three regimes in which the intercept and the AR coefficients also switch: ARX(1,1) quarterly (AIC 366.6710) and ARX(2,1) monthly (AIC $-195.5584$). The switching means raise the log likelihood by 15.57 quarterly with 9 more parameters and by 26.82 monthly with 12 more parameters; the BIC penalty, $\ln T$ per parameter (5.44 quarterly, 6.54 monthly), exceeds twice these gains, while the AIC penalty of 2 per parameter does not.

**Evidence:** [RegimeSwitching/results/regime_switching_results.md](../RegimeSwitching/results/regime_switching_results.md); [RegimeSwitching/results_monthly/regime_switching_results.md](../RegimeSwitching/results_monthly/regime_switching_results.md).


### R5: The monthly three-regime ARX(2,1) winner

Search: 3,021 of the 5,000 starts reach the selected optimum (log likelihood 116.7792) and all 20 perturbation refits return to it. The other reported monthly optima are reached by 3,109 to 4,998 starts, and for every pair of reported specifications in which one restricts the other the larger one has at least the log likelihood of the smaller, so there is no sign that the other searches stopped at local optima. ARX(2,2) with the same switching, which nests the winner, reaches 117.6247 (AIC $-195.2495$), so the result does not hinge on ARX(2,1). The gain comes from combining three regimes with switching intercepts and AR coefficients: 24.43 log-likelihood points over two regimes with the same switching (8 fewer parameters) and 16.38 over three regimes with only the volatility switching (ARX(1,1); 7 fewer parameters). The estimate is not a degenerate spike of the unbounded likelihood: the volatilities are 0.132, 0.139, and 0.394 and every regime covers many dates. Regimes 1 and 2 have nearly equal volatility but different dynamics, $\rho_1+\rho_2=-0.30$ against $0.67$; regime 3 is the high-volatility regime (1973–75, 1982–83, 2008–09, 2021–22); expected durations are 11.3, 11.0, and 7.1 months. Across model classes the margin is moderate: AIC $-195.5584$ against $-188.4978$ for the best BEGE model and $-184.4273$ for the best GARCH-family model. One unreported search did reach a higher likelihood: ARX(1,1) with three regimes and switching AR coefficients attains 118.1786, above the nesting winner, but only with a regime variance of $8\times10^{-6}$; it fails the perturbation check and is excluded. The quarterly AIC winner has the same structure (ARX(1,1), three regimes, switching intercept and AR coefficients).

**Evidence:** [RegimeSwitching/results_monthly/regime_switching_best_model.md](../RegimeSwitching/results_monthly/regime_switching_best_model.md); [RegimeSwitching/results_monthly/regime_switching_results.md](../RegimeSwitching/results_monthly/regime_switching_results.md); [RegimeSwitching/results_monthly/regime_switching_diagnostics.csv](../RegimeSwitching/results_monthly/regime_switching_diagnostics.csv); [RegimeSwitching/results_monthly/regime_switching_failed_checks.csv](../RegimeSwitching/results_monthly/regime_switching_failed_checks.csv); [ModelComparison/model_comparison.md](../ModelComparison/model_comparison.md).


## Maintaining these notes

Edit `responses.json`, then run `python scripts/build_report.py`. The builder regenerates this checklist. Re-audit numerical statements when results change. The saved archived Full BEGE candidate was evaluated with the current collector on the current quarterly data; its parameters and diagnostics are in `archived_full_candidate_check.csv`. It is evidence for the outstanding search-reconciliation task, not a replacement reported estimate.
