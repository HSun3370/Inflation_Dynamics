```{raw:typst}
#set page(margin: auto)
```

# Model Comparison

This section compares the admissible estimates of all model classes at each frequency. All models at a given frequency use the same effective sample and the residual definition $u_t=\pi_t-\hat{\pi}_t$, so their log likelihoods are comparable. Each information criterion counts every estimated parameter $k$, including variance, distribution, and transition parameters: $\mathrm{AIC}=2k-2\,\mathrm{LogLik}$ and $\mathrm{BIC}=k\ln N-2\,\mathrm{LogLik}$; lower values are better. OLS denotes the mean processes with constant Gaussian innovations. Only estimates that pass the admissibility checks of their class enter the comparison; for BEGE, the best admissible estimate of each specification and mean process enters.

Every comparison is made for two sets of candidate mean processes: all mean processes (SPF forecast, ARX(1,1), ARX(2,1), and ARX(2,2)), and the three ARX mean processes without the SPF forecast mean. The SPF forecast mean takes the professional forecast as the conditional mean and has no estimated mean coefficients. The OLS regressions reject it and its residuals remain autocorrelated, but its small parameter count can favor it under BIC.

The Gaussian regime-switching likelihood is unbounded because no variance floor is imposed, so the regime-switching estimates are verified local maxima rather than global maxima. The number of starts that reached each listed regime-switching optimum indicates how reliably the search finds it.

## Quarterly Comparison

The quarterly comparison uses the effective sample 1969Q2--2026Q3 ($N=230$) and covers 188 admissible estimates (4 OLS, 140 GARCH family, 12 Regime switching, 32 BEGE); 47 of them use the SPF forecast mean. AIC selects BEGE-EGARCH, ARX(1,1) (BEGE), with or without the SPF forecast mean. BIC selects GARCH(2,1), SPF forecast, Student's $t$ (GARCH family) over all mean processes and EGARCH(1,1), ARX(1,1), Student's $t$ (GARCH family) without the SPF forecast mean; the BIC difference between the two is 1.4859.

**Selected models, with and without the SPF forecast mean (quarterly)**

| Criterion | Candidate means | Selected model | Class | $k$ | LogLik | AIC | BIC |
|---|---|---|---|---:|---:|---:|---:|
| AIC | All mean processes | BEGE-EGARCH, ARX(1,1) | BEGE | 13 | -167.9694 | 361.9389 | 406.6339 |
| AIC | Without SPF forecast | BEGE-EGARCH, ARX(1,1) | BEGE | 13 | -167.9694 | 361.9389 | 406.6339 |
| BIC | All mean processes | GARCH(2,1), SPF forecast, Student's $t$ | GARCH family | 5 | -184.4270 | 378.8540 | 396.0444 |
| BIC | Without SPF forecast | EGARCH(1,1), ARX(1,1), Student's $t$ | GARCH family | 8 | -177.0128 | 370.0257 | 397.5303 |

**Best model of each class by AIC (quarterly)**

| Class | All mean processes | AIC | Without SPF forecast | AIC |
|---|---|---:|---|---:|
| OLS | ARX(1,1), Gaussian | 441.5382 | same | 441.5382 |
| GARCH family | GJR-GARCH(2,1), ARX(2,1), Student's $t$ | 366.7843 | same | 366.7843 |
| Regime switching | ARX(1,1), K=3, switching AR and variance | 366.6710 | same | 366.6710 |
| BEGE | BEGE-EGARCH, ARX(1,1) | <span style="color:red">361.9389</span> | same | <span style="color:red">361.9389</span> |

**Best model of each class by BIC (quarterly)**

| Class | All mean processes | BIC | Without SPF forecast | BIC |
|---|---|---:|---|---:|
| OLS | ARX(1,1), Gaussian | 455.2905 | same | 455.2905 |
| GARCH family | GARCH(2,1), SPF forecast, Student's $t$ | <span style="color:red">396.0444</span> | EGARCH(1,1), ARX(1,1), Student's $t$ | <span style="color:red">397.5303</span> |
| Regime switching | ARX(1,1), K=2, switching variance | 403.8779 | same | 403.8779 |
| BEGE | Constant-p Full BEGE, SPF forecast | 399.0462 | Constant-p Full BEGE, ARX(1,1) | 401.5119 |

In the class tables, "same" means that excluding the SPF forecast mean leaves the class winner unchanged, and the lowest value in each column is shown in red.

Starts that reached the listed regime-switching optima, with a log likelihood within $10^{-3}$ of the optimum: ARX(1,1), K=3, switching AR and variance: 2,754 of 4,771 valid starts; ARX(1,1), K=2, switching variance: 4,981 of 5,000 valid starts. For reference, the listed GARCH-family optima were reached by 2,928 to 4,340 of 5,000 starts.

## Monthly Comparison

The monthly comparison uses the effective sample 1969M2--2026M9 ($N=692$) and covers 193 admissible estimates (4 OLS, 144 GARCH family, 13 Regime switching, 32 BEGE); 46 of them use the SPF forecast mean. AIC selects ARX(2,1), K=3, switching AR and variance (Regime switching), with or without the SPF forecast mean. BIC selects GARCH(1,1), ARX(1,1), Student's $t$ (GARCH family), with or without the SPF forecast mean.

**Selected models, with and without the SPF forecast mean (monthly)**

| Criterion | Candidate means | Selected model | Class | $k$ | LogLik | AIC | BIC |
|---|---|---|---|---:|---:|---:|---:|
| AIC | All mean processes | ARX(2,1), K=3, switching AR and variance | Regime switching | 19 | 116.7792 | -195.5584 | -109.3062 |
| AIC | Without SPF forecast | ARX(2,1), K=3, switching AR and variance | Regime switching | 19 | 116.7792 | -195.5584 | -109.3062 |
| BIC | All mean processes | GARCH(1,1), ARX(1,1), Student's $t$ | GARCH family | 7 | 97.7611 | -181.5223 | -149.7452 |
| BIC | Without SPF forecast | GARCH(1,1), ARX(1,1), Student's $t$ | GARCH family | 7 | 97.7611 | -181.5223 | -149.7452 |

**Best model of each class by AIC (monthly)**

| Class | All mean processes | AIC | Without SPF forecast | AIC |
|---|---|---:|---|---:|
| OLS | ARX(1,1), Gaussian | 12.8393 | same | 12.8393 |
| GARCH family | GJR-GARCH(1,1), ARX(1,1), Gaussian mixture | -184.4273 | same | -184.4273 |
| Regime switching | ARX(2,1), K=3, switching AR and variance | <span style="color:red">-195.5584</span> | same | <span style="color:red">-195.5584</span> |
| BEGE | Symmetric BEGE, ARX(1,1) | -188.4978 | same | -188.4978 |

**Best model of each class by BIC (monthly)**

| Class | All mean processes | BIC | Without SPF forecast | BIC |
|---|---|---:|---|---:|
| OLS | ARX(1,1), Gaussian | 30.9976 | same | 30.9976 |
| GARCH family | GARCH(1,1), ARX(1,1), Student's $t$ | <span style="color:red">-149.7452</span> | same | <span style="color:red">-149.7452</span> |
| Regime switching | ARX(1,1), K=2, switching variance | -134.1354 | same | -134.1354 |
| BEGE | Symmetric BEGE, ARX(1,1) | -143.1019 | same | -143.1019 |

In the class tables, "same" means that excluding the SPF forecast mean leaves the class winner unchanged, and the lowest value in each column is shown in red.

Starts that reached the listed regime-switching optima, with a log likelihood within $10^{-3}$ of the optimum: ARX(2,1), K=3, switching AR and variance: 3,021 of 4,896 valid starts; ARX(1,1), K=2, switching variance: 4,997 of 5,000 valid starts. For reference, the listed GARCH-family optima were reached by 4,118 to 4,154 of 5,000 starts.
