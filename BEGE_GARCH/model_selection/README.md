```{raw:typst}
#set page(margin: auto)
```

# BEGE Model Selection

Effective sample: 1969Q2--2026Q3 (230 observations).

Density: every likelihood, collection check and standard error below uses the exact BEGE density, the closed form with a certified evaluation of the confluent hypergeometric function (`BEGE_Density/BEGE_density_exact.py`), with no saddlepoint or Gaussian substitution.

Each BEGE specification is estimated with each of the four mean processes, from 10,000 starting points per pair. For every pair, the table below reports the highest log likelihood among the saved results that pass the collection checks: optimizer convergence, parameter bounds, BEGE stability, finite and positive shape and variance paths, a conditional variance between $10^{-5}$ and $10^{5}$ times the residual variance at every date, and mean-process stationarity. $k$ counts all estimated parameters; $\mathrm{AIC}=2k-2\,\mathrm{LogLik}$ and $\mathrm{BIC}=k\ln N-2\,\mathrm{LogLik}$, and lower values are preferred. All pairs use the same effective sample and residual definition, so their log likelihoods are comparable. The lowest AIC and the lowest BIC are shown in red.

## All Specifications and Mean Processes

**BEGE estimates by specification and mean process**

| Specification | Mean | $k$ | LogLik | AIC | BIC |
|---|---|---:|---:|---:|---:|
| Constant BEGE | SPF forecast | 4 | -206.4806 | 420.9612 | 434.7135 |
| Constant BEGE | ARX(1,1) | 7 | -191.3967 | 396.7934 | 420.8600 |
| Constant BEGE | ARX(2,1) | 8 | -188.3045 | 392.6091 | 420.1137 |
| Constant BEGE | ARX(2,2) | 9 | -188.2489 | 394.4978 | 425.4405 |
| Symmetric BEGE | SPF forecast | 7 | -181.3942 | 376.7884 | 400.8549 |
| Symmetric BEGE | ARX(1,1) | 10 | -175.4103 | 370.8206 | 405.2014 |
| Symmetric BEGE | ARX(2,1) | 11 | -174.1276 | 370.2552 | 408.0741 |
| Symmetric BEGE | ARX(2,2) | 12 | -174.0997 | 372.1993 | 413.4563 |
| BadGood BEGE | SPF forecast | 8 | -184.0292 | 384.0583 | 411.5630 |
| BadGood BEGE | ARX(1,1) | 11 | -176.4566 | 374.9131 | 412.7320 |
| BadGood BEGE | ARX(2,1) | 12 | -173.1956 | 370.3911 | 411.6481 |
| BadGood BEGE | ARX(2,2) | 13 | -171.6758 | 369.3516 | 414.0466 |
| Inflation/Deflation BEGE | SPF forecast | 8 | -183.1864 | 382.3728 | 409.8775 |
| Inflation/Deflation BEGE | ARX(1,1) | 11 | -176.2517 | 374.5033 | 412.3222 |
| Inflation/Deflation BEGE | ARX(2,1) | 12 | -173.8393 | 371.6786 | 412.9356 |
| Inflation/Deflation BEGE | ARX(2,2) | 13 | -173.8199 | 373.6398 | 418.3349 |
| Constant-p Full BEGE | SPF forecast | 7 | -180.4898 | 374.9797 | <span style="color:red">399.0462</span> |
| Constant-p Full BEGE | ARX(1,1) | 10 | -173.5655 | 367.1311 | 401.5119 |
| Constant-p Full BEGE | ARX(2,1) | 11 | -172.9558 | 367.9116 | 405.7305 |
| Constant-p Full BEGE | ARX(2,2) | 12 | -172.9487 | 369.8974 | 411.1543 |
| Constant-n Full BEGE | SPF forecast | 7 | -183.9705 | 381.9410 | 406.0076 |
| Constant-n Full BEGE | ARX(1,1) | 10 | -177.8556 | 375.7112 | 410.0919 |
| Constant-n Full BEGE | ARX(2,1) | 11 | -176.6906 | 375.3812 | 413.2001 |
| Constant-n Full BEGE | ARX(2,2) | 12 | -176.6741 | 377.3481 | 418.6051 |
| Full BEGE | SPF forecast | 10 | -177.9250 | 375.8500 | 410.2308 |
| Full BEGE | ARX(1,1) | 13 | -171.5789 | 369.1578 | 413.8529 |
| Full BEGE | ARX(2,1) | 14 | -169.8627 | 367.7254 | 415.8585 |
| Full BEGE | ARX(2,2) | 15 | -168.9796 | 367.9592 | 419.5304 |
| BEGE-EGARCH | SPF forecast | 10 | -174.0304 | 368.0608 | 402.4416 |
| BEGE-EGARCH | ARX(1,1) | 13 | -167.9694 | <span style="color:red">361.9389</span> | 406.6339 |
| BEGE-EGARCH | ARX(2,1) | 14 | -168.5764 | 365.1528 | 413.2860 |
| BEGE-EGARCH | ARX(2,2) | 15 | -168.2715 | 366.5430 | 418.1142 |

Note: $k$ is the number of estimated parameters, the mean-process coefficients plus the BEGE volatility parameters (including the scales $\sigma_p$ and $\sigma_n$).

## Selected Models

Each selection is made over two sets of candidate mean processes: all mean processes, and the ARX mean processes without the SPF forecast mean. The SPF forecast mean takes the professional forecast as the conditional mean and has no estimated mean coefficients; the OLS regressions reject it and its residuals remain autocorrelated. AIC selects BEGE-EGARCH with the ARX(1,1) mean, with or without the SPF forecast mean. BIC selects Constant-p Full BEGE with the SPF forecast mean over all mean processes, and Constant-p Full BEGE with the ARX(1,1) mean without the SPF forecast mean (BIC 401.5119 against 399.0462).

**Selected BEGE models, with and without the SPF forecast mean**

| Criterion | Candidate means | Specification | Mean | $k$ | LogLik | AIC | BIC |
|---|---|---|---|---:|---:|---:|---:|
| AIC | All mean processes | BEGE-EGARCH | ARX(1,1) | 13 | -167.9694 | 361.9389 | 406.6339 |
| AIC | Without SPF forecast | BEGE-EGARCH | ARX(1,1) | 13 | -167.9694 | 361.9389 | 406.6339 |
| BIC | All mean processes | Constant-p Full BEGE | SPF forecast | 7 | -180.4898 | 374.9797 | 399.0462 |
| BIC | Without SPF forecast | Constant-p Full BEGE | ARX(1,1) | 10 | -173.5655 | 367.1311 | 401.5119 |

## Estimates of the Selected Models

Standard errors are computed for the selected estimates only, as described under Standard Errors.

### BEGE-EGARCH, ARX(1,1)

Selected by AIC, with and without the SPF forecast mean.

| Specification | Mean | LogLik | AIC | BIC | N | Sample |
|---|---|---:|---:|---:|---:|---|
| BEGE-EGARCH | ARX(1,1) | -167.9694 | 361.9389 | 406.6339 | 230 | 1969Q2--2026Q3 |

Empirical path quantiles:

| Series | 5% | Median | 95% |
|---|---:|---:|---:|
| $p_t$ | 0.3502 | 1.1570 | 5.8285 |
| $n_t$ | 0.3101 | 0.4900 | 1.4144 |
| $\sigma_t^2$ | 0.1956 | 0.3090 | 1.0698 |
| $\kappa_{3,t}$ | -0.2787 | -0.0419 | 0.1310 |
| $\kappa_{4,t}$ | 0.2605 | 0.3992 | 1.1577 |

Mean process:

$$
\pi_{t+1} = 0.1249 + 0.1821\,\pi_t + 0.7818\,SPF_t + u_{t+1}
$$

BEGE volatility process:

$$
\begin{aligned}
u_t &= 0.3558\,\omega_{p,t} - 0.5549\,\omega_{n,t},\\
\omega_{p,t} &\sim \tilde{\Gamma}(p_t,1),\qquad \omega_{n,t}\sim \tilde{\Gamma}(n_t,1).
\end{aligned}
$$

$$
\begin{aligned}
\ln p_t &= 0.0419 + 0.7876\,\ln p_{t-1} + 0.0012\,\left(|z_{t-1}| - \sqrt{2/\pi}\right) + 0.4318\,z_{t-1},\\
\ln n_t &= -0.2390 + 0.5145\,\ln n_{t-1} + 0.5740\,\left(|z_{t-1}| - \sqrt{2/\pi}\right) + 0.1167\,z_{t-1},\\
z_t &= u_t/\sigma_t,\qquad \sigma_t^2 = (0.3558)^2\,p_t + (0.5549)^2\,n_t
\end{aligned}
$$

Parameter table:

| Parameter | Estimate | Std. Error |
|---|---:|---:|
| $c$ | 0.1249 | 0.0185 |
| $\rho_1$ | 0.1821 | 0.0617 |
| $\phi_1$ | 0.7818 | 0.0657 |
| $\omega_p$ | 0.0419 | 0.0575 |
| $\omega_n$ | -0.2390 | 0.0940 |
| $\beta_p$ | 0.7876 | 0.0312 |
| $\beta_n$ | 0.5145 | 0.1351 |
| $\alpha_p$ | 0.0012 | 0.0892 |
| $\alpha_n$ | 0.5740 | 0.1284 |
| $\gamma_p$ | 0.4318 | 0.0627 |
| $\gamma_n$ | 0.1167 | 0.1026 |
| $\sigma_p$ | 0.3558 | 0.0554 |
| $\sigma_n$ | 0.5549 | 0.0664 |

### Constant-p Full BEGE, SPF forecast

Selected by BIC over all mean processes.

| Specification | Mean | LogLik | AIC | BIC | N | Sample |
|---|---|---:|---:|---:|---:|---|
| Constant-p Full BEGE | SPF forecast | -180.4898 | 374.9797 | 399.0462 | 230 | 1969Q2--2026Q3 |

Empirical path quantiles:

| Series | 5% | Median | 95% |
|---|---:|---:|---:|
| $p_t$ | 3.0643 | 3.0643 | 3.0643 |
| $n_t$ | 0.1595 | 0.3229 | 3.1927 |
| $\sigma_t^2$ | 0.2006 | 0.2727 | 1.5386 |
| $\kappa_{3,t}$ | -1.8171 | -0.1355 | -0.0397 |
| $\kappa_{4,t}$ | 0.2194 | 0.4102 | 3.7607 |

Mean process:

$$
\pi_{t+1} = SPF_t + u_{t+1}
$$

No estimated mean-process coefficients.

BEGE volatility process:

$$
\begin{aligned}
u_t &= 0.2062\,\omega_{p,t} - 0.6642\,\omega_{n,t},\\
\omega_{p,t} &\sim \tilde{\Gamma}(p_t,1),\qquad \omega_{n,t}\sim \tilde{\Gamma}(n_t,1).
\end{aligned}
$$

$$
\begin{aligned}
p_t &= 3.0643,\\
n_t &= 0.0925 + 0.4030\,n_{t-1} + \frac{1.1255}{2(0.6642)^2}\,(u_{t-1}^+)^2 + \frac{0.0000}{2(0.6642)^2}\,(u_{t-1}^-)^2
\end{aligned}
$$

Parameter table:

| Parameter | Estimate | Std. Error |
|---|---:|---:|
| $p_0$ | 3.0643 | 0.9362 |
| $n_0$ | 0.0925 | 0.0396 |
| $\rho_n$ | 0.4030 | 0.0857 |
| $\phi_n^+$ | 1.1255 | 0.1606 |
| $\phi_n^-$ | 0.0000 | 0.0244† |
| $\sigma_p$ | 0.2062 | 0.0436 |
| $\sigma_n$ | 0.6642 | 0.1356 |

† Rough standard error. The estimate is on the boundary of its admissible range, or its sandwich standard error is not numerically identified, so the usual normal approximation does not apply. Method: $\phi_n^-$: sandwich SE with the likelihood extended across the bound.

### Constant-p Full BEGE, ARX(1,1)

Selected by BIC without the SPF forecast mean.

| Specification | Mean | LogLik | AIC | BIC | N | Sample |
|---|---|---:|---:|---:|---:|---|
| Constant-p Full BEGE | ARX(1,1) | -173.5655 | 367.1311 | 401.5119 | 230 | 1969Q2--2026Q3 |

Empirical path quantiles:

| Series | 5% | Median | 95% |
|---|---:|---:|---:|
| $p_t$ | 2.7564 | 2.7564 | 2.7564 |
| $n_t$ | 0.0923 | 0.3526 | 4.2981 |
| $\sigma_t^2$ | 0.1672 | 0.2215 | 1.0449 |
| $\kappa_{3,t}$ | -0.7511 | 0.0013 | 0.0509 |
| $\kappa_{4,t}$ | 0.0718 | 0.1398 | 1.1709 |

Mean process:

$$
\pi_{t+1} = 0.1219 + 0.1767\,\pi_t + 0.7860\,SPF_t + u_{t+1}
$$

BEGE volatility process:

$$
\begin{aligned}
u_t &= 0.2317\,\omega_{p,t} - 0.4568\,\omega_{n,t},\\
\omega_{p,t} &\sim \tilde{\Gamma}(p_t,1),\qquad \omega_{n,t}\sim \tilde{\Gamma}(n_t,1).
\end{aligned}
$$

$$
\begin{aligned}
p_t &= 2.7564,\\
n_t &= 0.0436 + 0.4475\,n_{t-1} + \frac{1.0248}{2(0.4568)^2}\,(u_{t-1}^+)^2 + \frac{0.0459}{2(0.4568)^2}\,(u_{t-1}^-)^2
\end{aligned}
$$

Parameter table:

| Parameter | Estimate | Std. Error |
|---|---:|---:|
| $c$ | 0.1219 | 0.0667 |
| $\rho_1$ | 0.1767 | 0.0609 |
| $\phi_1$ | 0.7860 | 0.0937 |
| $p_0$ | 2.7564 | 0.7982 |
| $n_0$ | 0.0436 | 0.0458 |
| $\rho_n$ | 0.4475 | 0.0788 |
| $\phi_n^+$ | 1.0248 | 0.1465 |
| $\phi_n^-$ | 0.0459 | 0.0290 |
| $\sigma_p$ | 0.2317 | 0.0486 |
| $\sigma_n$ | 0.4568 | 0.1116 |
