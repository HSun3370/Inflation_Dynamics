```{raw:typst}
#set page(margin: auto)
```

# BEGE Model Selection

Effective sample: 1969Q2--2026Q3 (230 observations).

Each BEGE specification is estimated with each of the five mean processes, from 10,000 starting points per pair. For every pair, the table below reports the highest log likelihood among the saved results that pass the collection checks: optimizer convergence, parameter bounds, BEGE stability, finite and positive shape and variance paths, and mean-process stationarity. $k$ counts all estimated parameters; $\mathrm{AIC}=2k-2\,\mathrm{LogLik}$ and $\mathrm{BIC}=k\ln N-2\,\mathrm{LogLik}$, and lower values are preferred. All pairs use the same effective sample and residual definition, so their log likelihoods are comparable. The lowest AIC and the lowest BIC are shown in red.

## All Specifications and Mean Processes

**BEGE estimates by specification and mean process**

| Specification | Mean | $k$ | LogLik | AIC | BIC |
|---|---|---:|---:|---:|---:|
| Constant BEGE | Zero | 4 | -317.1832 | 642.3664 | 656.1187 |
| Constant BEGE | Constant | 4 | -206.4806 | 420.9612 | 434.7135 |
| Constant BEGE | ARX(1,1) | 7 | -191.3967 | 396.7934 | 420.8600 |
| Constant BEGE | ARX(2,1) | 8 | -188.3045 | 392.6091 | 420.1137 |
| Constant BEGE | ARX(2,2) | 9 | -188.2489 | 394.4978 | 425.4405 |
| Symmetric BEGE | Zero | 7 | -268.5233 | 551.0466 | 575.1132 |
| Symmetric BEGE | Constant | 7 | -181.9584 | 377.9167 | 401.9833 |
| Symmetric BEGE | ARX(1,1) | 10 | -175.4103 | 370.8206 | 405.2014 |
| Symmetric BEGE | ARX(2,1) | 11 | -174.1276 | 370.2552 | 408.0741 |
| Symmetric BEGE | ARX(2,2) | 12 | -174.0997 | 372.1993 | 413.4563 |
| BadGood BEGE | Zero | 8 | -264.2975 | 544.5949 | 572.0995 |
| BadGood BEGE | Constant | 8 | -184.0884 | 384.1769 | 411.6815 |
| BadGood BEGE | ARX(1,1) | 11 | -176.4570 | 374.9140 | 412.7329 |
| BadGood BEGE | ARX(2,1) | 12 | -173.1956 | 370.3912 | 411.6481 |
| BadGood BEGE | ARX(2,2) | 13 | -171.7231 | 369.4462 | 414.1413 |
| Inflation/Deflation BEGE | Zero | 8 | -271.5814 | 559.1628 | 586.6674 |
| Inflation/Deflation BEGE | Constant | 8 | -183.5131 | 383.0261 | 410.5307 |
| Inflation/Deflation BEGE | ARX(1,1) | 11 | -176.3213 | 374.6427 | 412.4616 |
| Inflation/Deflation BEGE | ARX(2,1) | 12 | -173.8501 | 371.7001 | 412.9571 |
| Inflation/Deflation BEGE | ARX(2,2) | 13 | -173.8289 | 373.6579 | 418.3529 |
| Constant-p Full BEGE | Zero | 7 | -251.3180 | 516.6359 | 540.7025 |
| Constant-p Full BEGE | Constant | 7 | -180.4898 | 374.9797 | <span style="color:red">399.0462</span> |
| Constant-p Full BEGE | ARX(1,1) | 10 | -173.5656 | 367.1311 | 401.5119 |
| Constant-p Full BEGE | ARX(2,1) | 11 | -172.9559 | 367.9117 | 405.7306 |
| Constant-p Full BEGE | ARX(2,2) | 12 | -172.9488 | 369.8975 | 411.1545 |
| Constant-n Full BEGE | Zero | 7 | -280.9596 | 575.9193 | 599.9858 |
| Constant-n Full BEGE | Constant | 7 | -184.4953 | 382.9905 | 407.0571 |
| Constant-n Full BEGE | ARX(1,1) | 10 | -177.9403 | 375.8806 | 410.2614 |
| Constant-n Full BEGE | ARX(2,1) | 11 | -176.6989 | 375.3977 | 413.2166 |
| Constant-n Full BEGE | ARX(2,2) | 12 | -176.6814 | 377.3629 | 418.6198 |
| Full BEGE | Zero | 10 | -247.9010 | 515.8020 | 550.1828 |
| Full BEGE | Constant | 10 | -178.5527 | 377.1054 | 411.4862 |
| Full BEGE | ARX(1,1) | 13 | -171.5869 | 369.1739 | 413.8689 |
| Full BEGE | ARX(2,1) | 14 | -170.6852 | 369.3704 | 417.5035 |
| Full BEGE | ARX(2,2) | 15 | -168.9699 | 367.9398 | 419.5110 |
| BEGE-EGARCH | Zero | 10 | -237.5217 | 495.0435 | 529.4243 |
| BEGE-EGARCH | Constant | 10 | -175.4384 | 370.8769 | 405.2577 |
| BEGE-EGARCH | ARX(1,1) | 13 | -167.3416 | <span style="color:red">360.6832</span> | 405.3783 |
| BEGE-EGARCH | ARX(2,1) | 14 | -167.6026 | 363.2053 | 411.3384 |
| BEGE-EGARCH | ARX(2,2) | 15 | -169.7827 | 369.5655 | 421.1367 |

## Selected Models

The Constant mean uses the professional forecast as the conditional mean and estimates no mean coefficients. The OLS regressions reject it, and its residuals remain autocorrelated, so the selection is also reported with the Constant mean excluded from the candidates. AIC selects BEGE-EGARCH with the ARX(1,1) mean, which does not use the Constant mean. BIC selects Constant-p Full BEGE with the Constant mean; excluding the Constant mean, it selects Constant-p Full BEGE with the ARX(1,1) mean.

**Selected BEGE models**

| Criterion | Candidate means | Specification | Mean | $k$ | LogLik | AIC | BIC |
|---|---|---|---|---:|---:|---:|---:|
| AIC | All means | BEGE-EGARCH | ARX(1,1) | 13 | -167.3416 | 360.6832 | 405.3783 |
| AIC | Excluding Constant | BEGE-EGARCH | ARX(1,1) | 13 | -167.3416 | 360.6832 | 405.3783 |
| BIC | All means | Constant-p Full BEGE | Constant | 7 | -180.4898 | 374.9797 | 399.0462 |
| BIC | Excluding Constant | Constant-p Full BEGE | ARX(1,1) | 10 | -173.5656 | 367.1311 | 401.5119 |

## Estimates of the Selected Models

Standard errors are computed for the selected estimates only, as described under Standard Errors.

### BEGE-EGARCH, ARX(1,1)

Selected by AIC, over all means and with the Constant mean excluded.

| Specification | Mean | LogLik | AIC | BIC | N | Sample |
|---|---|---:|---:|---:|---:|---|
| BEGE-EGARCH | ARX(1,1) | -167.3416 | 360.6832 | 405.3783 | 230 | 1969Q2--2026Q3 |

Empirical path quantiles:

| Series | 5% | Median | 95% |
|---|---:|---:|---:|
| $p_t$ | 0.2802 | 1.0267 | 5.5818 |
| $n_t$ | 0.3404 | 0.6140 | 2.1203 |
| $\sigma_t^2$ | 0.1644 | 0.2939 | 1.1183 |
| $\kappa_{3,t}$ | -0.2308 | 0.0038 | 0.2225 |
| $\kappa_{4,t}$ | 0.1708 | 0.2976 | 1.0491 |

Mean process:

$$
\pi_{t+1} = 0.1057 + 0.2237\,\pi_t + 0.7446\,SPF_t + u_{t+1}
$$

BEGE volatility process:

$$
\begin{aligned}
u_t &= 0.3703\,\omega_{p,t} - 0.4624\,\omega_{n,t},\\
\omega_{p,t} &\sim \tilde{\Gamma}(p_t,1),\qquad \omega_{n,t}\sim \tilde{\Gamma}(n_t,1).
\end{aligned}
$$

$$
\begin{aligned}
\ln p_t &= 0.0070 + 0.7997\,\ln p_{t-1} + 0.0203\,\left(|z_{t-1}| - \sqrt{2/\pi}\right) + 0.4531\,z_{t-1},\\
\ln n_t &= -0.1198 + 0.5281\,\ln n_{t-1} + 0.7112\,\left(|z_{t-1}| - \sqrt{2/\pi}\right) + 0.1336\,z_{t-1},\\
z_t &= u_t/\sigma_t,\qquad \sigma_t^2 = (0.3703)^2\,p_t + (0.4624)^2\,n_t
\end{aligned}
$$

Parameter table:

| Parameter | Estimate | Std. Error |
|---|---:|---:|
| $c$ | 0.1057 | 0.0271 |
| $\rho_1$ | 0.2237 | 0.0349 |
| $\phi_1$ | 0.7446 | 0.0431 |
| $\omega_p$ | 0.0070 | 0.0532 |
| $\omega_n$ | -0.1198 | 0.0883 |
| $\beta_p$ | 0.7997 | 0.0250 |
| $\beta_n$ | 0.5281 | 0.0371 |
| $\alpha_p$ | 0.0203 | 0.0811 |
| $\alpha_n$ | 0.7112 | 0.0670 |
| $\gamma_p$ | 0.4531 | 0.0683 |
| $\gamma_n$ | 0.1336 | 0.0553 |
| $\sigma_p$ | 0.3703 | 0.0682 |
| $\sigma_n$ | 0.4624 | 0.0641 |

### Constant-p Full BEGE, Constant

Selected by BIC, over all means.

| Specification | Mean | LogLik | AIC | BIC | N | Sample |
|---|---|---:|---:|---:|---:|---|
| Constant-p Full BEGE | Constant | -180.4898 | 374.9797 | 399.0462 | 230 | 1969Q2--2026Q3 |

Empirical path quantiles:

| Series | 5% | Median | 95% |
|---|---:|---:|---:|
| $p_t$ | 3.0644 | 3.0644 | 3.0644 |
| $n_t$ | 0.1595 | 0.3229 | 3.1921 |
| $\sigma_t^2$ | 0.2006 | 0.2727 | 1.5386 |
| $\kappa_{3,t}$ | -1.8173 | -0.1356 | -0.0398 |
| $\kappa_{4,t}$ | 0.2195 | 0.4103 | 3.7616 |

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
p_t &= 3.0644,\\
n_t &= 0.0925 + 0.4030\,n_{t-1} + \frac{1.1255}{2(0.6642)^2}\,(u_{t-1}^+)^2 + \frac{0.0000}{2(0.6642)^2}\,(u_{t-1}^-)^2
\end{aligned}
$$

Parameter table:

| Parameter | Estimate | Std. Error |
|---|---:|---:|
| $p_0$ | 3.0644 | 0.7152 |
| $n_0$ | 0.0925 | 0.0389 |
| $\rho_n$ | 0.4030 | 0.0875 |
| $\phi_n^+$ | 1.1255 | 0.1640 |
| $\phi_n^-$ | 0.0000 | 0.0243† |
| $\sigma_p$ | 0.2062 | 0.0350 |
| $\sigma_n$ | 0.6642 | 0.1354 |

† Rough standard error. The estimate is on the boundary of its admissible range, or its sandwich standard error is not numerically identified, so the usual normal approximation does not apply. Method: $\phi_n^-$: sandwich SE with the likelihood extended across the bound.

### Constant-p Full BEGE, ARX(1,1)

Selected by BIC, with the Constant mean excluded.

| Specification | Mean | LogLik | AIC | BIC | N | Sample |
|---|---|---:|---:|---:|---:|---|
| Constant-p Full BEGE | ARX(1,1) | -173.5656 | 367.1311 | 401.5119 | 230 | 1969Q2--2026Q3 |

Empirical path quantiles:

| Series | 5% | Median | 95% |
|---|---:|---:|---:|
| $p_t$ | 2.7597 | 2.7597 | 2.7597 |
| $n_t$ | 0.0924 | 0.3518 | 4.2893 |
| $\sigma_t^2$ | 0.1673 | 0.2215 | 1.0451 |
| $\kappa_{3,t}$ | -0.7521 | 0.0012 | 0.0508 |
| $\kappa_{4,t}$ | 0.0718 | 0.1399 | 1.1735 |

Mean process:

$$
\pi_{t+1} = 0.1221 + 0.1766\,\pi_t + 0.7859\,SPF_t + u_{t+1}
$$

BEGE volatility process:

$$
\begin{aligned}
u_t &= 0.2315\,\omega_{p,t} - 0.4573\,\omega_{n,t},\\
\omega_{p,t} &\sim \tilde{\Gamma}(p_t,1),\qquad \omega_{n,t}\sim \tilde{\Gamma}(n_t,1).
\end{aligned}
$$

$$
\begin{aligned}
p_t &= 2.7597,\\
n_t &= 0.0436 + 0.4475\,n_{t-1} + \frac{1.0247}{2(0.4573)^2}\,(u_{t-1}^+)^2 + \frac{0.0460}{2(0.4573)^2}\,(u_{t-1}^-)^2
\end{aligned}
$$

Parameter table:

| Parameter | Estimate | Std. Error |
|---|---:|---:|
| $c$ | 0.1221 | 0.2579 |
| $\rho_1$ | 0.1766 | 0.1812 |
| $\phi_1$ | 0.7859 | 0.4548 |
| $p_0$ | 2.7597 | 0.4503 |
| $n_0$ | 0.0436 | 0.0710 |
| $\rho_n$ | 0.4475 | 0.3804 |
| $\phi_n^+$ | 1.0247 | 0.6801 |
| $\phi_n^-$ | 0.0460 | 0.0648 |
| $\sigma_p$ | 0.2315 | 0.0180 |
| $\sigma_n$ | 0.4573 | 0.2519 |
