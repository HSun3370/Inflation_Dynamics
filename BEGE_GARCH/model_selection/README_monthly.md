```{raw:typst}
#set page(margin: auto)
```

# BEGE Model Selection (Monthly)

Effective sample: 1969M2--2026M9 (692 observations).

Density: every likelihood, collection check and standard error below uses the exact BEGE density, the closed form with a certified evaluation of the confluent hypergeometric function (`BEGE_Density/BEGE_density_exact.py`), with no saddlepoint or Gaussian substitution.

Each BEGE specification is estimated with each of the four mean processes, from 10,000 starting points per pair. For every pair, the table below reports the highest log likelihood among the saved results that pass the collection checks: optimizer convergence, parameter bounds, BEGE stability, finite and positive shape and variance paths, a conditional variance between $10^{-5}$ and $10^{5}$ times the residual variance at every date, and mean-process stationarity. $k$ counts all estimated parameters; $\mathrm{AIC}=2k-2\,\mathrm{LogLik}$ and $\mathrm{BIC}=k\ln N-2\,\mathrm{LogLik}$, and lower values are preferred. All pairs use the same effective sample and residual definition, so their log likelihoods are comparable. The lowest AIC and the lowest BIC are shown in red.

## All Specifications and Mean Processes

**BEGE estimates by specification and mean process**

| Specification | Mean | $k$ | LogLik | AIC | BIC |
|---|---|---:|---:|---:|---:|
| Constant BEGE | SPF forecast | 4 | -27.1678 | 62.3356 | 80.4939 |
| Constant BEGE | ARX(1,1) | 7 | 60.4353 | -106.8707 | -75.0936 |
| Constant BEGE | ARX(2,1) | 8 | 60.7418 | -105.4836 | -69.1669 |
| Constant BEGE | ARX(2,2) | 9 | 60.9996 | -103.9991 | -63.1428 |
| Symmetric BEGE | SPF forecast | 7 | 44.4695 | -74.9390 | -43.1619 |
| Symmetric BEGE | ARX(1,1) | 10 | 104.2489 | <span style="color:red">-188.4978</span> | <span style="color:red">-143.1019</span> |
| Symmetric BEGE | ARX(2,1) | 11 | 105.1647 | -188.3294 | -138.3939 |
| Symmetric BEGE | ARX(2,2) | 12 | 105.3861 | -186.7722 | -132.2971 |
| BadGood BEGE | SPF forecast | 8 | 45.3754 | -74.7508 | -38.4341 |
| BadGood BEGE | ARX(1,1) | 11 | 102.7545 | -183.5091 | -133.5736 |
| BadGood BEGE | ARX(2,1) | 12 | 103.3871 | -182.7741 | -128.2991 |
| BadGood BEGE | ARX(2,2) | 13 | 103.7144 | -181.4288 | -122.4142 |
| Inflation/Deflation BEGE | SPF forecast | 8 | 33.4754 | -50.9508 | -14.6341 |
| Inflation/Deflation BEGE | ARX(1,1) | 11 | 100.6819 | -179.3637 | -129.4283 |
| Inflation/Deflation BEGE | ARX(2,1) | 12 | 101.6830 | -179.3660 | -124.8910 |
| Inflation/Deflation BEGE | ARX(2,2) | 13 | 101.9793 | -177.9586 | -118.9439 |
| Constant-p Full BEGE | SPF forecast | 7 | 40.1669 | -66.3339 | -34.5568 |
| Constant-p Full BEGE | ARX(1,1) | 10 | 103.0251 | -186.0501 | -140.6543 |
| Constant-p Full BEGE | ARX(2,1) | 11 | 103.7037 | -185.4074 | -135.4719 |
| Constant-p Full BEGE | ARX(2,2) | 12 | 104.2302 | -184.4604 | -129.9854 |
| Constant-n Full BEGE | SPF forecast | 7 | 30.1344 | -46.2687 | -14.4916 |
| Constant-n Full BEGE | ARX(1,1) | 10 | 93.5146 | -167.0292 | -121.6333 |
| Constant-n Full BEGE | ARX(2,1) | 11 | 94.5459 | -167.0919 | -117.1564 |
| Constant-n Full BEGE | ARX(2,2) | 12 | 94.8143 | -165.6286 | -111.1536 |
| Full BEGE | SPF forecast | 10 | 58.0033 | -96.0067 | -50.6108 |
| Full BEGE | ARX(1,1) | 13 | 106.7475 | -187.4950 | -128.4804 |
| Full BEGE | ARX(2,1) | 14 | 107.5105 | -187.0210 | -123.4668 |
| Full BEGE | ARX(2,2) | 15 | 108.0695 | -186.1390 | -118.0452 |
| BEGE-EGARCH | SPF forecast | 10 | 62.2788 | -104.5576 | -59.1618 |
| BEGE-EGARCH | ARX(1,1) | 13 | 106.0442 | -186.0883 | -127.0737 |
| BEGE-EGARCH | ARX(2,1) | 14 | 106.6281 | -185.2562 | -121.7020 |
| BEGE-EGARCH | ARX(2,2) | 15 | 107.1597 | -184.3193 | -116.2255 |

Note: $k$ is the number of estimated parameters, the mean-process coefficients plus the BEGE volatility parameters (including the scales $\sigma_p$ and $\sigma_n$).

## Selected Models

Each selection is made over two sets of candidate mean processes: all mean processes, and the ARX mean processes without the SPF forecast mean. The SPF forecast mean takes the professional forecast as the conditional mean and has no estimated mean coefficients; the OLS regressions reject it and its residuals remain autocorrelated. AIC selects Symmetric BEGE with the ARX(1,1) mean, with or without the SPF forecast mean. BIC selects Symmetric BEGE with the ARX(1,1) mean, with or without the SPF forecast mean.

**Selected BEGE models, with and without the SPF forecast mean**

| Criterion | Candidate means | Specification | Mean | $k$ | LogLik | AIC | BIC |
|---|---|---|---|---:|---:|---:|---:|
| AIC | All mean processes | Symmetric BEGE | ARX(1,1) | 10 | 104.2489 | -188.4978 | -143.1019 |
| AIC | Without SPF forecast | Symmetric BEGE | ARX(1,1) | 10 | 104.2489 | -188.4978 | -143.1019 |
| BIC | All mean processes | Symmetric BEGE | ARX(1,1) | 10 | 104.2489 | -188.4978 | -143.1019 |
| BIC | Without SPF forecast | Symmetric BEGE | ARX(1,1) | 10 | 104.2489 | -188.4978 | -143.1019 |

## Estimates of the Selected Models

Standard errors are computed for the selected estimates only, as described under Standard Errors.

### Symmetric BEGE, ARX(1,1)

Selected by AIC and BIC, with and without the SPF forecast mean.

| Specification | Mean | LogLik | AIC | BIC | N | Sample |
|---|---|---:|---:|---:|---:|---|
| Symmetric BEGE | ARX(1,1) | 104.2489 | -188.4978 | -143.1019 | 692 | 1969M2--2026M9 |

Empirical path quantiles:

| Series | 5% | Median | 95% |
|---|---:|---:|---:|
| $p_t$ | 3.1999 | 4.6110 | 14.1077 |
| $n_t$ | 0.1024 | 0.2845 | 1.5339 |
| $\sigma_t^2$ | 0.0239 | 0.0409 | 0.1551 |
| $\kappa_{3,t}$ | -0.0169 | -0.0013 | 0.0010 |
| $\kappa_{4,t}$ | 0.0020 | 0.0046 | 0.0224 |

Mean process:

$$
\pi_{t+1} = 0.0343 + 0.4236\,\pi_t + 0.5444\,SPF_t + u_{t+1}
$$

BEGE volatility process:

$$
\begin{aligned}
u_t &= 0.0775\,\omega_{p,t} - 0.2141\,\omega_{n,t},\\
\omega_{p,t} &\sim \tilde{\Gamma}(p_t,1),\qquad \omega_{n,t}\sim \tilde{\Gamma}(n_t,1).
\end{aligned}
$$

$$
\begin{aligned}
p_t &= 0.8885 + 0.6872\,p_{t-1} + \frac{0.2957}{2(0.0775)^2}\,(u_{t-1}^+)^2 + \frac{0.1418}{2(0.0775)^2}\,(u_{t-1}^-)^2,\\
n_t &= 0.0173 + 0.6872\,n_{t-1} + \frac{0.2957}{2(0.2141)^2}\,(u_{t-1}^+)^2 + \frac{0.1418}{2(0.2141)^2}\,(u_{t-1}^-)^2
\end{aligned}
$$

Parameter table:

| Parameter | Estimate | Std. Error |
|---|---:|---:|
| $c$ | 0.0343 | 0.0169 |
| $\rho_1$ | 0.4236 | 0.0411 |
| $\phi_1$ | 0.5444 | 0.0640 |
| $p_0$ | 0.8885 | 0.3797 |
| $n_0$ | 0.0173 | 0.0156 |
| $\rho$ | 0.6872 | 0.0715 |
| $\phi^+$ | 0.2957 | 0.0729 |
| $\phi^-$ | 0.1418 | 0.0829 |
| $\sigma_p$ | 0.0775 | 0.0195 |
| $\sigma_n$ | 0.2141 | 0.0452 |
