```{raw:typst}
#set page(margin: auto)
```

```{raw:typst}
#set text(fill: rgb("#808080"))
#show text: set text(fill: rgb("#808080"))
```

# BEGE Model Selection (Monthly)

Effective sample: 1969M2--2026M9 (692 observations).

Each BEGE specification is estimated with each of the five mean processes, from 10,000 starting points per pair. For every pair, the table below reports the highest log likelihood among the saved results that pass the collection checks: optimizer convergence, parameter bounds, BEGE stability, finite and positive shape and variance paths, and mean-process stationarity. $k$ counts all estimated parameters; $\mathrm{AIC}=2k-2\,\mathrm{LogLik}$ and $\mathrm{BIC}=k\ln N-2\,\mathrm{LogLik}$, and lower values are preferred. All pairs use the same effective sample and residual definition, so their log likelihoods are comparable. The lowest AIC and the lowest BIC are shown in red.

## All Specifications and Mean Processes

**BEGE estimates by specification and mean process**

| Specification | Mean | $k$ | LogLik | AIC | BIC |
|---|---|---:|---:|---:|---:|
| Constant BEGE | Zero | 4 | -226.4295 | 460.8590 | 479.0173 |
| Constant BEGE | Constant | 4 | -27.1678 | 62.3356 | 80.4939 |
| Constant BEGE | ARX(1,1) | 7 | 60.4353 | -106.8706 | -75.0935 |
| Constant BEGE | ARX(2,1) | 8 | 60.7418 | -105.4836 | -69.1669 |
| Constant BEGE | ARX(2,2) | 9 | 60.9996 | -103.9991 | -63.1428 |
| Symmetric BEGE | Zero | 7 | -128.5816 | 271.1632 | 302.9403 |
| Symmetric BEGE | Constant | 7 | 44.0557 | -74.1113 | -42.3342 |
| Symmetric BEGE | ARX(1,1) | 10 | 104.2258 | <span style="color:red">-188.4515</span> | <span style="color:red">-143.0557</span> |
| Symmetric BEGE | ARX(2,1) | 11 | 105.1415 | -188.2830 | -138.3476 |
| Symmetric BEGE | ARX(2,2) | 12 | 105.3633 | -186.7265 | -132.2515 |
| BadGood BEGE | Zero | 8 | -113.9169 | 243.8337 | 280.1504 |
| BadGood BEGE | Constant | 8 | 45.2233 | -74.4465 | -38.1298 |
| BadGood BEGE | ARX(1,1) | 11 | 102.7542 | -183.5083 | -133.5729 |
| BadGood BEGE | ARX(2,1) | 12 | 103.3870 | -182.7740 | -128.2989 |
| BadGood BEGE | ARX(2,2) | 13 | 103.7101 | -181.4203 | -122.4057 |
| Inflation/Deflation BEGE | Zero | 8 | -121.1412 | 258.2824 | 294.5991 |
| Inflation/Deflation BEGE | Constant | 8 | 33.3299 | -50.6598 | -14.3431 |
| Inflation/Deflation BEGE | ARX(1,1) | 11 | 100.6411 | -179.2822 | -129.3467 |
| Inflation/Deflation BEGE | ARX(2,1) | 12 | 101.6400 | -179.2801 | -124.8050 |
| Inflation/Deflation BEGE | ARX(2,2) | 13 | 101.9370 | -177.8741 | -118.8594 |
| Constant-p Full BEGE | Zero | 7 | -106.6285 | 227.2571 | 259.0342 |
| Constant-p Full BEGE | Constant | 7 | 40.1667 | -66.3334 | -34.5563 |
| Constant-p Full BEGE | ARX(1,1) | 10 | 103.0246 | -186.0493 | -140.6534 |
| Constant-p Full BEGE | ARX(2,1) | 11 | 103.7032 | -185.4064 | -135.4710 |
| Constant-p Full BEGE | ARX(2,2) | 12 | 104.2254 | -184.4508 | -129.9758 |
| Constant-n Full BEGE | Zero | 7 | -141.7604 | 297.5208 | 329.2979 |
| Constant-n Full BEGE | Constant | 7 | 28.7195 | -43.4389 | -11.6618 |
| Constant-n Full BEGE | ARX(1,1) | 10 | 93.4747 | -166.9493 | -121.5535 |
| Constant-n Full BEGE | ARX(2,1) | 11 | 94.5068 | -167.0135 | -117.0781 |
| Constant-n Full BEGE | ARX(2,2) | 12 | 94.7731 | -165.5461 | -111.0711 |
| Full BEGE | Zero | 10 | -84.9362 | 189.8724 | 235.2683 |
| Full BEGE | Constant | 10 | 57.9923 | -95.9847 | -50.5888 |
| Full BEGE | ARX(1,1) | 13 | 106.7472 | -187.4944 | -128.4798 |
| Full BEGE | ARX(2,1) | 14 | 107.5103 | -187.0207 | -123.4665 |
| Full BEGE | ARX(2,2) | 15 | 108.0682 | -186.1364 | -118.0426 |
| BEGE-EGARCH | Zero | 10 | -36.8595 | 93.7191 | 139.1149 |
| BEGE-EGARCH | Constant | 10 | 61.9981 | -103.9962 | -58.6003 |
| BEGE-EGARCH | ARX(1,1) | 13 | 106.0281 | -186.0562 | -127.0416 |
| BEGE-EGARCH | ARX(2,1) | 14 | 106.6195 | -185.2390 | -121.6848 |
| BEGE-EGARCH | ARX(2,2) | 15 | 106.9987 | -183.9974 | -115.9036 |

## Selected Models

The Constant mean uses the professional forecast as the conditional mean and estimates no mean coefficients. The OLS regressions reject it, and its residuals remain autocorrelated, so the selection is also reported with the Constant mean excluded from the candidates. AIC selects Symmetric BEGE with the ARX(1,1) mean, which does not use the Constant mean. BIC selects Symmetric BEGE with the ARX(1,1) mean, which does not use the Constant mean.

**Selected BEGE models**

| Criterion | Candidate means | Specification | Mean | $k$ | LogLik | AIC | BIC |
|---|---|---|---|---:|---:|---:|---:|
| AIC | All means | Symmetric BEGE | ARX(1,1) | 10 | 104.2258 | -188.4515 | -143.0557 |
| AIC | Excluding Constant | Symmetric BEGE | ARX(1,1) | 10 | 104.2258 | -188.4515 | -143.0557 |
| BIC | All means | Symmetric BEGE | ARX(1,1) | 10 | 104.2258 | -188.4515 | -143.0557 |
| BIC | Excluding Constant | Symmetric BEGE | ARX(1,1) | 10 | 104.2258 | -188.4515 | -143.0557 |

## Estimates of the Selected Models

Standard errors are computed for the selected estimates only, as described under Standard Errors.

### Symmetric BEGE, ARX(1,1)

Selected by AIC and BIC, over all means and with the Constant mean excluded.

| Specification | Mean | LogLik | AIC | BIC | N | Sample |
|---|---|---:|---:|---:|---:|---|
| Symmetric BEGE | ARX(1,1) | 104.2258 | -188.4515 | -143.0557 | 692 | 1969M2--2026M9 |

Empirical path quantiles:

| Series | 5% | Median | 95% |
|---|---:|---:|---:|
| $p_t$ | 3.1773 | 4.5737 | 13.9727 |
| $n_t$ | 0.1029 | 0.2854 | 1.5378 |
| $\sigma_t^2$ | 0.0240 | 0.0409 | 0.1550 |
| $\kappa_{3,t}$ | -0.0168 | -0.0013 | 0.0010 |
| $\kappa_{4,t}$ | 0.0020 | 0.0046 | 0.0223 |

Mean process:

$$
\pi_{t+1} = 0.0343 + 0.4235\,\pi_t + 0.5442\,SPF_t + u_{t+1}
$$

BEGE volatility process:

$$
\begin{aligned}
u_t &= 0.0779\,\omega_{p,t} - 0.2137\,\omega_{n,t},\\
\omega_{p,t} &\sim \tilde{\Gamma}(p_t,1),\qquad \omega_{n,t}\sim \tilde{\Gamma}(n_t,1).
\end{aligned}
$$

$$
\begin{aligned}
p_t &= 0.8825 + 0.6872\,p_{t-1} + \frac{0.2952}{2(0.0779)^2}\,(u_{t-1}^+)^2 + \frac{0.1417}{2(0.0779)^2}\,(u_{t-1}^-)^2,\\
n_t &= 0.0174 + 0.6872\,n_{t-1} + \frac{0.2952}{2(0.2137)^2}\,(u_{t-1}^+)^2 + \frac{0.1417}{2(0.2137)^2}\,(u_{t-1}^-)^2
\end{aligned}
$$

Parameter table:

| Parameter | Estimate | Std. Error |
|---|---:|---:|
| $c$ | 0.0343 | 0.0043 |
| $\rho_1$ | 0.4235 | 0.0424 |
| $\phi_1$ | 0.5442 | 0.0551 |
| $p_0$ | 0.8825 | 0.4258 |
| $n_0$ | 0.0174 | 0.0156 |
| $\rho$ | 0.6872 | 0.0689 |
| $\phi^+$ | 0.2952 | 0.0157 |
| $\phi^-$ | 0.1417 | 0.0767 |
| $\sigma_p$ | 0.0779 | 0.0200 |
| $\sigma_n$ | 0.2137 | 0.0445 |
