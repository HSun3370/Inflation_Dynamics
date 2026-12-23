```{raw:typst}
#set page(margin: auto)
```

# Inflation/Deflation BEGE-GJR Best Model Summary (Monthly)

Generated: `2026-12-21T19:16:47`
Total estimations: `2800`
Converged estimations: `2800`
Eligible estimations for best-model selection: `2800`

This report shows only the single likelihood-best admissible estimate. Standard errors are computed at the reporting stage and reported in the parameter table.

CSV outputs:

- [all estimations](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/InflationDeflation_BEGE/results_monthly/all_estimations.csv)
- [best model with SE](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/InflationDeflation_BEGE/results_monthly/best_loglik_with_se.csv)
- [selection diagnostics](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/InflationDeflation_BEGE/results_monthly/selection_diagnostics.csv)
- [path quantiles](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/InflationDeflation_BEGE/results_monthly/path_quantile_diagnostics.csv)
- [zero cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/InflationDeflation_BEGE/results_monthly/by_mean/zero.csv)
- [constant cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/InflationDeflation_BEGE/results_monthly/by_mean/constant.csv)
- [ARX(1,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/InflationDeflation_BEGE/results_monthly/by_mean/ARX_1_0.csv)
- [ARX(1,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/InflationDeflation_BEGE/results_monthly/by_mean/ARX_1_1.csv)
- [ARX(2,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/InflationDeflation_BEGE/results_monthly/by_mean/ARX_2_0.csv)
- [ARX(2,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/InflationDeflation_BEGE/results_monthly/by_mean/ARX_2_1.csv)
- [ARX(2,2) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/InflationDeflation_BEGE/results_monthly/by_mean/ARX_2_2.csv)

## Selected Best Model

Best admissible estimate ranked by corrected log likelihood.

| Mean | Seed | Draw | LogLik | AIC | BIC | N | Sample |
|---|---:|---:|---:|---:|---:|---:|---|
| ARX(2,2) | 7 | 20 | 101.9793 | -177.9586 | -118.9439 | 692 | 1969M2--2026M9 |

Empirical path quantiles:

| Series | 5% | Median | 95% |
|---|---:|---:|---:|
| $p_t$ | 3.6537 | 5.7021 | 20.8180 |
| $n_t$ | 0.1056 | 0.1472 | 0.7076 |
| $\sigma_t^2$ | 0.0275 | 0.0415 | 0.1410 |
| $\kappa_{3,t}$ | -0.0179 | -0.0019 | 0.0077 |
| $\kappa_{4,t}$ | 0.0041 | 0.0056 | 0.0240 |

Mean process:

$$
\pi_{t+1} = 0.0342 + 0.4737\,\pi_t - 0.0591\,\pi_{t-1} + 0.2712\,SPF_t + 0.2701\,SPF_{t-1} + u_{t+1}
$$

BEGE volatility process:

$$
\begin{aligned}
u_t &= 0.0703\,\omega_{p,t} - 0.2674\,\omega_{n,t},\\
\omega_{p,t} &\sim \tilde{\Gamma}(p_t,1),\qquad \omega_{n,t}\sim \tilde{\Gamma}(n_t,1).
\end{aligned}
$$

$$
\begin{aligned}
p_t &= 0.8273 + 0.7567\,p_{t-1} + \frac{0.3802}{2(0.0703)^2}\,(u_{t-1}^+)^2,\\
n_t &= 0.0510 + 0.5108\,n_{t-1} + \frac{0.3435}{2(0.2674)^2}\,(u_{t-1}^-)^2
\end{aligned}
$$

Parameter table:

| Parameter | Estimate | Std. Error |
|---|---:|---:|
| $c$ | 0.0342 | 0.0339 |
| $\rho_1$ | 0.4737 | 0.0627 |
| $\rho_2$ | -0.0591 | 0.0575 |
| $\phi_1$ | 0.2712 | 0.3976 |
| $\phi_2$ | 0.2701 | 0.3856 |
| $p_0$ | 0.8273 | 0.2733 |
| $n_0$ | 0.0510 | 0.0345 |
| $\rho_p$ | 0.7567 | 0.0430 |
| $\rho_n$ | 0.5108 | 0.1547 |
| $\phi_p^+$ | 0.3802 | 0.1346 |
| $\phi_n^-$ | 0.3435 | 0.1692 |
| $\sigma_p$ | 0.0703 | 0.0143 |
| $\sigma_n$ | 0.2674 | 0.0693 |
