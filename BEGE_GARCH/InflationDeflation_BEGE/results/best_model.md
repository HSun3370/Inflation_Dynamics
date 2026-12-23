```{raw:typst}
#set page(margin: auto)
```

# Inflation/Deflation BEGE-GJR Best Model Summary

Generated: `2026-12-21T19:16:45`
Total estimations: `2800`
Converged estimations: `2800`
Eligible estimations for best-model selection: `2800`

This report shows only the single likelihood-best admissible estimate. Standard errors are computed at the reporting stage and reported in the parameter table.

CSV outputs:

- [all estimations](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/InflationDeflation_BEGE/results/all_estimations.csv)
- [best model with SE](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/InflationDeflation_BEGE/results/best_loglik_with_se.csv)
- [selection diagnostics](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/InflationDeflation_BEGE/results/selection_diagnostics.csv)
- [path quantiles](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/InflationDeflation_BEGE/results/path_quantile_diagnostics.csv)
- [zero cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/InflationDeflation_BEGE/results/by_mean/zero.csv)
- [constant cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/InflationDeflation_BEGE/results/by_mean/constant.csv)
- [ARX(1,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/InflationDeflation_BEGE/results/by_mean/ARX_1_0.csv)
- [ARX(1,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/InflationDeflation_BEGE/results/by_mean/ARX_1_1.csv)
- [ARX(2,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/InflationDeflation_BEGE/results/by_mean/ARX_2_0.csv)
- [ARX(2,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/InflationDeflation_BEGE/results/by_mean/ARX_2_1.csv)
- [ARX(2,2) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/InflationDeflation_BEGE/results/by_mean/ARX_2_2.csv)

## Selected Best Model

Best admissible estimate ranked by corrected log likelihood.

| Mean | Seed | Draw | LogLik | AIC | BIC | N | Sample |
|---|---:|---:|---:|---:|---:|---:|---|
| ARX(2,2) | 8 | 12 | -173.8199 | 373.6398 | 418.3349 | 230 | 1969Q2--2026Q3 |

Empirical path quantiles:

| Series | 5% | Median | 95% |
|---|---:|---:|---:|
| $p_t$ | 4.6751 | 7.0868 | 29.9268 |
| $n_t$ | 0.0537 | 0.0670 | 0.6236 |
| $\sigma_t^2$ | 0.1649 | 0.2524 | 0.9942 |
| $\kappa_{3,t}$ | -1.0400 | -0.0801 | 0.0885 |
| $\kappa_{4,t}$ | 0.3107 | 0.4021 | 3.3905 |

Mean process:

$$
\pi_{t+1} = 0.1425 + 0.2315\,\pi_t + 0.1690\,\pi_{t-1} + 0.4374\,SPF_t + 0.0541\,SPF_{t-1} + u_{t+1}
$$

BEGE volatility process:

$$
\begin{aligned}
u_t &= 0.1491\,\omega_{p,t} - 0.9723\,\omega_{n,t},\\
\omega_{p,t} &\sim \tilde{\Gamma}(p_t,1),\qquad \omega_{n,t}\sim \tilde{\Gamma}(n_t,1).
\end{aligned}
$$

$$
\begin{aligned}
p_t &= 1.7134 + 0.6243\,p_{t-1} + \frac{0.5267}{2(0.1491)^2}\,(u_{t-1}^+)^2,\\
n_t &= 0.0460 + 0.1449\,n_{t-1} + \frac{1.1658}{2(0.9723)^2}\,(u_{t-1}^-)^2
\end{aligned}
$$

Parameter table:

| Parameter | Estimate | Std. Error |
|---|---:|---:|
| $c$ | 0.1425 | 0.0783 |
| $\rho_1$ | 0.2315 | 0.0748 |
| $\rho_2$ | 0.1690 | 0.0892 |
| $\phi_1$ | 0.4374 | 0.3424 |
| $\phi_2$ | 0.0541 | 0.2910 |
| $p_0$ | 1.7134 | 0.9816 |
| $n_0$ | 0.0460 | 0.0474 |
| $\rho_p$ | 0.6243 | 0.1903 |
| $\rho_n$ | 0.1449 | 0.0606 |
| $\phi_p^+$ | 0.5267 | 0.2717 |
| $\phi_n^-$ | 1.1658 | 0.8235 |
| $\sigma_p$ | 0.1491 | 0.0469 |
| $\sigma_n$ | 0.9723 | 0.5996 |
