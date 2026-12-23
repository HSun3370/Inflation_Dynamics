```{raw:typst}
#set page(margin: auto)
```

# BadGood BEGE Best Model Summary (Monthly)

Generated: `2026-12-21T19:16:47`
Total estimations: `2800`
Converged estimations: `2800`
Eligible estimations for best-model selection: `2800`

This report shows only the single likelihood-best admissible estimate. Standard errors are computed at the reporting stage and reported in the parameter table.

CSV outputs:

- [all estimations](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BadGood_BEGE/results_monthly/all_estimations.csv)
- [best model with SE](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BadGood_BEGE/results_monthly/best_loglik_with_se.csv)
- [selection diagnostics](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BadGood_BEGE/results_monthly/selection_diagnostics.csv)
- [path quantiles](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BadGood_BEGE/results_monthly/path_quantile_diagnostics.csv)
- [zero cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BadGood_BEGE/results_monthly/by_mean/zero.csv)
- [constant cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BadGood_BEGE/results_monthly/by_mean/constant.csv)
- [ARX(1,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BadGood_BEGE/results_monthly/by_mean/ARX_1_0.csv)
- [ARX(1,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BadGood_BEGE/results_monthly/by_mean/ARX_1_1.csv)
- [ARX(2,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BadGood_BEGE/results_monthly/by_mean/ARX_2_0.csv)
- [ARX(2,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BadGood_BEGE/results_monthly/by_mean/ARX_2_1.csv)
- [ARX(2,2) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BadGood_BEGE/results_monthly/by_mean/ARX_2_2.csv)

## Selected Best Model

Best admissible estimate ranked by corrected log likelihood.

| Mean | Seed | Draw | LogLik | AIC | BIC | N | Sample |
|---|---:|---:|---:|---:|---:|---:|---|
| ARX(2,2) | 7 | 27 | 103.7144 | -181.4288 | -122.4142 | 692 | 1969M2--2026M9 |

Empirical path quantiles:

| Series | 5% | Median | 95% |
|---|---:|---:|---:|
| $p_t$ | 2.5140 | 3.0143 | 5.6367 |
| $n_t$ | 0.1309 | 0.5249 | 3.5598 |
| $\sigma_t^2$ | 0.0252 | 0.0413 | 0.1525 |
| $\kappa_{3,t}$ | -0.0291 | -0.0007 | 0.0026 |
| $\kappa_{4,t}$ | 0.0018 | 0.0041 | 0.0212 |

Mean process:

$$
\pi_{t+1} = 0.0288 + 0.4466\,\pi_t - 0.0368\,\pi_{t-1} + 0.2760\,SPF_t + 0.2924\,SPF_{t-1} + u_{t+1}
$$

BEGE volatility process:

$$
\begin{aligned}
u_t &= 0.0916\,\omega_{p,t} - 0.1727\,\omega_{n,t},\\
\omega_{p,t} &\sim \tilde{\Gamma}(p_t,1),\qquad \omega_{n,t}\sim \tilde{\Gamma}(n_t,1).
\end{aligned}
$$

$$
\begin{aligned}
p_t &= 0.3655 + 0.8432\,p_{t-1} + \frac{0.0477}{2(0.0916)^2}\,u_{t-1}^2,\\
n_t &= 0.0139 + 0.6160\,n_{t-1} + \frac{0.3823}{2(0.1727)^2}\,u_{t-1}^2
\end{aligned}
$$

Parameter table:

| Parameter | Estimate | Std. Error |
|---|---:|---:|
| $c$ | 0.0288 | 0.0155 |
| $\rho_1$ | 0.4466 | 0.0413 |
| $\rho_2$ | -0.0368 | 0.0393 |
| $\phi_1$ | 0.2760 | 0.3070 |
| $\phi_2$ | 0.2924 | 0.3055 |
| $p_0$ | 0.3655 | 0.5305 |
| $n_0$ | 0.0139 | 0.0221 |
| $\rho_p$ | 0.8432 | 0.2151 |
| $\rho_n$ | 0.6160 | 0.0700 |
| $\phi_p$ | 0.0477 | 0.1001 |
| $\phi_n$ | 0.3823 | 0.0693 |
| $\sigma_p$ | 0.0916 | 0.0151 |
| $\sigma_n$ | 0.1727 | 0.0292 |
