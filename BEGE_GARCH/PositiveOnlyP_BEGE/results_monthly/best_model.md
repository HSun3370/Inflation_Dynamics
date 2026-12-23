```{raw:typst}
#set page(margin: auto)
```

# Positive-only-p/full-n BEGE Best Model Summary (Monthly)

Generated: `2026-12-21T19:16:47`
Total estimations: `2800`
Converged estimations: `2800`
Eligible estimations for best-model selection: `2800`

This report shows the single likelihood-best admissible estimate among SPF forecast, ARX(1,1), ARX(2,1), ARX(2,2). The CSV files retain the complete research search. Standard errors are computed at the reporting stage and reported in the parameter table.

CSV outputs:

- [all estimations](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/PositiveOnlyP_BEGE/results_monthly/all_estimations.csv)
- [best model with SE](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/PositiveOnlyP_BEGE/results_monthly/best_loglik_with_se.csv)
- [selection diagnostics](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/PositiveOnlyP_BEGE/results_monthly/selection_diagnostics.csv)
- [path quantiles](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/PositiveOnlyP_BEGE/results_monthly/path_quantile_diagnostics.csv)
- [zero cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/PositiveOnlyP_BEGE/results_monthly/by_mean/zero.csv)
- [constant cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/PositiveOnlyP_BEGE/results_monthly/by_mean/constant.csv)
- [ARX(1,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/PositiveOnlyP_BEGE/results_monthly/by_mean/ARX_1_0.csv)
- [ARX(1,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/PositiveOnlyP_BEGE/results_monthly/by_mean/ARX_1_1.csv)
- [ARX(2,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/PositiveOnlyP_BEGE/results_monthly/by_mean/ARX_2_0.csv)
- [ARX(2,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/PositiveOnlyP_BEGE/results_monthly/by_mean/ARX_2_1.csv)
- [ARX(2,2) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/PositiveOnlyP_BEGE/results_monthly/by_mean/ARX_2_2.csv)

## Selected Best Model

Best admissible estimate ranked by corrected log likelihood.

| Mean | Seed | Draw | LogLik | AIC | BIC | N | Sample |
|---|---:|---:|---:|---:|---:|---:|---|
| ARX(2,2) | 4 | 10 | 108.0695 | -188.1390 | -124.5848 | 692 | 1969M2--2026M9 |

Empirical path quantiles:

| Series | 5% | Median | 95% |
|---|---:|---:|---:|
| $p_t$ | 2.5443 | 3.1027 | 6.4309 |
| $n_t$ | 0.1100 | 0.4951 | 3.2988 |
| $\sigma_t^2$ | 0.0246 | 0.0411 | 0.1602 |
| $\kappa_{3,t}$ | -0.0281 | -0.0008 | 0.0026 |
| $\kappa_{4,t}$ | 0.0017 | 0.0041 | 0.0214 |

Mean process:

$$
\pi_{t+1} = 0.0346 + 0.4371\,\pi_t - 0.0420\,\pi_{t-1} + 0.2375\,SPF_t + 0.3339\,SPF_{t-1} + u_{t+1}
$$

BEGE volatility process:

$$
\begin{aligned}
u_t &= 0.0894\,\omega_{p,t} - 0.1765\,\omega_{n,t},\\
\omega_{p,t} &\sim \tilde{\Gamma}(p_t,1),\qquad \omega_{n,t}\sim \tilde{\Gamma}(n_t,1).
\end{aligned}
$$

$$
\begin{aligned}
p_t &= 0.3428 + 0.8594\,p_{t-1} + \frac{0.0907}{2(0.0894)^2}\,(u_{t-1}^+)^2,\\
n_t &= 0.0102 + 0.6243\,n_{t-1} + \frac{0.4750}{2(0.1765)^2}\,(u_{t-1}^+)^2 + \frac{0.2735}{2(0.1765)^2}\,(u_{t-1}^-)^2
\end{aligned}
$$

Parameter table:

| Parameter | Estimate | Std. Error |
|---|---:|---:|
| $c$ | 0.0346 | 0.0150 |
| $\rho_1$ | 0.4371 | 0.0410 |
| $\rho_2$ | -0.0420 | 0.0388 |
| $\phi_1$ | 0.2375 | 0.2783 |
| $\phi_2$ | 0.3339 | 0.2759 |
| $p_0$ | 0.3428 | 0.2156 |
| $n_0$ | 0.0102 | 0.0195 |
| $\rho_p$ | 0.8594 | 0.0774 |
| $\rho_n$ | 0.6243 | 0.0875 |
| $\phi_p^+$ | 0.0907 | 0.0817 |
| $\phi_n^+$ | 0.4750 | 0.1019 |
| $\phi_n^-$ | 0.2735 | 0.1357 |
| $\sigma_p$ | 0.0894 | 0.0146 |
| $\sigma_n$ | 0.1765 | 0.0324 |
