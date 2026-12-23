```{raw:typst}
#set page(margin: auto)
```

# Constant-n Full BEGE Best Model Summary (Monthly)

Generated: `2026-12-21T19:16:48`
Total estimations: `2800`
Converged estimations: `2800`
Eligible estimations for best-model selection: `2800`

This report shows only the single likelihood-best admissible estimate. Standard errors are computed at the reporting stage and reported in the parameter table.

CSV outputs:

- [all estimations](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantN_BEGE/results_monthly/all_estimations.csv)
- [best model with SE](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantN_BEGE/results_monthly/best_loglik_with_se.csv)
- [selection diagnostics](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantN_BEGE/results_monthly/selection_diagnostics.csv)
- [path quantiles](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantN_BEGE/results_monthly/path_quantile_diagnostics.csv)
- [zero cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantN_BEGE/results_monthly/by_mean/zero.csv)
- [constant cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantN_BEGE/results_monthly/by_mean/constant.csv)
- [ARX(1,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantN_BEGE/results_monthly/by_mean/ARX_1_0.csv)
- [ARX(1,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantN_BEGE/results_monthly/by_mean/ARX_1_1.csv)
- [ARX(2,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantN_BEGE/results_monthly/by_mean/ARX_2_0.csv)
- [ARX(2,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantN_BEGE/results_monthly/by_mean/ARX_2_1.csv)
- [ARX(2,2) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantN_BEGE/results_monthly/by_mean/ARX_2_2.csv)

## Selected Best Model

Best admissible estimate ranked by corrected log likelihood.

| Mean | Seed | Draw | LogLik | AIC | BIC | N | Sample |
|---|---:|---:|---:|---:|---:|---:|---|
| ARX(2,2) | 3 | 25 | 94.8143 | -165.6286 | -111.1536 | 692 | 1969M2--2026M9 |

Empirical path quantiles:

| Series | 5% | Median | 95% |
|---|---:|---:|---:|
| $p_t$ | 4.3646 | 7.0535 | 25.5320 |
| $n_t$ | 0.1155 | 0.1155 | 0.1155 |
| $\sigma_t^2$ | 0.0337 | 0.0451 | 0.1235 |
| $\kappa_{3,t}$ | -0.0086 | -0.0071 | 0.0031 |
| $\kappa_{4,t}$ | 0.0125 | 0.0128 | 0.0148 |

Mean process:

$$
\pi_{t+1} = 0.0234 + 0.4601\,\pi_t - 0.0576\,\pi_{t-1} + 0.3457\,SPF_t + 0.2439\,SPF_{t-1} + u_{t+1}
$$

BEGE volatility process:

$$
\begin{aligned}
u_t &= 0.0651\,\omega_{p,t} - 0.3629\,\omega_{n,t},\\
\omega_{p,t} &\sim \tilde{\Gamma}(p_t,1),\qquad \omega_{n,t}\sim \tilde{\Gamma}(n_t,1).
\end{aligned}
$$

$$
\begin{aligned}
p_t &= 1.0005 + 0.7363\,p_{t-1} + \frac{0.3473}{2(0.0651)^2}\,(u_{t-1}^+)^2 + \frac{0.0973}{2(0.0651)^2}\,(u_{t-1}^-)^2,\\
n_t &= 0.1155
\end{aligned}
$$

Parameter table:

| Parameter | Estimate | Std. Error |
|---|---:|---:|
| $c$ | 0.0234 | 0.0201 |
| $\rho_1$ | 0.4601 | 0.0424 |
| $\rho_2$ | -0.0576 | 0.0456 |
| $\phi_1$ | 0.3457 | 0.3497 |
| $\phi_2$ | 0.2439 | 0.3421 |
| $p_0$ | 1.0005 | 0.3619 |
| $n_0$ | 0.1155 | 0.0464 |
| $\rho_p$ | 0.7363 | 0.0537 |
| $\phi_p^+$ | 0.3473 | 0.0742 |
| $\phi_p^-$ | 0.0973 | 0.0711 |
| $\sigma_p$ | 0.0651 | 0.0129 |
| $\sigma_n$ | 0.3629 | 0.0900 |
