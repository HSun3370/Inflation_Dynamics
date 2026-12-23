```{raw:typst}
#set page(margin: auto)
```

# Constant-n Full BEGE Best Model Summary

Generated: `2026-12-21T19:16:43`
Total estimations: `2800`
Converged estimations: `2800`
Eligible estimations for best-model selection: `2800`

This report shows only the single likelihood-best admissible estimate. Standard errors are computed at the reporting stage and reported in the parameter table.

CSV outputs:

- [all estimations](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantN_BEGE/results/all_estimations.csv)
- [best model with SE](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantN_BEGE/results/best_loglik_with_se.csv)
- [selection diagnostics](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantN_BEGE/results/selection_diagnostics.csv)
- [path quantiles](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantN_BEGE/results/path_quantile_diagnostics.csv)
- [zero cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantN_BEGE/results/by_mean/zero.csv)
- [constant cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantN_BEGE/results/by_mean/constant.csv)
- [ARX(1,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantN_BEGE/results/by_mean/ARX_1_0.csv)
- [ARX(1,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantN_BEGE/results/by_mean/ARX_1_1.csv)
- [ARX(2,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantN_BEGE/results/by_mean/ARX_2_0.csv)
- [ARX(2,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantN_BEGE/results/by_mean/ARX_2_1.csv)
- [ARX(2,2) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantN_BEGE/results/by_mean/ARX_2_2.csv)

## Selected Best Model

Best admissible estimate ranked by corrected log likelihood.

| Mean | Seed | Draw | LogLik | AIC | BIC | N | Sample |
|---|---:|---:|---:|---:|---:|---:|---|
| ARX(2,2) | 5 | 29 | -176.6741 | 377.3481 | 418.6051 | 230 | 1969Q2--2026Q3 |

Empirical path quantiles:

| Series | 5% | Median | 95% |
|---|---:|---:|---:|
| $p_t$ | 4.2492 | 6.0796 | 28.3329 |
| $n_t$ | 0.0828 | 0.0828 | 0.0828 |
| $\sigma_t^2$ | 0.2208 | 0.2714 | 0.8856 |
| $\kappa_{3,t}$ | -0.1926 | -0.1758 | 0.0283 |
| $\kappa_{4,t}$ | 0.7964 | 0.8048 | 0.9065 |

Mean process:

$$
\pi_{t+1} = 0.1763 + 0.2260\,\pi_t + 0.1086\,\pi_{t-1} + 0.5682\,SPF_t - 0.0460\,SPF_{t-1} + u_{t+1}
$$

BEGE volatility process:

$$
\begin{aligned}
u_t &= 0.1661\,\omega_{p,t} - 1.1183\,\omega_{n,t},\\
\omega_{p,t} &\sim \tilde{\Gamma}(p_t,1),\qquad \omega_{n,t}\sim \tilde{\Gamma}(n_t,1).
\end{aligned}
$$

$$
\begin{aligned}
p_t &= 1.9319 + 0.5276\,p_{t-1} + \frac{0.6605}{2(0.1661)^2}\,(u_{t-1}^+)^2 + \frac{0.0607}{2(0.1661)^2}\,(u_{t-1}^-)^2,\\
n_t &= 0.0828
\end{aligned}
$$

Parameter table:

| Parameter | Estimate | Std. Error |
|---|---:|---:|
| $c$ | 0.1763 | 0.0795 |
| $\rho_1$ | 0.2260 | 0.0743 |
| $\rho_2$ | 0.1086 | 0.0780 |
| $\phi_1$ | 0.5682 | 0.2843 |
| $\phi_2$ | -0.0460 | 0.2623 |
| $p_0$ | 1.9319 | 0.9022 |
| $n_0$ | 0.0828 | 0.0690 |
| $\rho_p$ | 0.5276 | 0.1469 |
| $\phi_p^+$ | 0.6605 | 0.2300 |
| $\phi_p^-$ | 0.0607 | 0.0748 |
| $\sigma_p$ | 0.1661 | 0.0564 |
| $\sigma_n$ | 1.1183 | 0.7443 |
