```{raw:typst}
#set page(margin: auto)
```

# Constant-p Full BEGE Best Model Summary

Generated: `2026-12-21T19:16:43`
Total estimations: `2800`
Converged estimations: `2800`
Eligible estimations for best-model selection: `2800`

This report shows only the single likelihood-best admissible estimate. Standard errors are computed at the reporting stage and reported in the parameter table.

CSV outputs:

- [all estimations](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantP_BEGE/results/all_estimations.csv)
- [best model with SE](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantP_BEGE/results/best_loglik_with_se.csv)
- [selection diagnostics](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantP_BEGE/results/selection_diagnostics.csv)
- [path quantiles](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantP_BEGE/results/path_quantile_diagnostics.csv)
- [zero cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantP_BEGE/results/by_mean/zero.csv)
- [constant cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantP_BEGE/results/by_mean/constant.csv)
- [ARX(1,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantP_BEGE/results/by_mean/ARX_1_0.csv)
- [ARX(1,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantP_BEGE/results/by_mean/ARX_1_1.csv)
- [ARX(2,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantP_BEGE/results/by_mean/ARX_2_0.csv)
- [ARX(2,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantP_BEGE/results/by_mean/ARX_2_1.csv)
- [ARX(2,2) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantP_BEGE/results/by_mean/ARX_2_2.csv)

## Selected Best Model

Best admissible estimate ranked by corrected log likelihood.

| Mean | Seed | Draw | LogLik | AIC | BIC | N | Sample |
|---|---:|---:|---:|---:|---:|---:|---|
| ARX(2,2) | 6 | 32 | -172.9487 | 369.8974 | 411.1543 | 230 | 1969Q2--2026Q3 |

Empirical path quantiles:

| Series | 5% | Median | 95% |
|---|---:|---:|---:|
| $p_t$ | 2.6993 | 2.6993 | 2.6993 |
| $n_t$ | 0.0594 | 0.3695 | 4.5408 |
| $\sigma_t^2$ | 0.1585 | 0.2171 | 1.0054 |
| $\kappa_{3,t}$ | -0.6773 | 0.0081 | 0.0590 |
| $\kappa_{4,t}$ | 0.0609 | 0.1274 | 1.0212 |

Mean process:

$$
\pi_{t+1} = 0.1376 + 0.1596\,\pi_t + 0.0970\,\pi_{t-1} + 0.6439\,SPF_t + 0.0438\,SPF_{t-1} + u_{t+1}
$$

BEGE volatility process:

$$
\begin{aligned}
u_t &= 0.2336\,\omega_{p,t} - 0.4347\,\omega_{n,t},\\
\omega_{p,t} &\sim \tilde{\Gamma}(p_t,1),\qquad \omega_{n,t}\sim \tilde{\Gamma}(n_t,1).
\end{aligned}
$$

$$
\begin{aligned}
p_t &= 2.6993,\\
n_t &= 0.0166 + 0.4087\,n_{t-1} + \frac{0.9863}{2(0.4347)^2}\,(u_{t-1}^+)^2 + \frac{0.1808}{2(0.4347)^2}\,(u_{t-1}^-)^2
\end{aligned}
$$

Parameter table:

| Parameter | Estimate | Std. Error |
|---|---:|---:|
| $c$ | 0.1376 | 0.0656 |
| $\rho_1$ | 0.1596 | 0.0859 |
| $\rho_2$ | 0.0970 | 0.0797 |
| $\phi_1$ | 0.6439 | 0.2212 |
| $\phi_2$ | 0.0438 | 0.2014 |
| $p_0$ | 2.6993 | 0.8942 |
| $n_0$ | 0.0166 | 0.0758 |
| $\rho_n$ | 0.4087 | 0.1017 |
| $\phi_n^+$ | 0.9863 | 0.1247 |
| $\phi_n^-$ | 0.1808 | 0.1824 |
| $\sigma_p$ | 0.2336 | 0.0562 |
| $\sigma_n$ | 0.4347 | 0.1241 |
