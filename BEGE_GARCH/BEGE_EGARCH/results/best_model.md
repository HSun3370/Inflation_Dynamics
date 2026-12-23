```{raw:typst}
#set page(margin: auto)
```

# BEGE-EGARCH Best Model Summary

Generated: `2026-12-21T19:16:47`
Total estimations: `2800`
Converged estimations: `2800`
Eligible estimations for best-model selection: `2800`

This report shows only the single likelihood-best admissible estimate. Standard errors are computed at the reporting stage and reported in the parameter table.

CSV outputs:

- [all estimations](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BEGE_EGARCH/results/all_estimations.csv)
- [best model with SE](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BEGE_EGARCH/results/best_loglik_with_se.csv)
- [selection diagnostics](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BEGE_EGARCH/results/selection_diagnostics.csv)
- [path quantiles](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BEGE_EGARCH/results/path_quantile_diagnostics.csv)
- [zero cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BEGE_EGARCH/results/by_mean/zero.csv)
- [constant cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BEGE_EGARCH/results/by_mean/constant.csv)
- [ARX(1,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BEGE_EGARCH/results/by_mean/ARX_1_0.csv)
- [ARX(1,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BEGE_EGARCH/results/by_mean/ARX_1_1.csv)
- [ARX(2,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BEGE_EGARCH/results/by_mean/ARX_2_0.csv)
- [ARX(2,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BEGE_EGARCH/results/by_mean/ARX_2_1.csv)
- [ARX(2,2) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BEGE_EGARCH/results/by_mean/ARX_2_2.csv)

## Selected Best Model

Best admissible estimate ranked by corrected log likelihood.

| Mean | Seed | Draw | LogLik | AIC | BIC | N | Sample |
|---|---:|---:|---:|---:|---:|---:|---|
| ARX(1,1) | 9 | 37 | -167.9694 | 361.9389 | 406.6339 | 230 | 1969Q2--2026Q3 |

Empirical path quantiles:

| Series | 5% | Median | 95% |
|---|---:|---:|---:|
| $p_t$ | 0.3502 | 1.1570 | 5.8285 |
| $n_t$ | 0.3101 | 0.4900 | 1.4144 |
| $\sigma_t^2$ | 0.1956 | 0.3090 | 1.0698 |
| $\kappa_{3,t}$ | -0.2787 | -0.0419 | 0.1310 |
| $\kappa_{4,t}$ | 0.2605 | 0.3992 | 1.1577 |

Mean process:

$$
\pi_{t+1} = 0.1249 + 0.1821\,\pi_t + 0.7818\,SPF_t + u_{t+1}
$$

BEGE volatility process:

$$
\begin{aligned}
u_t &= 0.3558\,\omega_{p,t} - 0.5549\,\omega_{n,t},\\
\omega_{p,t} &\sim \tilde{\Gamma}(p_t,1),\qquad \omega_{n,t}\sim \tilde{\Gamma}(n_t,1).
\end{aligned}
$$

$$
\begin{aligned}
\ln p_t &= 0.0419 + 0.7876\,\ln p_{t-1} + 0.0012\,\left(|z_{t-1}| - \sqrt{2/\pi}\right) + 0.4318\,z_{t-1},\\
\ln n_t &= -0.2390 + 0.5145\,\ln n_{t-1} + 0.5740\,\left(|z_{t-1}| - \sqrt{2/\pi}\right) + 0.1167\,z_{t-1},\\
z_t &= u_t/\sigma_t,\qquad \sigma_t^2 = (0.3558)^2\,p_t + (0.5549)^2\,n_t
\end{aligned}
$$

Parameter table:

| Parameter | Estimate | Std. Error |
|---|---:|---:|
| $c$ | 0.1249 | 0.0185 |
| $\rho_1$ | 0.1821 | 0.0617 |
| $\phi_1$ | 0.7818 | 0.0657 |
| $\omega_p$ | 0.0419 | 0.0575 |
| $\omega_n$ | -0.2390 | 0.0940 |
| $\beta_p$ | 0.7876 | 0.0312 |
| $\beta_n$ | 0.5145 | 0.1351 |
| $\alpha_p$ | 0.0012 | 0.0892 |
| $\alpha_n$ | 0.5740 | 0.1284 |
| $\gamma_p$ | 0.4318 | 0.0627 |
| $\gamma_n$ | 0.1167 | 0.1026 |
| $\sigma_p$ | 0.3558 | 0.0554 |
| $\sigma_n$ | 0.5549 | 0.0664 |
