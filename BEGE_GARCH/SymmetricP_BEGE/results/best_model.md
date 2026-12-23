```{raw:typst}
#set page(margin: auto)
```

# Symmetric-p/full-n BEGE Best Model Summary

Generated: `2026-12-21T19:16:45`
Total estimations: `2800`
Converged estimations: `2800`
Eligible estimations for best-model selection: `2800`

This report shows the single likelihood-best admissible estimate among SPF forecast, ARX(1,1), ARX(2,1), ARX(2,2). The CSV files retain the complete research search. Standard errors are computed at the reporting stage and reported in the parameter table.

CSV outputs:

- [all estimations](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/SymmetricP_BEGE/results/all_estimations.csv)
- [best model with SE](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/SymmetricP_BEGE/results/best_loglik_with_se.csv)
- [selection diagnostics](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/SymmetricP_BEGE/results/selection_diagnostics.csv)
- [path quantiles](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/SymmetricP_BEGE/results/path_quantile_diagnostics.csv)
- [zero cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/SymmetricP_BEGE/results/by_mean/zero.csv)
- [constant cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/SymmetricP_BEGE/results/by_mean/constant.csv)
- [ARX(1,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/SymmetricP_BEGE/results/by_mean/ARX_1_0.csv)
- [ARX(1,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/SymmetricP_BEGE/results/by_mean/ARX_1_1.csv)
- [ARX(2,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/SymmetricP_BEGE/results/by_mean/ARX_2_0.csv)
- [ARX(2,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/SymmetricP_BEGE/results/by_mean/ARX_2_1.csv)
- [ARX(2,2) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/SymmetricP_BEGE/results/by_mean/ARX_2_2.csv)

## Selected Best Model

Best admissible estimate ranked by corrected log likelihood.

| Mean | Seed | Draw | LogLik | AIC | BIC | N | Sample |
|---|---:|---:|---:|---:|---:|---:|---|
| ARX(2,2) | 10 | 7 | -170.3123 | 368.6246 | 416.7577 | 230 | 1969Q2--2026Q3 |

Empirical path quantiles:

| Series | 5% | Median | 95% |
|---|---:|---:|---:|
| $p_t$ | 0.9484 | 1.4694 | 2.4121 |
| $n_t$ | 0.0352 | 0.3625 | 5.0471 |
| $\sigma_t^2$ | 0.1317 | 0.2565 | 1.1429 |
| $\kappa_{3,t}$ | -0.6292 | 0.0559 | 0.1334 |
| $\kappa_{4,t}$ | 0.0982 | 0.2062 | 1.1964 |

Mean process:

$$
\pi_{t+1} = 0.1350 + 0.0850\,\pi_t + 0.1390\,\pi_{t-1} + 0.3364\,SPF_t + 0.3954\,SPF_{t-1} + u_{t+1}
$$

BEGE volatility process:

$$
\begin{aligned}
u_t &= 0.3384\,\omega_{p,t} - 0.4310\,\omega_{n,t},\\
\omega_{p,t} &\sim \tilde{\Gamma}(p_t,1),\qquad \omega_{n,t}\sim \tilde{\Gamma}(n_t,1).
\end{aligned}
$$

$$
\begin{aligned}
p_t &= 0.0254 + 0.9579\,p_{t-1} + \frac{0.0231}{2(0.3384)^2}\,u_{t-1}^2,\\
n_t &= 0.0020 + 0.3433\,n_{t-1} + \frac{0.9464}{2(0.4310)^2}\,(u_{t-1}^+)^2 + \frac{0.3649}{2(0.4310)^2}\,(u_{t-1}^-)^2
\end{aligned}
$$

Parameter table:

| Parameter | Estimate | Std. Error |
|---|---:|---:|
| $c$ | 0.1350 | 0.0557 |
| $\rho_1$ | 0.0850 | 0.0634 |
| $\rho_2$ | 0.1390 | 0.0657 |
| $\phi_1$ | 0.3364 | 0.2614 |
| $\phi_2$ | 0.3954 | 0.2138 |
| $p_0$ | 0.0254 | 0.0123 |
| $n_0$ | 0.0020 | 0.0546 |
| $\rho_p$ | 0.9579 | 0.0098 |
| $\rho_n$ | 0.3433 | 0.1045 |
| $\phi_p$ | 0.0231 | 0.0011 |
| $\phi_n^+$ | 0.9464 | 0.2188 |
| $\phi_n^-$ | 0.3649 | 0.1548 |
| $\sigma_p$ | 0.3384 | 0.0430 |
| $\sigma_n$ | 0.4310 | 0.0879 |
