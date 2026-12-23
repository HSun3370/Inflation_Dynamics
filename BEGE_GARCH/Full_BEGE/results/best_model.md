```{raw:typst}
#set page(margin: auto)
```

# Full BEGE Best Model Summary

Generated: `2026-12-21T19:16:45`
Total estimations: `2800`
Converged estimations: `2800`
Eligible estimations for best-model selection: `2800`

This report shows only the single likelihood-best admissible estimate. Standard errors are computed at the reporting stage and reported in the parameter table.

CSV outputs:

- [all estimations](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Full_BEGE/results/all_estimations.csv)
- [best model with SE](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Full_BEGE/results/best_loglik_with_se.csv)
- [selection diagnostics](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Full_BEGE/results/selection_diagnostics.csv)
- [path quantiles](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Full_BEGE/results/path_quantile_diagnostics.csv)
- [zero cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Full_BEGE/results/by_mean/zero.csv)
- [constant cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Full_BEGE/results/by_mean/constant.csv)
- [ARX(1,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Full_BEGE/results/by_mean/ARX_1_0.csv)
- [ARX(1,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Full_BEGE/results/by_mean/ARX_1_1.csv)
- [ARX(2,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Full_BEGE/results/by_mean/ARX_2_0.csv)
- [ARX(2,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Full_BEGE/results/by_mean/ARX_2_1.csv)
- [ARX(2,2) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Full_BEGE/results/by_mean/ARX_2_2.csv)

## Selected Best Model

Best admissible estimate ranked by corrected log likelihood.

| Mean | Seed | Draw | LogLik | AIC | BIC | N | Sample |
|---|---:|---:|---:|---:|---:|---:|---|
| ARX(2,2) | 3 | 36 | -168.9796 | 367.9592 | 419.5304 | 230 | 1969Q2--2026Q3 |

Empirical path quantiles:

| Series | 5% | Median | 95% |
|---|---:|---:|---:|
| $p_t$ | 0.9994 | 1.2205 | 2.5973 |
| $n_t$ | 0.0501 | 0.3256 | 5.2654 |
| $\sigma_t^2$ | 0.1481 | 0.2579 | 1.2915 |
| $\kappa_{3,t}$ | -0.8534 | 0.0663 | 0.1667 |
| $\kappa_{4,t}$ | 0.1213 | 0.2302 | 1.3987 |

Mean process:

$$
\pi_{t+1} = 0.2178 + 0.0438\,\pi_t + 0.1099\,\pi_{t-1} + 0.3737\,SPF_t + 0.3329\,SPF_{t-1} + u_{t+1}
$$

BEGE volatility process:

$$
\begin{aligned}
u_t &= 0.3590\,\omega_{p,t} - 0.4486\,\omega_{n,t},\\
\omega_{p,t} &\sim \tilde{\Gamma}(p_t,1),\qquad \omega_{n,t}\sim \tilde{\Gamma}(n_t,1).
\end{aligned}
$$

$$
\begin{aligned}
p_t &= 0.0463 + 0.9407\,p_{t-1} + \frac{0.0033}{2(0.3590)^2}\,(u_{t-1}^+)^2 + \frac{0.0437}{2(0.3590)^2}\,(u_{t-1}^-)^2,\\
n_t &= 0.0134 + 0.3767\,n_{t-1} + \frac{1.0190}{2(0.4486)^2}\,(u_{t-1}^+)^2 + \frac{0.2204}{2(0.4486)^2}\,(u_{t-1}^-)^2
\end{aligned}
$$

Parameter table:

| Parameter | Estimate | Std. Error |
|---|---:|---:|
| $c$ | 0.2178 | 0.0472 |
| $\rho_1$ | 0.0438 | 0.0599 |
| $\rho_2$ | 0.1099 | 0.0630 |
| $\phi_1$ | 0.3737 | 0.1572 |
| $\phi_2$ | 0.3329 | 0.1482 |
| $p_0$ | 0.0463 | 0.0307 |
| $n_0$ | 0.0134 | 0.0348 |
| $\rho_p$ | 0.9407 | 0.0257 |
| $\rho_n$ | 0.3767 | 0.1075 |
| $\phi_p^+$ | 0.0033 | 0.0136 |
| $\phi_p^-$ | 0.0437 | 0.0249 |
| $\phi_n^+$ | 1.0190 | 0.1762 |
| $\phi_n^-$ | 0.2204 | 0.1009 |
| $\sigma_p$ | 0.3590 | 0.0543 |
| $\sigma_n$ | 0.4486 | 0.0745 |
