```{raw:typst}
#set page(margin: auto)
```

# Constant-p Full BEGE Best Model Summary (Monthly)

Generated: `2026-12-21T19:16:48`
Total estimations: `2800`
Converged estimations: `2800`
Eligible estimations for best-model selection: `2800`

This report shows only the single likelihood-best admissible estimate. Standard errors are computed at the reporting stage and reported in the parameter table.

CSV outputs:

- [all estimations](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantP_BEGE/results_monthly/all_estimations.csv)
- [best model with SE](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantP_BEGE/results_monthly/best_loglik_with_se.csv)
- [selection diagnostics](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantP_BEGE/results_monthly/selection_diagnostics.csv)
- [path quantiles](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantP_BEGE/results_monthly/path_quantile_diagnostics.csv)
- [zero cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantP_BEGE/results_monthly/by_mean/zero.csv)
- [constant cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantP_BEGE/results_monthly/by_mean/constant.csv)
- [ARX(1,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantP_BEGE/results_monthly/by_mean/ARX_1_0.csv)
- [ARX(1,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantP_BEGE/results_monthly/by_mean/ARX_1_1.csv)
- [ARX(2,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantP_BEGE/results_monthly/by_mean/ARX_2_0.csv)
- [ARX(2,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantP_BEGE/results_monthly/by_mean/ARX_2_1.csv)
- [ARX(2,2) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/ConstantP_BEGE/results_monthly/by_mean/ARX_2_2.csv)

## Selected Best Model

Best admissible estimate ranked by corrected log likelihood.

| Mean | Seed | Draw | LogLik | AIC | BIC | N | Sample |
|---|---:|---:|---:|---:|---:|---:|---|
| ARX(2,2) | 9 | 2 | 104.2302 | -184.4604 | -129.9854 | 692 | 1969M2--2026M9 |

Empirical path quantiles:

| Series | 5% | Median | 95% |
|---|---:|---:|---:|
| $p_t$ | 2.3597 | 2.3597 | 2.3597 |
| $n_t$ | 0.1820 | 0.8046 | 5.5044 |
| $\sigma_t^2$ | 0.0278 | 0.0400 | 0.1323 |
| $\kappa_{3,t}$ | -0.0254 | 0.0005 | 0.0039 |
| $\kappa_{4,t}$ | 0.0019 | 0.0034 | 0.0142 |

Mean process:

$$
\pi_{t+1} = 0.0403 + 0.4289\,\pi_t - 0.0469\,\pi_{t-1} + 0.2443\,SPF_t + 0.3348\,SPF_{t-1} + u_{t+1}
$$

BEGE volatility process:

$$
\begin{aligned}
u_t &= 0.1013\,\omega_{p,t} - 0.1401\,\omega_{n,t},\\
\omega_{p,t} &\sim \tilde{\Gamma}(p_t,1),\qquad \omega_{n,t}\sim \tilde{\Gamma}(n_t,1).
\end{aligned}
$$

$$
\begin{aligned}
p_t &= 2.3597,\\
n_t &= 0.0116 + 0.6851\,n_{t-1} + \frac{0.4451}{2(0.1401)^2}\,(u_{t-1}^+)^2 + \frac{0.1822}{2(0.1401)^2}\,(u_{t-1}^-)^2
\end{aligned}
$$

Parameter table:

| Parameter | Estimate | Std. Error |
|---|---:|---:|
| $c$ | 0.0403 | 0.0182 |
| $\rho_1$ | 0.4289 | 0.0423 |
| $\rho_2$ | -0.0469 | 0.0392 |
| $\phi_1$ | 0.2443 | 0.3318 |
| $\phi_2$ | 0.3348 | 0.3375 |
| $p_0$ | 2.3597 | 0.3803 |
| $n_0$ | 0.0116 | 0.0275 |
| $\rho_n$ | 0.6851 | 0.0714 |
| $\phi_n^+$ | 0.4451 | 0.0830 |
| $\phi_n^-$ | 0.1822 | 0.0953 |
| $\sigma_p$ | 0.1013 | 0.0138 |
| $\sigma_n$ | 0.1401 | 0.0242 |
