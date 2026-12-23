```{raw:typst}
#set page(margin: auto)
```

# Symmetric BEGE Best Model Summary (Monthly)

Generated: `2026-12-21T19:16:47`
Total estimations: `2800`
Converged estimations: `2800`
Eligible estimations for best-model selection: `2800`

This report shows only the single likelihood-best admissible estimate. Standard errors are computed at the reporting stage and reported in the parameter table.

CSV outputs:

- [all estimations](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Symmetric_BEGE/results_monthly/all_estimations.csv)
- [best model with SE](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Symmetric_BEGE/results_monthly/best_loglik_with_se.csv)
- [selection diagnostics](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Symmetric_BEGE/results_monthly/selection_diagnostics.csv)
- [path quantiles](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Symmetric_BEGE/results_monthly/path_quantile_diagnostics.csv)
- [zero cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Symmetric_BEGE/results_monthly/by_mean/zero.csv)
- [constant cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Symmetric_BEGE/results_monthly/by_mean/constant.csv)
- [ARX(1,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Symmetric_BEGE/results_monthly/by_mean/ARX_1_0.csv)
- [ARX(1,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Symmetric_BEGE/results_monthly/by_mean/ARX_1_1.csv)
- [ARX(2,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Symmetric_BEGE/results_monthly/by_mean/ARX_2_0.csv)
- [ARX(2,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Symmetric_BEGE/results_monthly/by_mean/ARX_2_1.csv)
- [ARX(2,2) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Symmetric_BEGE/results_monthly/by_mean/ARX_2_2.csv)

## Selected Best Model

Best admissible estimate ranked by corrected log likelihood.

| Mean | Seed | Draw | LogLik | AIC | BIC | N | Sample |
|---|---:|---:|---:|---:|---:|---:|---|
| ARX(2,2) | 5 | 23 | 105.3861 | -186.7722 | -132.2971 | 692 | 1969M2--2026M9 |

Empirical path quantiles:

| Series | 5% | Median | 95% |
|---|---:|---:|---:|
| $p_t$ | 3.1017 | 4.5078 | 13.9995 |
| $n_t$ | 0.1013 | 0.2853 | 1.5458 |
| $\sigma_t^2$ | 0.0240 | 0.0415 | 0.1594 |
| $\kappa_{3,t}$ | -0.0176 | -0.0014 | 0.0010 |
| $\kappa_{4,t}$ | 0.0021 | 0.0048 | 0.0236 |

Mean process:

$$
\pi_{t+1} = 0.0365 + 0.4415\,\pi_t - 0.0520\,\pi_{t-1} + 0.3644\,SPF_t + 0.2078\,SPF_{t-1} + u_{t+1}
$$

BEGE volatility process:

$$
\begin{aligned}
u_t &= 0.0788\,\omega_{p,t} - 0.2164\,\omega_{n,t},\\
\omega_{p,t} &\sim \tilde{\Gamma}(p_t,1),\qquad \omega_{n,t}\sim \tilde{\Gamma}(n_t,1).
\end{aligned}
$$

$$
\begin{aligned}
p_t &= 0.8415 + 0.6951\,p_{t-1} + \frac{0.2933}{2(0.0788)^2}\,(u_{t-1}^+)^2 + \frac{0.1304}{2(0.0788)^2}\,(u_{t-1}^-)^2,\\
n_t &= 0.0171 + 0.6951\,n_{t-1} + \frac{0.2933}{2(0.2164)^2}\,(u_{t-1}^+)^2 + \frac{0.1304}{2(0.2164)^2}\,(u_{t-1}^-)^2
\end{aligned}
$$

Parameter table:

| Parameter | Estimate | Std. Error |
|---|---:|---:|
| $c$ | 0.0365 | 0.0159 |
| $\rho_1$ | 0.4415 | 0.0395 |
| $\rho_2$ | -0.0520 | 0.0392 |
| $\phi_1$ | 0.3644 | 0.3082 |
| $\phi_2$ | 0.2078 | 0.3077 |
| $p_0$ | 0.8415 | 0.2173 |
| $n_0$ | 0.0171 | 0.0135 |
| $\rho$ | 0.6951 | 0.0670 |
| $\phi^+$ | 0.2933 | 0.0700 |
| $\phi^-$ | 0.1304 | 0.0726 |
| $\sigma_p$ | 0.0788 | 0.0135 |
| $\sigma_n$ | 0.2164 | 0.0428 |
