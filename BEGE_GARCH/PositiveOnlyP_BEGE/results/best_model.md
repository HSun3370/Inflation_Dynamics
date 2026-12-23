```{raw:typst}
#set page(margin: auto)
```

# Positive-only-p/full-n BEGE Best Model Summary

Generated: `2026-12-21T19:16:46`
Total estimations: `2800`
Converged estimations: `2800`
Eligible estimations for best-model selection: `2800`

This report shows the single likelihood-best admissible estimate among SPF forecast, ARX(1,1), ARX(2,1), ARX(2,2). The CSV files retain the complete research search. Standard errors are computed at the reporting stage and reported in the parameter table.

CSV outputs:

- [all estimations](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/PositiveOnlyP_BEGE/results/all_estimations.csv)
- [best model with SE](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/PositiveOnlyP_BEGE/results/best_loglik_with_se.csv)
- [selection diagnostics](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/PositiveOnlyP_BEGE/results/selection_diagnostics.csv)
- [path quantiles](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/PositiveOnlyP_BEGE/results/path_quantile_diagnostics.csv)
- [zero cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/PositiveOnlyP_BEGE/results/by_mean/zero.csv)
- [constant cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/PositiveOnlyP_BEGE/results/by_mean/constant.csv)
- [ARX(1,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/PositiveOnlyP_BEGE/results/by_mean/ARX_1_0.csv)
- [ARX(1,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/PositiveOnlyP_BEGE/results/by_mean/ARX_1_1.csv)
- [ARX(2,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/PositiveOnlyP_BEGE/results/by_mean/ARX_2_0.csv)
- [ARX(2,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/PositiveOnlyP_BEGE/results/by_mean/ARX_2_1.csv)
- [ARX(2,2) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/PositiveOnlyP_BEGE/results/by_mean/ARX_2_2.csv)

## Selected Best Model

Best admissible estimate ranked by corrected log likelihood.

| Mean | Seed | Draw | LogLik | AIC | BIC | N | Sample |
|---|---:|---:|---:|---:|---:|---:|---|
| ARX(2,1) | 10 | 10 | -171.3325 | 368.6650 | 413.3600 | 230 | 1969Q2--2026Q3 |

Empirical path quantiles:

| Series | 5% | Median | 95% |
|---|---:|---:|---:|
| $p_t$ | 0.7538 | 0.9521 | 1.5490 |
| $n_t$ | 0.2466 | 0.5101 | 5.0227 |
| $\sigma_t^2$ | 0.1847 | 0.2734 | 1.2780 |
| $\kappa_{3,t}$ | -0.7777 | 0.0241 | 0.0962 |
| $\kappa_{4,t}$ | 0.1950 | 0.2933 | 1.5507 |

Mean process:

$$
\pi_{t+1} = 0.2032 + 0.0556\,\pi_t + 0.0440\,\pi_{t-1} + 0.7620\,SPF_t + u_{t+1}
$$

BEGE volatility process:

$$
\begin{aligned}
u_t &= 0.4023\,\omega_{p,t} - 0.4575\,\omega_{n,t},\\
\omega_{p,t} &\sim \tilde{\Gamma}(p_t,1),\qquad \omega_{n,t}\sim \tilde{\Gamma}(n_t,1).
\end{aligned}
$$

$$
\begin{aligned}
p_t &= 0.0199 + 0.9668\,p_{t-1} + \frac{0.0212}{2(0.4023)^2}\,(u_{t-1}^+)^2,\\
n_t &= 0.1499 + 0.3375\,n_{t-1} + \frac{1.0049}{2(0.4575)^2}\,(u_{t-1}^+)^2 + \frac{0.2299}{2(0.4575)^2}\,(u_{t-1}^-)^2
\end{aligned}
$$

Parameter table:

| Parameter | Estimate | Std. Error |
|---|---:|---:|
| $c$ | 0.2032 | 0.0974 |
| $\rho_1$ | 0.0556 | 0.5242 |
| $\rho_2$ | 0.0440 | 0.1863 |
| $\phi_1$ | 0.7620 | 0.5028 |
| $p_0$ | 0.0199 | 0.0001 |
| $n_0$ | 0.1499 | 0.2042 |
| $\rho_p$ | 0.9668 | 0.0004 |
| $\rho_n$ | 0.3375 | 0.0891 |
| $\phi_p^+$ | 0.0212 | 0.0451 |
| $\phi_n^+$ | 1.0049 | 0.8216 |
| $\phi_n^-$ | 0.2299 | 0.5942 |
| $\sigma_p$ | 0.4023 | 0.1840 |
| $\sigma_n$ | 0.4575 | 0.1999 |
