```{raw:typst}
#set page(margin: auto)
```

# BadGood BEGE Best Model Summary

Generated: `2026-12-21T19:16:44`
Total estimations: `2800`
Converged estimations: `2800`
Eligible estimations for best-model selection: `2800`

This report shows only the single likelihood-best admissible estimate. Standard errors are computed at the reporting stage and reported in the parameter table.

CSV outputs:

- [all estimations](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BadGood_BEGE/results/all_estimations.csv)
- [best model with SE](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BadGood_BEGE/results/best_loglik_with_se.csv)
- [selection diagnostics](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BadGood_BEGE/results/selection_diagnostics.csv)
- [path quantiles](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BadGood_BEGE/results/path_quantile_diagnostics.csv)
- [zero cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BadGood_BEGE/results/by_mean/zero.csv)
- [constant cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BadGood_BEGE/results/by_mean/constant.csv)
- [ARX(1,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BadGood_BEGE/results/by_mean/ARX_1_0.csv)
- [ARX(1,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BadGood_BEGE/results/by_mean/ARX_1_1.csv)
- [ARX(2,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BadGood_BEGE/results/by_mean/ARX_2_0.csv)
- [ARX(2,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BadGood_BEGE/results/by_mean/ARX_2_1.csv)
- [ARX(2,2) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BadGood_BEGE/results/by_mean/ARX_2_2.csv)

## Selected Best Model

Best admissible estimate ranked by corrected log likelihood.

| Mean | Seed | Draw | LogLik | AIC | BIC | N | Sample |
|---|---:|---:|---:|---:|---:|---:|---|
| ARX(2,2) | 3 | 13 | -171.6758 | 369.3516 | 414.0466 | 230 | 1969Q2--2026Q3 |

Empirical path quantiles:

| Series | 5% | Median | 95% |
|---|---:|---:|---:|
| $p_t$ | 0.9672 | 1.4645 | 2.4873 |
| $n_t$ | 0.0434 | 0.3136 | 2.8471 |
| $\sigma_t^2$ | 0.1413 | 0.2646 | 0.8984 |
| $\kappa_{3,t}$ | -0.5487 | 0.0451 | 0.1253 |
| $\kappa_{4,t}$ | 0.1119 | 0.2456 | 1.1604 |

Mean process:

$$
\pi_{t+1} = 0.1301 + 0.1487\,\pi_t + 0.1778\,\pi_{t-1} + 0.3048\,SPF_t + 0.3250\,SPF_{t-1} + u_{t+1}
$$

BEGE volatility process:

$$
\begin{aligned}
u_t &= 0.3435\,\omega_{p,t} - 0.4941\,\omega_{n,t},\\
\omega_{p,t} &\sim \tilde{\Gamma}(p_t,1),\qquad \omega_{n,t}\sim \tilde{\Gamma}(n_t,1).
\end{aligned}
$$

$$
\begin{aligned}
p_t &= 0.0310 + 0.9535\,p_{t-1} + \frac{0.0248}{2(0.3435)^2}\,u_{t-1}^2,\\
n_t &= 0.0086 + 0.3128\,n_{t-1} + \frac{0.6823}{2(0.4941)^2}\,u_{t-1}^2
\end{aligned}
$$

Parameter table:

| Parameter | Estimate | Std. Error |
|---|---:|---:|
| $c$ | 0.1301 | 0.0526 |
| $\rho_1$ | 0.1487 | 0.0618 |
| $\rho_2$ | 0.1778 | 0.0628 |
| $\phi_1$ | 0.3048 | 0.2537 |
| $\phi_2$ | 0.3250 | 0.2251 |
| $p_0$ | 0.0310 | 0.0262 |
| $n_0$ | 0.0086 | 0.0453 |
| $\rho_p$ | 0.9535 | 0.0234 |
| $\rho_n$ | 0.3128 | 0.1288 |
| $\phi_p$ | 0.0248 | 0.0089 |
| $\phi_n$ | 0.6823 | 0.1244 |
| $\sigma_p$ | 0.3435 | 0.0459 |
| $\sigma_n$ | 0.4941 | 0.0568 |
