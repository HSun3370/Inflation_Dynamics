```{raw:typst}
#set page(margin: auto)
```

# Constant BEGE Best Model Summary

Generated: `2026-12-21T19:16:39`
Total estimations: `2800`
Successful estimations: `2800`
Eligible estimations for best-model selection: `2800`

This report shows only the single likelihood-best admissible estimate across mean processes. Standard errors are computed at the reporting stage and reported in the parameter table.

CSV outputs:

- [all estimations](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Constant_BEGE/results/all_estimations.csv)
- [best model with SE](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Constant_BEGE/results/best_loglik_with_se.csv)
- [selection diagnostics](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Constant_BEGE/results/selection_diagnostics.csv)
- [path quantiles](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Constant_BEGE/results/path_quantile_diagnostics.csv)
- [zero cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Constant_BEGE/results/by_mean/zero.csv)
- [constant cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Constant_BEGE/results/by_mean/constant.csv)
- [ARX(1,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Constant_BEGE/results/by_mean/ARX_1_0.csv)
- [ARX(1,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Constant_BEGE/results/by_mean/ARX_1_1.csv)
- [ARX(2,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Constant_BEGE/results/by_mean/ARX_2_0.csv)
- [ARX(2,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Constant_BEGE/results/by_mean/ARX_2_1.csv)
- [ARX(2,2) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Constant_BEGE/results/by_mean/ARX_2_2.csv)
- [Constant BEGE shape summary](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Constant_BEGE/results/constant_bege_initial_shapes_by_mean.csv)

## Selected Best Model

Best admissible estimate ranked by log likelihood across mean processes.

| Mean | Seed | Draw | LogLik | AIC | BIC | N | Sample |
|---|---:|---:|---:|---:|---:|---:|---|
| ARX(2,2) | 7 | 21 | -188.2489 | 394.4978 | 425.4405 | 230 | 1969Q2--2026Q3 |

Empirical path quantiles:

| Series | 5% | Median | 95% |
|---|---:|---:|---:|
| $p_t$ | 2.9686 | 2.9686 | 2.9686 |
| $n_t$ | 0.2218 | 0.2218 | 0.2218 |
| $\sigma_t^2$ | 0.3860 | 0.3860 | 0.3860 |
| $\kappa_{3,t}$ | -0.2714 | -0.2714 | -0.2714 |
| $\kappa_{4,t}$ | 1.1094 | 1.1094 | 1.1094 |

Mean process:

$$
\pi_{t+1} = -0.0196 + 0.2762\,\pi_t + 0.1961\,\pi_{t-1} + 0.5338\,SPF_t + 0.1173\,SPF_{t-1} + u_{t+1}
$$

BEGE volatility process:

$$
\begin{aligned}
u_t &= 0.2532\,\omega_{p,t} - 0.9394\,\omega_{n,t},\\
\omega_{p,t} &\sim \tilde{\Gamma}(\bar{p},1),\qquad \omega_{n,t}\sim \tilde{\Gamma}(\bar{n},1),\\
\bar{p} &= 2.9686,\qquad \bar{n} = 0.2218,\\
\operatorname{Var}_t(u_t) &= (0.2532)^2\,2.9686 + (0.9394)^2\,0.2218.
\end{aligned}
$$

Parameter table:

| Parameter | Estimate | Std. Error |
|---|---:|---:|
| $c$ | -0.0196 | 0.1140 |
| $\rho_1$ | 0.2762 | 0.0730 |
| $\rho_2$ | 0.1961 | 0.0873 |
| $\phi_1$ | 0.5338 | 0.2889 |
| $\phi_2$ | 0.1173 | 0.3186 |
| $\bar{p}$ | 2.9686 | 0.7406 |
| $\bar{n}$ | 0.2218 | 0.1443 |
| $\sigma_p$ | 0.2532 | 0.0456 |
| $\sigma_n$ | 0.9394 | 0.4504 |
