```{raw:typst}
#set page(margin: auto)
```

# Symmetric-p/full-n BEGE Best Model Summary (Monthly)

Generated: `2026-12-21T19:16:48`
Total estimations: `2800`
Converged estimations: `2800`
Eligible estimations for best-model selection: `2800`

This report shows the single likelihood-best admissible estimate among SPF forecast, ARX(1,1), ARX(2,1), ARX(2,2). The CSV files retain the complete research search. Standard errors are computed at the reporting stage and reported in the parameter table.

CSV outputs:

- [all estimations](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/SymmetricP_BEGE/results_monthly/all_estimations.csv)
- [best model with SE](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/SymmetricP_BEGE/results_monthly/best_loglik_with_se.csv)
- [selection diagnostics](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/SymmetricP_BEGE/results_monthly/selection_diagnostics.csv)
- [path quantiles](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/SymmetricP_BEGE/results_monthly/path_quantile_diagnostics.csv)
- [zero cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/SymmetricP_BEGE/results_monthly/by_mean/zero.csv)
- [constant cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/SymmetricP_BEGE/results_monthly/by_mean/constant.csv)
- [ARX(1,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/SymmetricP_BEGE/results_monthly/by_mean/ARX_1_0.csv)
- [ARX(1,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/SymmetricP_BEGE/results_monthly/by_mean/ARX_1_1.csv)
- [ARX(2,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/SymmetricP_BEGE/results_monthly/by_mean/ARX_2_0.csv)
- [ARX(2,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/SymmetricP_BEGE/results_monthly/by_mean/ARX_2_1.csv)
- [ARX(2,2) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/SymmetricP_BEGE/results_monthly/by_mean/ARX_2_2.csv)

## Selected Best Model

Best admissible estimate ranked by corrected log likelihood.

| Mean | Seed | Draw | LogLik | AIC | BIC | N | Sample |
|---|---:|---:|---:|---:|---:|---:|---|
| ARX(2,2) | 1 | 38 | 106.0187 | -184.0374 | -120.4832 | 692 | 1969M2--2026M9 |

Empirical path quantiles:

| Series | 5% | Median | 95% |
|---|---:|---:|---:|
| $p_t$ | 2.5022 | 2.9209 | 4.9829 |
| $n_t$ | 0.1270 | 0.5750 | 3.9013 |
| $\sigma_t^2$ | 0.0253 | 0.0408 | 0.1494 |
| $\kappa_{3,t}$ | -0.0285 | -0.0004 | 0.0030 |
| $\kappa_{4,t}$ | 0.0017 | 0.0039 | 0.0196 |

Mean process:

$$
\pi_{t+1} = 0.0362 + 0.4314\,\pi_t - 0.0526\,\pi_{t-1} + 0.2317\,SPF_t + 0.3562\,SPF_{t-1} + u_{t+1}
$$

BEGE volatility process:

$$
\begin{aligned}
u_t &= 0.0925\,\omega_{p,t} - 0.1653\,\omega_{n,t},\\
\omega_{p,t} &\sim \tilde{\Gamma}(p_t,1),\qquad \omega_{n,t}\sim \tilde{\Gamma}(n_t,1).
\end{aligned}
$$

$$
\begin{aligned}
p_t &= 0.2792 + 0.8805\,p_{t-1} + \frac{0.0295}{2(0.0925)^2}\,u_{t-1}^2,\\
n_t &= 0.0112 + 0.6508\,n_{t-1} + \frac{0.4849}{2(0.1653)^2}\,(u_{t-1}^+)^2 + \frac{0.2107}{2(0.1653)^2}\,(u_{t-1}^-)^2
\end{aligned}
$$

Parameter table:

| Parameter | Estimate | Std. Error |
|---|---:|---:|
| $c$ | 0.0362 | 0.0169 |
| $\rho_1$ | 0.4314 | 0.0416 |
| $\rho_2$ | -0.0526 | 0.0392 |
| $\phi_1$ | 0.2317 | 0.2672 |
| $\phi_2$ | 0.3562 | 0.2648 |
| $p_0$ | 0.2792 | 0.1991 |
| $n_0$ | 0.0112 | 0.0205 |
| $\rho_p$ | 0.8805 | 0.0794 |
| $\rho_n$ | 0.6508 | 0.0813 |
| $\phi_p$ | 0.0295 | 0.0312 |
| $\phi_n^+$ | 0.4849 | 0.0852 |
| $\phi_n^-$ | 0.2107 | 0.1091 |
| $\sigma_p$ | 0.0925 | 0.0149 |
| $\sigma_n$ | 0.1653 | 0.0284 |
