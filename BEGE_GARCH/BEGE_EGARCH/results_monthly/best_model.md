```{raw:typst}
#set page(margin: auto)
```

# BEGE-EGARCH Best Model Summary (Monthly)

Generated: `2026-12-21T19:16:51`
Total estimations: `2800`
Converged estimations: `2800`
Eligible estimations for best-model selection: `2800`

This report shows only the single likelihood-best admissible estimate. Standard errors are computed at the reporting stage and reported in the parameter table.

CSV outputs:

- [all estimations](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BEGE_EGARCH/results_monthly/all_estimations.csv)
- [best model with SE](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BEGE_EGARCH/results_monthly/best_loglik_with_se.csv)
- [selection diagnostics](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BEGE_EGARCH/results_monthly/selection_diagnostics.csv)
- [path quantiles](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BEGE_EGARCH/results_monthly/path_quantile_diagnostics.csv)
- [zero cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BEGE_EGARCH/results_monthly/by_mean/zero.csv)
- [constant cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BEGE_EGARCH/results_monthly/by_mean/constant.csv)
- [ARX(1,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BEGE_EGARCH/results_monthly/by_mean/ARX_1_0.csv)
- [ARX(1,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BEGE_EGARCH/results_monthly/by_mean/ARX_1_1.csv)
- [ARX(2,0) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BEGE_EGARCH/results_monthly/by_mean/ARX_2_0.csv)
- [ARX(2,1) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BEGE_EGARCH/results_monthly/by_mean/ARX_2_1.csv)
- [ARX(2,2) cleaned rows](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BEGE_EGARCH/results_monthly/by_mean/ARX_2_2.csv)

## Selected Best Model

Best admissible estimate ranked by corrected log likelihood.

| Mean | Seed | Draw | LogLik | AIC | BIC | N | Sample |
|---|---:|---:|---:|---:|---:|---:|---|
| ARX(2,2) | 7 | 40 | 107.1597 | -184.3193 | -116.2255 | 692 | 1969M2--2026M9 |

Empirical path quantiles:

| Series | 5% | Median | 95% |
|---|---:|---:|---:|
| $p_t$ | 0.9972 | 1.5046 | 4.2834 |
| $n_t$ | 0.2987 | 1.0002 | 7.1891 |
| $\sigma_t^2$ | 0.0234 | 0.0439 | 0.1689 |
| $\kappa_{3,t}$ | -0.0278 | 0.0008 | 0.0096 |
| $\kappa_{4,t}$ | 0.0021 | 0.0041 | 0.0159 |

Mean process:

$$
\pi_{t+1} = 0.0184 + 0.3632\,\pi_t + 0.0053\,\pi_{t-1} + 0.0597\,SPF_t + 0.5964\,SPF_{t-1} + u_{t+1}
$$

BEGE volatility process:

$$
\begin{aligned}
u_t &= 0.1189\,\omega_{p,t} - 0.1322\,\omega_{n,t},\\
\omega_{p,t} &\sim \tilde{\Gamma}(p_t,1),\qquad \omega_{n,t}\sim \tilde{\Gamma}(n_t,1).
\end{aligned}
$$

$$
\begin{aligned}
\ln p_t &= 0.2269 + 0.6475\,\ln p_{t-1} + 0.4576\,\left(|z_{t-1}| - \sqrt{2/\pi}\right) - 0.2339\,z_{t-1},\\
\ln n_t &= 0.0230 + 0.9250\,\ln n_{t-1} + 0.2726\,\left(|z_{t-1}| - \sqrt{2/\pi}\right) + 0.2093\,z_{t-1},\\
z_t &= u_t/\sigma_t,\qquad \sigma_t^2 = (0.1189)^2\,p_t + (0.1322)^2\,n_t
\end{aligned}
$$

Parameter table:

| Parameter | Estimate | Std. Error |
|---|---:|---:|
| $c$ | 0.0184 | 0.0138 |
| $\rho_1$ | 0.3632 | 0.0412 |
| $\rho_2$ | 0.0053 | 0.0360 |
| $\phi_1$ | 0.0597 | 0.2841 |
| $\phi_2$ | 0.5964 | 0.2740 |
| $\omega_p$ | 0.2269 | 0.0827 |
| $\omega_n$ | 0.0230 | 0.0274 |
| $\beta_p$ | 0.6475 | 0.0833 |
| $\beta_n$ | 0.9250 | 0.0136 |
| $\alpha_p$ | 0.4576 | 0.0779 |
| $\alpha_n$ | 0.2726 | 0.0620 |
| $\gamma_p$ | -0.2339 | 0.0610 |
| $\gamma_n$ | 0.2093 | 0.0291 |
| $\sigma_p$ | 0.1189 | 0.0128 |
| $\sigma_n$ | 0.1322 | 0.0255 |
