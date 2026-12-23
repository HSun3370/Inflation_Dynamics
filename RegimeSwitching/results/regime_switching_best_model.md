```{raw:typst}
#set page(margin: auto)
```

# Best Regime-Switching Model

Selected by AIC among the eligible estimates. The model has $K=3$ regimes, labeled by increasing innovation variance.

Final-solution stability: verified.

Search: 2,754 of the 5,000 starts (4,771 with an admissible optimum) reached this optimum, within $10^{-3}$ of its log likelihood.

Effective sample: 1969Q2–2026Q3 (230 observations).

## Model Summary
| Mean process | Regime-switching parts | Non-switching parts | LogLik | AIC | BIC |
| --- | --- | --- | --- | --- | --- |
| ARX(1,1) | AR block, including $\alpha$, volatility $\sigma$ | SPF block | -167.3355 | 366.6710 | 421.6803 |

## Comparison with Nested Specifications
Each row below the selected model is a reported specification that restricts it: fewer regimes, fewer switching coefficients, or fewer mean regressors (the SPF forecast mean is the ARX mean with a zero intercept and AR coefficients and a unit SPF loading). Difference is the log likelihood of the selected model minus that of the row, and Parameters is the number of estimated parameters. At a global maximum the difference cannot be negative. When the restriction removes a regime, the parameters of that regime are not identified under the restriction, so twice the difference does not have the usual chi-square distribution.

| Specification | K | Sw.AR | Sw.SPF | Parameters | LogLik | Difference | AIC | BIC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ARX(1,1) (selected) | 3 | Y | N | 16 | -167.3355 | -- | 366.6710 | 421.6803 |
| ARX(1,1) | 2 | Y | N | 9 | -179.8177 | 12.4822 | 377.6354 | 408.5781 |
| ARX(1,1) | 2 | N | N | 7 | -182.9057 | 15.5702 | 379.8114 | 403.8779 |
| SPF forecast | 3 | N | N | 9 | -186.8808 | 19.5453 | 391.7616 | 422.7044 |
| SPF forecast | 2 | N | N | 4 | -191.8370 | 24.5016 | 391.6741 | 405.4264 |
| Zero | 3 | N | N | 9 | -350.1065 | 182.7710 | 718.2130 | 749.1557 |
| Zero | 2 | N | N | 4 | -354.3558 | 187.0204 | 716.7117 | 730.4640 |

## Mean Process
$$
\pi_{t+1} = \alpha_s + \rho_s\,\pi_t + \phi\,SPF_t + \sigma_s\,z_{t+1}\qquad\text{if } S_{t+1}=s.
$$

Here $S_{t+1}\in\{1,2,3\}$ is the regime in effect when $\pi_{t+1}$ is realized. A coefficient with the subscript $s$ takes its regime-$s$ value when $S_{t+1}=s$ (the regime enters only as a subscript, so $\alpha_s$ is the intercept in regime $s$); a coefficient without it is common to all regimes. $z_{t+1}$ is a standard normal shock, the residual in regime $s$ divided by $\sigma_s$. The tables give the value of each parameter in regime $s$.

## Mean Parameter Values
| Parameter | Switching | $s=1$ | $s=2$ | $s=3$ |
| --- | --- | --- | --- | --- |
| $\alpha_s$ | Y | 0.4496 | -0.0795 | 0.1578 |
| $\rho_s$ | Y | -0.3794 | 0.5227 | 0.1875 |
| $\phi$ | N | 0.7821 | 0.7821 | 0.7821 |

## Distribution Parameters
| Parameter | Switching | $s=1$ | $s=2$ | $s=3$ |
| --- | --- | --- | --- | --- |
| $\sigma_s$ | Y | 0.2067 | 0.3996 | 1.0549 |

## Transition Probability Matrix
Entry $(i,j)$ is $p_{ij}=\Pr(S_{t+1}=j\mid S_t=i)$. The transition probabilities are constant: they do not depend on inflation, the SPF forecast, or any other observed variable. $\bar P_i$ is the unconditional probability of regime $i$, which starts the filter, and the expected duration of regime $i$ is $1/(1-p_{ii})$ periods.

| $S_t$ \ $S_{t+1}$ | $1$ | $2$ | $3$ | Row Sum | $\bar P_i$ | Expected duration |
| --- | --- | --- | --- | --- | --- | --- |
| $1$ | 0.8154 | 0.1846 | 0.0000 | 1.0000 | 0.3053 | 5.4172 |
| $2$ | 0.0415 | 0.8617 | 0.0968 | 1.0000 | 0.4831 | 7.2306 |
| $3$ | 0.1716 | 0.0495 | 0.7789 | 1.0000 | 0.2116 | 4.5230 |

## Unconditional and Sample-Averaged Moments

The first two rows average the fitted predictive distributions uniformly over the observed sample. They are not stationary long-run moments of inflation: the model does not specify the joint stationary law of inflation lags and SPF. The third row is the stationary distribution of the scaled regime shock $\sigma_{S_{t+1}}z_{t+1}$, weighted by the unconditional regime probabilities $\bar P$. When means switch, this shock differs from the forecast residual $u_{t+1}=\pi_{t+1}-\hat{\pi}_{t+1}$.

| Distribution | Mean | Variance | Skewness | Kurtosis |
| --- | --- | --- | --- | --- |
| Inflation: sample-averaged predictive mixture | 0.9866 | 0.7319 | 0.8554 | 5.0230 |
| Residual: sample-averaged predictive mixture | 0.0000 | 0.3802 | -0.0998 | 6.6273 |
| Regime shock: stationary mixture | 0.0000 | 0.3257 | 0.0000 | 7.7759 |

Mean is measured in percentage points per period and variance in squared percentage points. Skewness and kurtosis are dimensionless. Kurtosis is Pearson kurtosis (Gaussian = 3); excess kurtosis is this value minus 3.

## Empirical Distributions of Conditional Moments

Each observation contributes one value of the predictive mean, variance, skewness, and kurtosis, calculated with the ex-ante probabilities $P_{t+1\mid t}$ before observing inflation. The table and empirical CDFs describe variation over dates, not sampling uncertainty about parameters. The formulas are given in the regime-switching methodology section.

| Conditional moment | Average | 5% | 25% | Median | 75% | 95% |
| --- | --- | --- | --- | --- | --- | --- |
| mean | 0.9866 | 0.3840 | 0.6263 | 0.7566 | 1.1760 | 2.2842 |
| variance | 0.3802 | 0.1080 | 0.1980 | 0.3078 | 0.4380 | 0.9827 |
| skewness | 0.0477 | -0.8518 | -0.1080 | 0.0841 | 0.2935 | 0.7074 |
| kurtosis | 7.0267 | 3.1410 | 5.2621 | 6.8000 | 8.7739 | 10.6418 |

The regime means differ, so the predictive distribution can be skewed even though each regime is Gaussian. Its variance includes the jump term from the difference between regime means.

The average conditional skewness or kurtosis generally differs from the skewness or kurtosis of the sample-averaged distribution above.

![Empirical CDFs of the four conditional moments](best_model_conditional_moment_ecdfs.png)

## Conditional Variance and the Jump Term

The variance of $\pi_{t+1}$ given $\mathcal{F}_t$ adds a jump term to the innovation variances, because the regime $S_{t+1}$ is not known at $t$ and the regime means can differ. Statistics are over the sample dates.

| Component | Average | 5% | Median | 95% |
| --- | --- | --- | --- | --- |
| $\operatorname{Var}(\pi_{t+1}\mid\mathcal{F}_t)$ | 0.3802 | 0.1080 | 0.3078 | 0.9827 |
| Innovation variances $\sum_jP^j_{t+1\mid t}\,\sigma_j^2$ | 0.3231 | 0.1043 | 0.2829 | 0.8407 |
| Jump term $\sum_jP^j_{t+1\mid t}\,[\mu_{j,t+1}-\hat{\pi}_{t+1}]^2$ | 0.0570 | 0.0003 | 0.0160 | 0.2654 |

On average the jump term is 15.0% of the conditional variance. It is the dispersion of the regime means for $\pi_{t+1}$, so it grows with the uncertainty about the regime at $t+1$ and with the distance between the regime means.

Variances are in squared percentage points.

## Sample Mean Inflation by Regime
| Regime | Assigned dates | Sample mean of $\pi$ |
| --- | --- | --- |
| 1 | 72 | 0.7333 |
| 2 | 118 | 0.9766 |
| 3 | 40 | 1.4253 |

**Note.** Each observation $\pi_{t+1}$ is assigned to the regime $\arg\max_sP^s_{t+1\mid T}$, using the same smoothed classification as the plot. The table reports the simple, unweighted average of observed inflation over the dates assigned to each regime, in percent per quarter or month, without annualization. These are descriptive averages, not model-implied means.

## Smoothed Regime Probabilities
In the upper panel, shading selects the largest smoothed probability $P^s_{t+1\mid T}=\Pr(S_{t+1}=s\mid\mathcal{F}_T)$ and displays it at the date of $\pi_{t+1}$. The lower panel stacks the smoothed probabilities of the regimes. Both use the full sample.

![Inflation with smoothed regime probabilities](best_model_regime_classification.png)
