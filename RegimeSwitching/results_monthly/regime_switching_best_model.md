```{raw:typst}
#set page(margin: auto)
```

# Best Regime-Switching Model

Selected by AIC among the eligible estimates. The model has $K=3$ regimes, labeled by increasing innovation variance.

Final-solution stability: verified.

Search: 3,021 of the 5,000 starts (4,896 with an admissible optimum) reached this optimum, within $10^{-3}$ of its log likelihood.

Effective sample: 1969-02–2026-09 (692 observations).

## Model Summary
| Mean process | Regime-switching parts | Non-switching parts | LogLik | AIC | BIC |
| --- | --- | --- | --- | --- | --- |
| ARX(2,1) | AR block, including $\alpha$, volatility $\sigma$ | SPF block | 116.7792 | -195.5584 | -109.3062 |

## Comparison with Nested Specifications
Each row below the selected model is a reported specification that restricts it: fewer regimes, fewer switching coefficients, or fewer mean regressors (the SPF forecast mean is the ARX mean with a zero intercept and AR coefficients and a unit SPF loading). Difference is the log likelihood of the selected model minus that of the row, and Parameters is the number of estimated parameters. At a global maximum the difference cannot be negative. When the restriction removes a regime, the parameters of that regime are not identified under the restriction, so twice the difference does not have the usual chi-square distribution.

| Specification | K | Sw.AR | Sw.SPF | Parameters | LogLik | Difference | AIC | BIC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ARX(2,1) (selected) | 3 | Y | N | 19 | 116.7792 | -- | -195.5584 | -109.3062 |
| ARX(1,1) | 3 | N | N | 12 | 100.3983 | 16.3809 | -176.7965 | -122.3215 |
| ARX(2,1) | 2 | Y | N | 11 | 92.3528 | 24.4263 | -162.7057 | -112.7702 |
| ARX(1,1) | 2 | Y | N | 9 | 91.8501 | 24.9291 | -165.7002 | -124.8439 |
| ARX(2,1) | 2 | N | N | 8 | 90.0731 | 26.7061 | -164.1462 | -127.8295 |
| ARX(1,1) | 2 | N | N | 7 | 89.9563 | 26.8229 | -165.9125 | -134.1354 |
| SPF forecast | 2 | N | N | 4 | 19.5811 | 97.1980 | -31.1623 | -13.0039 |
| Zero | 2 | N | N | 4 | -347.5144 | 464.2936 | 703.0288 | 721.1872 |

## Mean Process
$$
\pi_{t+1} = \alpha_s + \rho_{1,s}\,\pi_t + \rho_{2,s}\,\pi_{t-1} + \phi\,SPF_t + \sigma_s\,z_{t+1}\qquad\text{if } S_{t+1}=s.
$$

Here $S_{t+1}\in\{1,2,3\}$ is the regime in effect when $\pi_{t+1}$ is realized. A coefficient with the subscript $s$ takes its regime-$s$ value when $S_{t+1}=s$ (the regime enters only as a subscript, so $\alpha_s$ is the intercept in regime $s$); a coefficient without it is common to all regimes. $z_{t+1}$ is a standard normal shock, the residual in regime $s$ divided by $\sigma_s$. The tables give the value of each parameter in regime $s$.

## Mean Parameter Values
| Parameter | Switching | $s=1$ | $s=2$ | $s=3$ |
| --- | --- | --- | --- | --- |
| $\alpha_s$ | Y | 0.2172 | -0.0137 | 0.0499 |
| $\rho_{1,s}$ | Y | 0.0512 | 0.5057 | 0.5434 |
| $\rho_{2,s}$ | Y | -0.3544 | 0.1678 | -0.0587 |
| $\phi$ | N | 0.4744 | 0.4744 | 0.4744 |

## Distribution Parameters
| Parameter | Switching | $s=1$ | $s=2$ | $s=3$ |
| --- | --- | --- | --- | --- |
| $\sigma_s$ | Y | 0.1317 | 0.1386 | 0.3943 |

## Transition Probability Matrix
Entry $(i,j)$ is $p_{ij}=\Pr(S_{t+1}=j\mid S_t=i)$. The transition probabilities are constant: they do not depend on inflation, the SPF forecast, or any other observed variable. $\bar P_i$ is the unconditional probability of regime $i$, which starts the filter, and the expected duration of regime $i$ is $1/(1-p_{ii})$ periods.

| $S_t$ \ $S_{t+1}$ | $1$ | $2$ | $3$ | Row Sum | $\bar P_i$ | Expected duration |
| --- | --- | --- | --- | --- | --- | --- |
| $1$ | 0.9114 | 0.0493 | 0.0393 | 1.0000 | 0.3486 | 11.2882 |
| $2$ | 0.0376 | 0.9091 | 0.0533 | 1.0000 | 0.4020 | 10.9959 |
| $3$ | 0.0632 | 0.0777 | 0.8592 | 1.0000 | 0.2494 | 7.1003 |

## Unconditional and Sample-Averaged Moments

The first two rows average the fitted predictive distributions uniformly over the observed sample. They are not stationary long-run moments of inflation: the model does not specify the joint stationary law of inflation lags and SPF. The third row is the stationary distribution of the scaled regime shock $\sigma_{S_{t+1}}z_{t+1}$, weighted by the unconditional regime probabilities $\bar P$. When means switch, this shock differs from the forecast residual $u_{t+1}=\pi_{t+1}-\hat{\pi}_{t+1}$.

| Distribution | Mean | Variance | Skewness | Kurtosis |
| --- | --- | --- | --- | --- |
| Inflation: sample-averaged predictive mixture | 0.3242 | 0.1057 | 0.4764 | 5.0715 |
| Residual: sample-averaged predictive mixture | 0.0000 | 0.0569 | 0.0094 | 6.3266 |
| Regime shock: stationary mixture | 0.0000 | 0.0525 | 0.0000 | 6.8249 |

Mean is measured in percentage points per period and variance in squared percentage points. Skewness and kurtosis are dimensionless. Kurtosis is Pearson kurtosis (Gaussian = 3); excess kurtosis is this value minus 3.

## Empirical Distributions of Conditional Moments

Each observation contributes one value of the predictive mean, variance, skewness, and kurtosis, calculated with the ex-ante probabilities $P_{t+1\mid t}$ before observing inflation. The table and empirical CDFs describe variation over dates, not sampling uncertainty about parameters. The formulas are given in the regime-switching methodology section.

| Conditional moment | Average | 5% | 25% | Median | 75% | 95% |
| --- | --- | --- | --- | --- | --- | --- |
| mean | 0.3242 | 0.0639 | 0.2095 | 0.2710 | 0.3861 | 0.8122 |
| variance | 0.0569 | 0.0269 | 0.0304 | 0.0390 | 0.0707 | 0.1393 |
| skewness | 0.0308 | -0.7009 | -0.1087 | 0.0748 | 0.2319 | 0.5703 |
| kurtosis | 6.3105 | 3.1735 | 5.2608 | 6.8674 | 7.5770 | 7.9806 |

The regime means differ, so the predictive distribution can be skewed even though each regime is Gaussian. Its variance includes the jump term from the difference between regime means.

The average conditional skewness or kurtosis generally differs from the skewness or kurtosis of the sample-averaged distribution above.

![Empirical CDFs of the four conditional moments](best_model_conditional_moment_ecdfs.png)

## Conditional Variance and the Jump Term

The variance of $\pi_{t+1}$ given $\mathcal{F}_t$ adds a jump term to the innovation variances, because the regime $S_{t+1}$ is not known at $t$ and the regime means can differ. Statistics are over the sample dates.

| Component | Average | 5% | Median | 95% |
| --- | --- | --- | --- | --- |
| $\operatorname{Var}(\pi_{t+1}\mid\mathcal{F}_t)$ | 0.0569 | 0.0269 | 0.0390 | 0.1393 |
| Innovation variances $\sum_jP^j_{t+1\mid t}\,\sigma_j^2$ | 0.0511 | 0.0266 | 0.0338 | 0.1312 |
| Jump term $\sum_jP^j_{t+1\mid t}\,[\mu_{j,t+1}-\hat{\pi}_{t+1}]^2$ | 0.0058 | 0.0001 | 0.0025 | 0.0224 |

On average the jump term is 10.2% of the conditional variance. It is the dispersion of the regime means for $\pi_{t+1}$, so it grows with the uncertainty about the regime at $t+1$ and with the distance between the regime means.

Variances are in squared percentage points.

## Sample Mean Inflation by Regime
| Regime | Assigned dates | Sample mean of $\pi$ |
| --- | --- | --- |
| 1 | 255 | 0.2492 |
| 2 | 282 | 0.3633 |
| 3 | 155 | 0.3808 |

**Note.** Each observation $\pi_{t+1}$ is assigned to the regime $\arg\max_sP^s_{t+1\mid T}$, using the same smoothed classification as the plot. The table reports the simple, unweighted average of observed inflation over the dates assigned to each regime, in percent per quarter or month, without annualization. These are descriptive averages, not model-implied means.

## Smoothed Regime Probabilities
In the upper panel, shading selects the largest smoothed probability $P^s_{t+1\mid T}=\Pr(S_{t+1}=s\mid\mathcal{F}_T)$ and displays it at the date of $\pi_{t+1}$. The lower panel stacks the smoothed probabilities of the regimes. Both use the full sample.

![Inflation with smoothed regime probabilities](best_model_regime_classification.png)
