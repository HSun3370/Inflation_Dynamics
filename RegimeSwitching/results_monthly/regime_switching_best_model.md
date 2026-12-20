```{raw:typst}
#set page(margin: auto)
```

```{raw:typst}
#set text(fill: rgb("#808080"))
#show text: set text(fill: rgb("#808080"))
```



# Best Regime-Switching Model

Selected by AIC among the eligible estimates. The model has $K=3$ regimes, labeled by increasing innovation variance.

Final-solution stability: verified.

Effective sample: 1969-02–2026-09 (692 observations).

## Model Summary
| Mean process | Regime-switching parts | Non-switching parts | LogLik | AIC | BIC |
| --- | --- | --- | --- | --- | --- |
| ARX(2,1) | AR block, including $\alpha$, volatility $\sigma$ | SPF block | 116.7792 | -195.5584 | -109.3062 |

## Unconditional and Sample-Averaged Moments

The first two rows average the fitted predictive distributions uniformly over the observed sample. They are not stationary long-run moments of inflation: the model does not specify the joint stationary law of inflation lags and SPF. The third row is the stationary distribution of the regime shock $\varepsilon_{t+1}=\sigma(S_{t+1})z_{t+1}$, weighted by the unconditional regime probabilities $\bar P$. When means switch, this shock differs from the forecast residual $u_{t+1}=\pi_{t+1}-\hat{\pi}_{t+1}$.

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

## Switching Blocks
| Block | Switching |
| --- | --- |
| AR block, including $\alpha$ | Y |
| SPF block | N |
| Volatility $\sigma$ | Y |

## Mean Process
$$
\pi_{t+1} = \alpha(S_{t+1}) + \rho_1(S_{t+1})\,\pi_t + \rho_2(S_{t+1})\,\pi_{t-1} + \phi_1\,SPF_t + \sigma(S_{t+1})\,z_{t+1}.
$$

Here $S_{t+1}\in\{0,1,2\}$ is the regime in effect when $\pi_{t+1}$ is realized, so a coefficient written as a function of $S_{t+1}$ switches with it; $z_{t+1}$ is the standardized innovation with the distribution reported below. The tables give the value of each parameter in regime $s$.

## Mean Parameter Values
| Parameter | Switching | $s=0$ | $s=1$ | $s=2$ |
| --- | --- | --- | --- | --- |
| $\alpha(s)$ | Y | 0.2172 | -0.0137 | 0.0499 |
| $\rho_1(s)$ | Y | 0.0512 | 0.5057 | 0.5434 |
| $\rho_2(s)$ | Y | -0.3544 | 0.1678 | -0.0587 |
| $\phi_1$ | N | 0.4744 | 0.4744 | 0.4744 |

## Distribution Parameters
| Parameter | Switching | $s=0$ | $s=1$ | $s=2$ |
| --- | --- | --- | --- | --- |
| $\sigma(s)$ | Y | 0.1317 | 0.1386 | 0.3943 |

## Sample Mean Inflation by Regime
| Regime | Assigned dates | Sample mean of $\pi$ |
| --- | --- | --- |
| 0 | 255 | 0.2492 |
| 1 | 282 | 0.3633 |
| 2 | 155 | 0.3808 |

**Note.** Each observation $\pi_{t+1}$ is assigned to the regime $\arg\max_jP_{t+1\mid T}(j)$, using the same smoothed classification as the plot. The table reports the simple, unweighted average of observed inflation over the dates assigned to each regime, in percent per quarter or month, without annualization. These sample means illustrate average inflation within each classified regime; they are not model-implied unconditional means.

## Transition Probability Matrix
Entry $(i,j)$ is $p_{ij}=\Pr(S_{t+1}=j\mid S_t=i)$.

| $S_t$ \ $S_{t+1}$ | $0$ | $1$ | $2$ | Row Sum |
| --- | --- | --- | --- | --- |
| $0$ | 0.9114 | 0.0493 | 0.0393 | 1.0000 |
| $1$ | 0.0376 | 0.9091 | 0.0533 | 1.0000 |
| $2$ | 0.0632 | 0.0777 | 0.8592 | 1.0000 |

## Conditional Variance and the Jump Term

The variance of $\pi_{t+1}$ given $I_t$ adds a jump term to the innovation variances, because the regime $S_{t+1}$ is not known at $t$ and the regime means can differ. Statistics are over the sample dates.

| Component | Average | 5% | Median | 95% |
| --- | --- | --- | --- | --- |
| $\operatorname{Var}(\pi_{t+1}\mid I_t)$ | 0.0569 | 0.0269 | 0.0390 | 0.1393 |
| Innovation variances $\sum_jP_{t+1\mid t}(j)\,\sigma(j)^2$ | 0.0511 | 0.0266 | 0.0338 | 0.1312 |
| Jump term $\sum_jP_{t+1\mid t}(j)\,[\mu_{t+1}(j)-\hat{\pi}_{t+1}]^2$ | 0.0058 | 0.0001 | 0.0025 | 0.0224 |

On average the jump term is 10.2% of the conditional variance. It is the dispersion of the regime means for $\pi_{t+1}$, so it grows with the uncertainty about the regime at $t+1$ and with the distance between the regime means.

If the current regime $S_t=i$ were known at $t$, the mean and variance of $\pi_{t+1}$ would be $e_{i,t}=\sum_jp_{ij}\mu_{t+1}(j)$ and $\Omega_{i,t}=\sum_jp_{ij}\sigma(j)^2+\sum_jp_{ij}[\mu_{t+1}(j)-e_{i,t}]^2$, where the second sum is the jump term from a possible switch of regime between $t$ and $t+1$.

| Current regime $S_t=i$ | Average $e_{i,t}$ | Average $\Omega_{i,t}$ | Innovation variances $\sum_jp_{ij}\sigma(j)^2$ | Jump term: average | Jump term: 95% |
| --- | --- | --- | --- | --- | --- |
| $0$ | 0.2558 | 0.0291 | 0.0229 | 0.0062 | 0.0320 |
| $1$ | 0.3312 | 0.0298 | 0.0264 | 0.0034 | 0.0178 |
| $2$ | 0.3308 | 0.1402 | 0.1362 | 0.0041 | 0.0208 |

Mean in percentage points per period; variances in squared percentage points.

## Regime Classification Plot
Shading selects the largest smoothed probability $P_{t+1\mid T}(j)=\Pr(S_{t+1}=j\mid I_T)$ and displays it at the date of $\pi_{t+1}$. It uses the full sample.

![Inflation with Smoothed Regime Classifications](best_model_regime_classification.png)
