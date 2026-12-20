```{raw:typst}
#set page(margin: auto)
```

# Best Regime-Switching Model

Selected by AIC among the eligible estimates. The model has $K=3$ regimes, labeled by increasing innovation variance.

Final-solution stability: verified.

Effective sample: 1969Q2–2026Q3 (230 observations).

## Model Summary
| Mean process | Regime-switching parts | Non-switching parts | LogLik | AIC | BIC |
| --- | --- | --- | --- | --- | --- |
| ARX(1,1) | AR block, including $\alpha$, volatility $\sigma$ | SPF block | -167.3355 | 366.6710 | 421.6803 |

## Unconditional and Sample-Averaged Moments

The first two rows average the fitted predictive distributions uniformly over the observed sample. They are not stationary long-run moments of inflation: the model does not specify the joint stationary law of inflation lags and SPF. The third row is the stationary distribution of the regime shock $\varepsilon_{t+1}=\sigma(S_{t+1})z_{t+1}$, weighted by the unconditional regime probabilities $\bar P$. When means switch, this shock differs from the forecast residual $u_{t+1}=\pi_{t+1}-\hat{\pi}_{t+1}$.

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

## Switching Blocks
| Block | Switching |
| --- | --- |
| AR block, including $\alpha$ | Y |
| SPF block | N |
| Volatility $\sigma$ | Y |

## Mean Process
$$
\pi_{t+1} = \alpha(S_{t+1}) + \rho_1(S_{t+1})\,\pi_t + \phi_1\,SPF_t + \sigma(S_{t+1})\,z_{t+1}.
$$

Here $S_{t+1}\in\{0,1,2\}$ is the regime in effect when $\pi_{t+1}$ is realized, so a coefficient written as a function of $S_{t+1}$ switches with it; $z_{t+1}$ is the standardized innovation with the distribution reported below. The tables give the value of each parameter in regime $s$.

## Mean Parameter Values
| Parameter | Switching | $s=0$ | $s=1$ | $s=2$ |
| --- | --- | --- | --- | --- |
| $\alpha(s)$ | Y | 0.4496 | -0.0795 | 0.1578 |
| $\rho_1(s)$ | Y | -0.3794 | 0.5227 | 0.1875 |
| $\phi_1$ | N | 0.7821 | 0.7821 | 0.7821 |

## Distribution Parameters
| Parameter | Switching | $s=0$ | $s=1$ | $s=2$ |
| --- | --- | --- | --- | --- |
| $\sigma(s)$ | Y | 0.2067 | 0.3996 | 1.0549 |

## Sample Mean Inflation by Regime
| Regime | Assigned dates | Sample mean of $\pi$ |
| --- | --- | --- |
| 0 | 72 | 0.7333 |
| 1 | 118 | 0.9766 |
| 2 | 40 | 1.4253 |

**Note.** Each observation $\pi_{t+1}$ is assigned to the regime $\arg\max_jP_{t+1\mid T}(j)$, using the same smoothed classification as the plot. The table reports the simple, unweighted average of observed inflation over the dates assigned to each regime, in percent per quarter or month, without annualization. These sample means illustrate average inflation within each classified regime; they are not model-implied unconditional means.

## Transition Probability Matrix
Entry $(i,j)$ is $p_{ij}=\Pr(S_{t+1}=j\mid S_t=i)$.

| $S_t$ \ $S_{t+1}$ | $0$ | $1$ | $2$ | Row Sum |
| --- | --- | --- | --- | --- |
| $0$ | 0.8154 | 0.1846 | 0.0000 | 1.0000 |
| $1$ | 0.0415 | 0.8617 | 0.0968 | 1.0000 |
| $2$ | 0.1716 | 0.0495 | 0.7789 | 1.0000 |

## Conditional Variance and the Jump Term

The variance of $\pi_{t+1}$ given $I_t$ adds a jump term to the innovation variances, because the regime $S_{t+1}$ is not known at $t$ and the regime means can differ. Statistics are over the sample dates.

| Component | Average | 5% | Median | 95% |
| --- | --- | --- | --- | --- |
| $\operatorname{Var}(\pi_{t+1}\mid I_t)$ | 0.3802 | 0.1080 | 0.3078 | 0.9827 |
| Innovation variances $\sum_jP_{t+1\mid t}(j)\,\sigma(j)^2$ | 0.3231 | 0.1043 | 0.2829 | 0.8407 |
| Jump term $\sum_jP_{t+1\mid t}(j)\,[\mu_{t+1}(j)-\hat{\pi}_{t+1}]^2$ | 0.0570 | 0.0003 | 0.0160 | 0.2654 |

On average the jump term is 15.0% of the conditional variance. It is the dispersion of the regime means for $\pi_{t+1}$, so it grows with the uncertainty about the regime at $t+1$ and with the distance between the regime means.

If the current regime $S_t=i$ were known at $t$, the mean and variance of $\pi_{t+1}$ would be $e_{i,t}=\sum_jp_{ij}\mu_{t+1}(j)$ and $\Omega_{i,t}=\sum_jp_{ij}\sigma(j)^2+\sum_jp_{ij}[\mu_{t+1}(j)-e_{i,t}]^2$, where the second sum is the jump term from a possible switch of regime between $t$ and $t+1$.

| Current regime $S_t=i$ | Average $e_{i,t}$ | Average $\Omega_{i,t}$ | Innovation variances $\sum_jp_{ij}\sigma(j)^2$ | Jump term: average | Jump term: 95% |
| --- | --- | --- | --- | --- | --- |
| $0$ | 0.7856 | 0.1685 | 0.0643 | 0.1042 | 0.4988 |
| $1$ | 1.0513 | 0.2803 | 0.2471 | 0.0331 | 0.1578 |
| $2$ | 0.9431 | 0.9304 | 0.8820 | 0.0484 | 0.2314 |

Mean in percentage points per period; variances in squared percentage points.

## Regime Classification Plot
Shading selects the largest smoothed probability $P_{t+1\mid T}(j)=\Pr(S_{t+1}=j\mid I_T)$ and displays it at the date of $\pi_{t+1}$. It uses the full sample.

![Inflation with Smoothed Regime Classifications](best_model_regime_classification.png)
