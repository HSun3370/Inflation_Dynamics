```{raw:typst}
#set page(margin: auto)
```

Each model is selected from 5,000 starts; only estimates that passed all checks (optimizer convergence, AR stationarity, positive finite variances, valid transition probabilities, and final-solution stability) are reported. Regimes are labeled by increasing innovation variance. `Sw.Dist` reflects whether $\sigma^2$ is regime-specific. Hits is the number of the 5,000 starts whose admissible optimum lies within $10^{-3}$ of the reported log likelihood. Log likelihoods are comparable across the specifications at this frequency, but not with those of the other frequency.[^monthly-loglik]

Nesting check: whenever one reported specification restricts another (fewer regimes, fewer switching coefficients, or fewer mean regressors), the larger specification has at least as high a log likelihood, as it must at a global maximum.

| Mean | K | Sw.AR | Sw.SPF | Sw.Dist | LogLik | AIC | BIC | Hits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Zero | 2 | N | N | Y | -347.5144 | 703.0288 | 721.1872 | 3,861 |
| SPF forecast | 2 | N | N | Y | 19.5811 | -31.1623 | -13.0039 | 4,998 |
| ARX(1,1) | 2 | N | N | Y | 89.9563 | -165.9125 | -134.1354 | 4,997 |
| ARX(1,1) | 2 | Y | N | Y | 91.8501 | -165.7002 | -124.8439 | 4,995 |
| ARX(1,1) | 2 | Y | Y | Y | 91.8590 | -163.7179 | -118.3221 | 4,911 |
| ARX(1,1) | 3 | N | N | Y | 100.3983 | -176.7965 | -122.3215 | 3,109 |
| ARX(2,1) | 2 | N | N | Y | 90.0731 | -164.1462 | -127.8295 | 4,998 |
| ARX(2,1) | 2 | Y | N | Y | 92.3528 | -162.7057 | -112.7702 | 4,958 |
| ARX(2,1) | 2 | Y | Y | Y | 92.3793 | -160.7587 | -106.2836 | 4,954 |
| ARX(2,1) | 3 | Y | N | Y | 116.7792 | -195.5584 | -109.3062 | 3,021 |
| ARX(2,2) | 2 | N | N | Y | 90.1563 | -162.3127 | -121.4564 | 4,994 |
| ARX(2,2) | 2 | Y | N | Y | 92.4836 | -160.9672 | -106.4922 | 4,979 |
| ARX(2,2) | 2 | Y | Y | Y | 93.1905 | -158.3810 | -94.8268 | 4,971 |
| ARX(2,2) | 3 | Y | N | Y | 117.6247 | -195.2495 | -104.4578 | 3,111 |

Each selection is reported for two sets of candidate mean processes: all mean processes, and all mean processes without the SPF forecast mean, which the OLS regressions reject. Excluding the SPF forecast mean leaves the AIC and the BIC selections unchanged. Over all mean processes, AIC selects ARX(2,1) with $K=3$, in which the intercept, the AR coefficients, and the volatility switch; BIC selects ARX(1,1) with $K=2$, in which only the volatility switches. The best-model section that follows reports the AIC-selected specification over all mean processes.

**Model selection by AIC and BIC, with and without the SPF forecast mean**

| Criterion | Candidate means | Mean | K | Sw.AR | Sw.SPF | Sw.Dist | LogLik | AIC | BIC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AIC | All mean processes | ARX(2,1) | 3 | Y | N | Y | 116.7792 | -195.5584 | -109.3062 |
| AIC | Without SPF forecast | ARX(2,1) | 3 | Y | N | Y | 116.7792 | -195.5584 | -109.3062 |
| BIC | All mean processes | ARX(1,1) | 2 | N | N | Y | 89.9563 | -165.9125 | -134.1354 |
| BIC | Without SPF forecast | ARX(1,1) | 2 | N | N | Y | 89.9563 | -165.9125 | -134.1354 |

[^monthly-loglik]: Monthly log likelihoods are positive because monthly inflation is measured in percent per month: the regime volatilities of the reported estimates lie between 0.13 and 0.67 percentage points, so the normal densities exceed one at most dates (the log density is positive at 70 percent of the dates for the selected model). The three-regime ARX(2,1) model in which the intercept and the AR coefficients switch reaches 116.78, 24.43 above the two-regime model with the same switching coefficients, because the third regime lets the persistence of calm months change. Regimes 1 and 2 have similar volatilities (0.13 and 0.14). Regime 2, with $\rho_1+\rho_2=0.67$, takes 83 percent of the smoothed probability in 1978--1981, when monthly inflation averaged 0.86 percent; regime 1, with $\rho_1=0.05$ and $\rho_2=-0.35$, takes 59 percent in 1990--2006, when it averaged 0.23 percent; regime 3 takes the volatile months. With two regimes, one regime must absorb the volatile months, so the persistence of calm months cannot change. About 25 of the 692 months account for the gain, mostly the persistent high-inflation months of the late 1970s and months around large energy-price swings such as 2008M11 and 2022M7. The estimate is not degenerate: it returned in all 20 perturbation refits and was reached by 3,021 of the 5,000 starts. A higher optimum of the three-regime ARX(1,1) model with switching intercept and AR coefficient, 118.18, is degenerate and is not reported: one regime has volatility 0.003 and fits mainly 1969M10--1970M4, when the published price index, reported to one decimal until 2006, rose by exactly 0.2 index points every month, so that monthly inflation, $100\times0.2/P_{t-1}$ percent with $P_{t-1}$ the index level, followed a smooth deterministic path.
