```{raw:typst}
#set page(margin: auto)
```

Each model is selected from 5,000 starts; only estimates that passed all checks (optimizer convergence, AR stationarity, positive finite variances, valid transition probabilities, and final-solution stability) are reported. Regimes are labeled by increasing innovation variance. `Sw.Dist` reflects whether $\sigma^2$ is regime-specific. Hits is the number of the 5,000 starts whose admissible optimum lies within $10^{-3}$ of the reported log likelihood.

Nesting check: whenever one reported specification restricts another (fewer regimes, fewer switching coefficients, or fewer mean regressors), the larger specification has at least as high a log likelihood, as it must at a global maximum.

| Mean | K | Sw.AR | Sw.SPF | Sw.Dist | LogLik | AIC | BIC | Hits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Zero | 2 | N | N | Y | -354.3558 | 716.7117 | 730.4640 | 3,413 |
| Zero | 3 | N | N | Y | -350.1065 | 718.2130 | 749.1557 | 1,030 |
| SPF forecast | 2 | N | N | Y | -191.8370 | 391.6741 | 405.4264 | 4,965 |
| SPF forecast | 3 | N | N | Y | -186.8808 | 391.7616 | 422.7044 | 3,651 |
| ARX(1,1) | 2 | N | N | Y | -182.9057 | 379.8114 | 403.8779 | 4,981 |
| ARX(1,1) | 2 | Y | N | Y | -179.8177 | 377.6354 | 408.5781 | 4,950 |
| ARX(1,1) | 2 | Y | Y | Y | -179.6711 | 379.3423 | 413.7231 | 4,937 |
| ARX(1,1) | 3 | Y | N | Y | -167.3355 | 366.6710 | 421.6803 | 2,754 |
| ARX(2,1) | 2 | N | N | Y | -181.6105 | 379.2209 | 406.7256 | 4,983 |
| ARX(2,1) | 2 | Y | N | Y | -179.5673 | 381.1345 | 418.9534 | 1,309 |
| ARX(2,1) | 2 | Y | Y | Y | -178.8889 | 381.7779 | 423.0348 | 1,339 |
| ARX(2,2) | 2 | N | N | Y | -181.5572 | 381.1145 | 412.0572 | 4,985 |
| ARX(2,2) | 2 | Y | N | Y | -179.5338 | 383.0675 | 424.3245 | 1,385 |
| ARX(2,2) | 2 | Y | Y | Y | -178.7086 | 385.4172 | 433.5503 | 1,174 |

Each selection is reported for two sets of candidate mean processes: all mean processes, and all mean processes without the SPF forecast mean, which the OLS regressions reject. Excluding the SPF forecast mean leaves the AIC and the BIC selections unchanged. Over all mean processes, AIC selects ARX(1,1) with $K=3$, in which the intercept, the AR coefficients, and the volatility switch; BIC selects ARX(1,1) with $K=2$, in which only the volatility switches. The best-model section that follows reports the AIC-selected specification over all mean processes.

**Model selection by AIC and BIC, with and without the SPF forecast mean**

| Criterion | Candidate means | Mean | K | Sw.AR | Sw.SPF | Sw.Dist | LogLik | AIC | BIC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AIC | All mean processes | ARX(1,1) | 3 | Y | N | Y | -167.3355 | 366.6710 | 421.6803 |
| AIC | Without SPF forecast | ARX(1,1) | 3 | Y | N | Y | -167.3355 | 366.6710 | 421.6803 |
| BIC | All mean processes | ARX(1,1) | 2 | N | N | Y | -182.9057 | 379.8114 | 403.8779 |
| BIC | Without SPF forecast | ARX(1,1) | 2 | N | N | Y | -182.9057 | 379.8114 | 403.8779 |