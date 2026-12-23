```{raw:typst}
#set page(margin: auto)
```

# BEGE Density Evaluation

The BEGE (Bad Environment–Good Environment) shock is the difference of two centered gamma variables,
$$
u_t = \sigma_p\bigl(\Gamma(p_t,1) - p_t\bigr) - \sigma_n\bigl(\Gamma(n_t,1) - n_t\bigr),
$$
where the shapes $p_t$ and $n_t$ follow the recursions of the BEGE specification and $\sigma_p$, $\sigma_n$ are fixed scales. Its density enters the log likelihood at every observation. Every BEGE likelihood, collection check, and standard error of the BEGE results uses the **exact density**: the closed-form expression below, evaluated with a certified algorithm for the confluent hypergeometric function, and at shapes of $10^5$ or more the convolution integral that the closed form solves. The BEGE results reported until December 2026 used a **stabilized** density that replaces the closed form by a saddlepoint or Gaussian approximation at large shapes. This note documents the exact evaluator, tests its accuracy and speed against a 40-digit reference and against the stabilized density, and compares the BEGE estimates obtained with the two densities.

## Summary

- **Accuracy.** The exact density agrees with the 40-digit reference to 1.1e-11 per observation at all 15,719 evaluations of the earlier density tests and to 2.9e-11 at 3,000 random points. The stabilized density is off by up to 432 per observation at the random points and by 8.4e-04 to 2.0e-02 in the log likelihood along the threshold path, because its saddlepoint and Gaussian substitutes are approximations.
- **Robustness.** The exact density is finite at all 20,000 points of a scan with shapes up to $10^{10}$ and at all 1,200 points of a test with shapes up to $10^{22}$. Below a shape of $10^5$ its error is the rounding error of the closed form (at most 3.7e-09 in the scan); at larger shapes, where that rounding error grows without bound, it integrates the gamma convolution in centred coordinates and stays within 5.0e-09 of a 60-digit reference (see Large Shapes).
- **Speed.** One 215-observation log likelihood takes 0.5–1.8 ms with the exact density at the fixed parameter sets (stabilized: 0.4–0.9 ms) and 0.7–6.7 ms at large shapes, where the stabilized density takes 233–970 ms when it calls high-precision arithmetic and 1.0–1.6 ms when it uses its saddlepoint and Gaussian formulas.
- **Estimates.** Both searches use the same 10,000 starting points per pair. Across the 80 specification and mean pairs, the exact search's best log likelihood exceeds the exact density at the stabilized search's estimate by up to 3.7375. The AIC and BIC selections are the same under both densities.

## Closed Form

Write $d = u + p\sigma_p - n\sigma_n$ and $\lambda = 1/\sigma_p + 1/\sigma_n$. Convolving the two gamma densities gives, for $d \ge 0$,
$$
f(u) = \frac{d^{\,p+n-1}\, e^{-d/\sigma_p}\; U(n,\, p+n,\, \lambda d)}{\Gamma(p)\, \sigma_p^{p}\, \sigma_n^{n}},
$$
and, for $d<0$, the same expression with $(p,\sigma_p)$ and $(n,\sigma_n)$ exchanged and $|d|$ in place of $d$. Here $U(a,b,z)$ is the confluent hypergeometric function of the second kind (Tricomi's function), which for $a, z>0$ has the integral representation
$$
\Gamma(a)\,U(a,b,z) = \int_0^\infty e^{-zt}\, t^{a-1} (1+t)^{b-a-1}\, dt.
$$
The log density is computed in logarithms throughout. At large shapes, $\ln U$ and $\ln\Gamma(p)$ are large and of opposite sign, so a general-purpose evaluation of $U$ loses accuracy or fails; this is the failure the stabilized density was designed to avoid, and the reason the earlier closed form returned impossible values (see the threshold experiment below).

## Evaluation of the Hypergeometric Function

The evaluator computes $\ln U(a,b,z)$ by the first applicable route below and accepts a value only if it passes that route's check; a value that fails is passed on to the next route. No approximation of the density itself is used.

1. **Power series** when $a,b<0.5$ and $z<1$.
2. **Uniform large-parameter expansion** when $z \ge 80$. It is accepted when the first omitted term is below $10^{-11}$ and the computed values satisfy the contiguous relation $a\,U(a+1,b,z) + U(a,b-1,z) = U(a,b,z)$ to within rounding.
3. **Temme's method with Miller's backward recurrence**, normalized by a Wronskian identity, when the number of recurrence steps is at most 8,192.
4. **Quadrature** of the integral above in $s = \ln t$, scaled by its value at the saddle point, for the remaining cases and near $a,b\to 0$ or $b\approx a$.

This is the coauthor's evaluator (package `bege_current`). Three safeguards were added for this project, because the tests below found that the package returned NaN at 12 of 3,000 random points with total shapes of 1,291 or more and, at two points with shapes in the hundreds of millions, a finite value that was wrong by 108 and 63 in log density, and the quadrature was made faster:

- the check of the expansion allows for the rounding error of $\ln U$, $\max(5\times10^{-13},\, 8\epsilon\,|\ln U|)$ with machine precision $\epsilon$, instead of a fixed $5\times10^{-13}$ that cannot be met once $|\ln U|$ is in the thousands;
- a quadrature peak narrower than 0.02 in $s$ is integrated on windows scaled to its curvature, and every quadrature result is checked against an exact lower bound (the integrand increases up to the saddle point and decreases after it);
- a quadrature that fails its error check is repeated on those windows and, as a last resort, in 30-digit arithmetic, instead of returning NaN;
- the quadrature evaluates its integrand in compiled code with the same expressions and the same adaptive rule, which makes each integral about 20 times faster. This matters for specifications whose optimizer explores very small shapes, where many observations take the quadrature route.

Everywhere else these changes leave the package's value unchanged to the last bit (18,315 of 18,719 test points, none of which has a shape of $10^5$ or more). At 347 further points the expansion is now accepted and the error falls from 2.1e-10 to 1.8e-11; at 45 points on the quadrature route the values differ by rounding only (at most 1.4e-14).

## Large Shapes

At large shapes the closed form itself, not the evaluation of $U$, limits the accuracy. Its terms $-d/\sigma_p$, $(p+n-1)\ln d$, $\ln U$ and $\ln\Gamma(p)$ are each of size about $(p+n)\ln(p+n)$ and cancel to a log density of order one, and $d = u + p\sigma_p - n\sigma_n$ loses the digits of $u$ once $p\sigma_p$ is large. The double-precision rounding error, about $\epsilon\,(p+n)\ln(p+n)$, is $10^{-4}$ per observation near shape $10^{10}$ and exceeds the log density itself beyond about $10^{15}$. The first exact-density search of BEGE-EGARCH, whose log-shape recursion is capped at $\ln p_t, \ln n_t \le 50$, drove one shape to that cap ($5.2\times10^{21}$) in 32% of the quarterly and 47% of the monthly draws (all mean processes searched). There the closed form returned arbitrary log likelihoods, between $-4\times10^{10}$ and $2\times10^{10}$, and the likelihood-best estimate of every mean process at both frequencies was such a point, with a conditional variance of at least $5\times10^{11}$ at some date. That search was discarded (see Effect on the Estimates).

When $\max(p,n)\ge10^{5}$ the exact density is therefore computed from the convolution itself,
$$
f(u) = \frac{1}{\sigma_n}\int g_p(p+t)\, g_n\!\left(n + \frac{\sigma_p t - u}{\sigma_n}\right) dt,
$$
where $g_k$ is the density of a gamma variable with shape $k$ and unit scale. A gamma density with a large shape is evaluated in centred coordinates,
$$
\ln g_k(k+t) = -\tfrac12\ln(2\pi k) - S(k) + k\bigl[\ln(1+w) - w\bigr] - \ln(1+w), \qquad w = t/k,
$$
with $S(k)$ the remainder of Stirling's series and $\ln(1+w)-w$ computed without cancellation, so that every term is of the size of the result. If the other shape is below $10^3$, its density is evaluated in its own coordinate, measured from the end of its support, and its singular factor $s^{n-1}$ ($n<1$) is removed by the substitution $v=s^n$, with the integral split at every decade of $s$ near the end of the support, where a very small $n$ spreads its mass over many decades; otherwise both densities are centred and the integration variable is that of the narrower one. The mode of the integrand is located by Newton steps, and the integral is computed by adaptive quadrature (relative tolerance $10^{-12}$) on nodes at the mode and at the scales of both densities. The route is exact up to that quadrature error; it does not use the saddlepoint or Gaussian approximations of the stabilized density.

**Accuracy at large shapes.** The reference is the same convolution evaluated in `mpmath` with $30 + 2\log_{10}(p+n)$ digits, at least 60, with the variable measured from the end of the support so that mass next to a singular endpoint is resolved; it uses no closed form and no double-precision arithmetic. At 60 random points with shapes between 0.03 and 300 it agrees with the exact density to 1.6e-12. The test draws 1,200 points with the larger shape log-uniform on $[10^{5},10^{22}]$ (a quarter on $[10^{4.5},10^{5.5}]$, around the switch), the other shape below 1 (down to $10^{-6}$), between 1 and $10^3$, or above $10^3$, $\sigma_p,\sigma_n$ log-uniform on $[10^{-5},2]$, and the innovation a standard normal draw times one (60%) or five (40%) conditional standard deviations. Errors are per observation.

| Larger shape | Points | Exact density: max error | Closed form alone: max error |
| --- | ---: | ---: | ---: |
| below $10^5$ (closed form) | 161 | 3.9e-10 | 3.9e-10 |
| $10^{5}$ to $10^{6}$ | 175 | 3.0e-09 | 3.5e-09 |
| $10^{6}$ to $10^{8}$ | 84 | 1.1e-09 | 2.4e-07 |
| $10^{8}$ to $10^{10}$ | 101 | 5.0e-09 | 4.1e-05 |
| $10^{10}$ to $10^{14}$ | 192 | 4.5e-09 | 5.2e-01 |
| $10^{14}$ to $10^{22}$ | 487 | 4.9e-09 | 107,479,014 |

Above the switch the exact density is accurate to 5.0e-09 at all 1,039 points; the closed form alone would be off by up to 4.1e-05 below shape $10^{10}$, 5.2e-01 below $10^{14}$, and 107,479,014 beyond. Below the switch the two coincide.

## Accuracy

The reference is the convolution integral of the two gamma densities, evaluated by tanh-sinh quadrature in 40-digit arithmetic and split at the integrand's mode and scale points; it uses no hypergeometric function. The tests use the inputs of the earlier density tests: the ARX(1,1) OLS residuals for 1969Q2–2022Q4 (215 observations), the five fixed BadGood parameter sets, the variance-preserving threshold path, and the stored BadGood rows with implausibly large likelihoods. Errors are absolute errors in the log likelihood (the sum over the 215 observations) unless stated otherwise.

**Fixed-shape parameter sets**

| Parameter set | Reference | Exact | Stabilized | Numerical 50000 | Exact err. | Stabilized err. | Numerical err. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| $p$ q05, $n$ median | -214.162839 | -214.162839 | -214.162839 | -214.160080 | 0 | 3.1e-10 | 2.8e-03 |
| $p$ median, $n$ median | -188.957117 | -188.957117 | -188.957117 | -188.954400 | 2.8e-14 | 3.5e-10 | 2.7e-03 |
| $p$ q95, $n$ median | -194.340481 | -194.340481 | -194.340481 | -194.347495 | 1.1e-13 | 1.3e-12 | 7.0e-03 |
| $p$ median, $n$ q05 | -212.877473 | -212.877473 | -212.877473 | -212.904257 | 2.0e-13 | 5.9e-10 | 2.7e-02 |
| $p$ median, $n$ q95 | -235.887717 | -235.887717 | -235.887717 | -235.885265 | 0 | 4.4e-11 | 2.5e-03 |

At moderate shapes both densities are accurate; the exact density is closer to the reference by up to four digits. Numerical integration on a 50,000-point grid is still off in the third decimal.

**Threshold experiment.** The variance-preserving rescaling $p_t(c) = c\,p_t$, $n_t(c)=c\,n_t$, $\sigma_p(c) = \sigma_p/\sqrt{c}$, $\sigma_n(c) = \sigma_n/\sqrt{c}$ of the seed 45, draw 25, ARX(2,1) BadGood path holds the conditional variance fixed while the shapes grow, so the BEGE distribution approaches the Gaussian. The path is extended to $c=20$ (median total shape 3,898).

| $c$ | Med. total shape | Reference | Exact | Stabilized | Earlier closed form | Saddlepoint | Gaussian | Exact err. | Stabilized err. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1 | 19.5 | -728.2549 | -728.2549 | -728.2549 | -728.2549 | -727.1415 | -720.5045 | 1.1e-13 | 5.3e-09 |
| 0.2 | 39.0 | -725.7835 | -725.7835 | -725.7835 | -725.7835 | -725.3067 | -720.5045 | 1.9e-12 | 1.1e-08 |
| 0.4 | 78.0 | -724.0184 | -724.0184 | -724.0388 | -724.0184 | -723.9614 | -720.5045 | 1.1e-13 | 2.0e-02 |
| 0.8 | 155.9 | -722.6555 | -722.6555 | -722.6530 | -722.6555 | -722.9801 | -720.5045 | 1.9e-11 | 2.5e-03 |
| 0.9 | 175.4 | -722.5327 | -722.5327 | -722.5294 | 360.9067 | -722.8424 | -720.5045 | 5.1e-12 | 3.3e-03 |
| 1.0 | 194.9 | -722.4380 | -722.4380 | -722.4342 | 3980.1301 | -722.7255 | -720.5045 | 2.1e-11 | 3.9e-03 |
| 1.1 | 214.4 | -722.3599 | -722.3599 | -722.3558 | -14800.8613 | -722.6246 | -720.5045 | 1.1e-11 | 4.1e-03 |
| 1.2 | 233.9 | -722.2927 | -722.2927 | -722.2885 | -18957.8317 | -722.5364 | -720.5045 | 7.4e-12 | 4.3e-03 |
| 1.4 | 272.9 | -722.1808 | -722.1808 | -722.1765 | -22494.3971 | -722.3887 | -720.5045 | 2.3e-11 | 4.4e-03 |
| 2.0 | 389.8 | -721.9450 | -721.9450 | -721.9408 | -32485.3736 | -722.0858 | -720.5045 | 3.1e-11 | 4.1e-03 |
| 3.0 | 584.7 | -721.7072 | -721.7072 | -721.7040 | -48910.0724 | -721.7988 | -720.5045 | 2.8e-11 | 3.2e-03 |
| 5.0 | 974.5 | -721.4529 | -721.4529 | -721.4503 | -81642.9703 | -721.5090 | -720.5045 | 2.9e-11 | 2.6e-03 |
| 10.0 | 1948.9 | -721.1851 | -721.1851 | -721.1840 | -163545.2364 | -721.2157 | -720.5045 | 4.1e-11 | 1.2e-03 |
| 20.0 | 3897.9 | -720.9909 | -720.9909 | -721.0038 | NA | -721.0076 | -720.5045 | 2.4e-10 | 1.3e-02 |

The exact density matches the reference to 2.4e-10 along the whole path and moves smoothly toward the Gaussian log likelihood. The earlier closed form fails from $c=0.9$, and the stabilized density, which switches to its saddlepoint and Gaussian approximations as the shapes grow, is off by 8.4e-04 to 2.0e-02 once the median total shape exceeds 50.

**Stored BadGood rows.** Earlier production runs stored implausibly large log likelihoods for these BadGood parameter vectors; the table recomputes them on the same residuals.

| Mean | Seed | Draw | Stored | Reference | Exact | Stabilized | Exact err. | Stabilized err. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ARX(2,1) | 45 | 25 | 4920.7089 | -722.4380 | -722.4380 | -722.4342 | 2.1e-11 | 3.9e-03 |
| SPF forecast | 29 | 31 | 4846.4315 | -770.6406 | -770.6406 | -770.7119 | 2.6e-12 | 7.1e-02 |
| ARX(2,1) | 15 | 3 | 3098.3394 | -599.0404 | -599.0404 | -599.0093 | 9.1e-12 | 3.1e-02 |
| ARX(2,2) | 35 | 31 | 2892.0304 | -734.5040 | -734.5040 | -734.4489 | 1.9e-11 | 5.5e-02 |
| ARX(1,1) | 20 | 14 | 1330.8412 | -590.1553 | -590.1553 | -590.1301 | 1.3e-11 | 2.5e-02 |
| ARX(2,1) | 41 | 2 | 1113.7517 | -684.8619 | -684.8619 | -684.6683 | 1.9e-11 | 1.9e-01 |
| ARX(1,1) | 13 | 32 | 846.3034 | -694.3271 | -694.3271 | -694.3325 | 1.2e-11 | 5.4e-03 |
| SPF forecast | 1 | 9 | 651.3535 | -561.6110 | -561.6110 | -561.1096 | 9.3e-12 | 5.0e-01 |

The exact density reproduces the reference to 2.1e-11; the stabilized density is off by up to 0.50. The stored values were numerical failures of the earlier closed form.

**Random tests.** The stress test draws 3,000 points with $p,n$ log-uniform on $[10^{-4},10^4]$, $\sigma_p,\sigma_n$ log-uniform on $[10^{-3},2]$, and a standardized residual uniform on $[-5,5]$ (75%) or $[-40,40]$ (25%). The extreme scan draws 20,000 points with $p,n$ log-uniform on $[10^{-6},10^{10}]$, $\sigma_p,\sigma_n$ log-uniform on the estimation bounds $[10^{-5},2]$, and a standardized residual uniform on $[-5,5]$ (70%) or $[-60,60]$ (30%). Errors are per observation.

| Points | Count | Exact: nonfinite | Exact: max error | Stabilized: max error |
| --- | ---: | ---: | ---: | ---: |
| Points of the tests above | 15,719 | 0 | 1.1e-11 | 1.4e-02 |
| Random stress test | 3,000 | 0 | 2.9e-11 | 432 |
| Extreme scan, $\max(p,n)<10^5$ | 9,480 | 0 | 3.7e-09 | --- |
| Extreme scan, $\max(p,n)\ge10^5$ | 10,520 | 0 | 1.2e-10 | --- |

Below a total shape of 40 the stabilized density is accurate (largest error 6.1e-07); above it, its errors exceed 0.01 at 369 of the 3,000 stress points. The exact density is finite everywhere. In the extreme scan its error is at most 3.7e-09 below the switch at $\max(p,n)=10^5$, the rounding error of the closed form, and at most 1.2e-10 above it, where the convolution route of the Large Shapes section is used.

## Evaluation Speed

Median time per 215-observation log likelihood, both densities called through the estimation code in the same process on one grid node:

| Input | Med. total shape | Exact (ms) | Stabilized (ms) |
| --- | ---: | ---: | ---: |
| Fixed set: $p$ q05, $n$ median | 1.8 | 1.83 | 0.38 |
| Fixed set: $p$ median, $n$ median | 3.1 | 0.76 | 0.62 |
| Fixed set: $p$ q95, $n$ median | 6.8 | 0.49 | 0.51 |
| Fixed set: $p$ median, $n$ q05 | 2.9 | 0.51 | 0.49 |
| Fixed set: $p$ median, $n$ q95 | 5.6 | 0.53 | 0.85 |
| Threshold path, $c=0.4$ | 78.0 | 0.70 | 233.45 |
| Threshold path, $c=1$ | 194.9 | 6.68 | 965.30 |
| Threshold path, $c=2$ | 389.8 | 6.52 | 1.58 |
| Threshold path, $c=20$ | 3897.9 | 6.51 | 0.96 |
| Stored row ARX(2,1), seed 45, draw 25 | 194.9 | 6.54 | 969.82 |

At the fixed parameter sets the two densities take about one millisecond. At median total shapes of 78–195 the stabilized density calls 35-digit `mpmath` for many observations and is two orders of magnitude slower; at 390 and above it uses its cheap saddlepoint and Gaussian formulas and is faster than the exact density, which still evaluates the closed form.

CPU hours of the full random searches (10 jobs × 40 draws × 25 starts for every mean process searched, including the two pure autoregressive means that the report does not show), from the grid's accounting records of the seed jobs whose output makes up each search:

| Specification | Quarterly: stabilized | Quarterly: exact | Ratio | Monthly: stabilized | Monthly: exact | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant BEGE | 23 | 41 | 1.8 | 110 | 150 | 1.4 |
| Symmetric BEGE | 163 | 34 | 0.2 | 654 | 86 | 0.1 |
| BadGood BEGE | 159 | 53 | 0.3 | 403 | 92 | 0.2 |
| Inflation-Deflation BEGE | 191 | 112 | 0.6 | 572 | 473 | 0.8 |
| Full BEGE | 190 | 50 | 0.3 | 573 | 130 | 0.2 |
| Constant-p BEGE | 69 | 48 | 0.7 | 260 | 75 | 0.3 |
| Constant-n BEGE | 134 | 26 | 0.2 | 301 | 64 | 0.2 |
| BEGE-EGARCH | 60 | 69 | 1.2 | 92 | 162 | 1.8 |
| Symmetric-p BEGE | 177 | 57 | 0.3 | 484 | 97 | 0.2 |
| Positive-only-p BEGE | 198 | 71 | 0.4 | 613 | 96 | 0.2 |
| **All** | 1,364 | 561 | 0.4 | 4,062 | 1,424 | 0.4 |

In total the exact-density searches took 1,986 CPU hours against 5,426 for the stabilized searches (0.4 times as much; 0.1 to 1.8 times by specification and frequency). The comparison is approximate: the stabilized searches ran in November as a six-mean job and a later Zero-mean job per seed, the exact searches as one seven-mean job per seed, both on a mix of grid nodes, and the times include process start-up and compilation. For BEGE-EGARCH the exact-density figures are those of the reported search; the discarded first search is not included.

## Effect on the Estimates

The exact-density searches repeat the stabilized searches, with the same 10 jobs × 40 draws × 25 starts per specification and mean process, the same seeds and therefore the same starting points, the same bounds, stability restrictions and admissibility checks; apart from BEGE-EGARCH, only the density differs.

**Variance band.** The implied conditional variance $\sigma_p^2 p_t + \sigma_n^2 n_t$ must stay between $10^{-5}$ and $10^{5}$ times the sample variance of the model's residuals at every date. Every collection checks the band, under both densities, and every BEGE estimator now also imposes it during estimation, as a penalty. Of the searches compared here, only the exact BEGE-EGARCH search ran with the penalty. The band binds for no estimate of any stabilized search or of the other exact searches, so those searches were not repeated. The first exact BEGE-EGARCH search, run without the band and before the large-shape route existed, ended at the log-shape cap (see Large Shapes) and was discarded. Because the reported exact BEGE-EGARCH search imposes the band, it differs from the stabilized BEGE-EGARCH search in this respect as well; none of the stabilized BEGE-EGARCH estimates violates the band.

For each reported specification and mean process, the tables give the best admissible log likelihood of the stabilized search, the exact density's log likelihood at that same estimate, and the best admissible log likelihood of the exact search. The gain is the exact search's value minus the exact density at the stabilized estimate: a positive gain means the exact search found a better optimum of the exact likelihood. The last column is "same" when the exact search selected the estimate from the same seed and draw.

**Quarterly (230 observations)**

| Specification | Mean | Stabilized search, stabilized density | Same estimate, exact density | Exact search | Gain | Exact-search seed/draw |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Constant BEGE | Zero | -317.1832 | -317.1832 | -317.1835 | -0.0003 | 2/7 |
| Constant BEGE | SPF forecast | -206.4806 | -206.4806 | -206.4806 | 0.0000 | 7/5 |
| Constant BEGE | ARX(1,1) | -191.3967 | -191.3967 | -191.3967 | 0.0000 | 8/8 |
| Constant BEGE | ARX(2,1) | -188.3045 | -188.3045 | -188.3045 | 0.0000 | 5/18 |
| Constant BEGE | ARX(2,2) | -188.2489 | -188.2489 | -188.2489 | 0.0000 | 7/21 |
| Symmetric BEGE | Zero | -268.5233 | -267.7272 | -267.9091 | -0.1818 | 5/24 |
| Symmetric BEGE | SPF forecast | -181.9584 | -181.7451 | -181.3942 | 0.3509 | 7/32 |
| Symmetric BEGE | ARX(1,1) | -175.4103 | -175.4103 | -175.4103 | 0.0000 | 2/28 |
| Symmetric BEGE | ARX(2,1) | -174.1276 | -174.1276 | -174.1276 | 0.0000 | 9/38 |
| Symmetric BEGE | ARX(2,2) | -174.0997 | -174.0997 | -174.0997 | 0.0000 | 7/3 |
| BadGood BEGE | Zero | -264.2975 | -264.2975 | -264.9082 | -0.6107 | 5/32 |
| BadGood BEGE | SPF forecast | -184.0884 | -184.0626 | -184.0292 | 0.0334 | 9/7 |
| BadGood BEGE | ARX(1,1) | -176.4570 | -176.4570 | -176.4566 | 0.0005 | 4/1 |
| BadGood BEGE | ARX(2,1) | -173.1956 | -173.1956 | -173.1956 | 0.0000 | 5/2 |
| BadGood BEGE | ARX(2,2) | -171.7231 | -171.7231 | -171.6758 | 0.0473 | 3/13 |
| Inflation/Deflation BEGE | Zero | -271.5814 | -271.5693 | -267.8318 | 3.7375 | 5/33 |
| Inflation/Deflation BEGE | SPF forecast | -183.5131 | -183.2527 | -183.1864 | 0.0663 | 7/18 |
| Inflation/Deflation BEGE | ARX(1,1) | -176.3213 | -176.2966 | -176.2517 | 0.0449 | 3/16 |
| Inflation/Deflation BEGE | ARX(2,1) | -173.8501 | -173.8472 | -173.8393 | 0.0079 | 8/34 |
| Inflation/Deflation BEGE | ARX(2,2) | -173.8289 | -173.8265 | -173.8199 | 0.0066 | 8/12 |
| Constant-p Full BEGE | Zero | -251.3180 | -251.3180 | -251.2041 | 0.1139 | 1/30 |
| Constant-p Full BEGE | SPF forecast | -180.4898 | -180.4898 | -180.4898 | 0.0000 | 3/25 |
| Constant-p Full BEGE | ARX(1,1) | -173.5656 | -173.5656 | -173.5655 | 0.0000 | 2/13 |
| Constant-p Full BEGE | ARX(2,1) | -172.9559 | -172.9559 | -172.9558 | 0.0000 | 6/31 |
| Constant-p Full BEGE | ARX(2,2) | -172.9488 | -172.9488 | -172.9487 | 0.0001 | 6/32 |
| Constant-n Full BEGE | Zero | -280.9596 | -280.8850 | -282.2209 | -1.3359 | 8/20 |
| Constant-n Full BEGE | SPF forecast | -184.4953 | -184.0293 | -183.9705 | 0.0587 | 4/35 |
| Constant-n Full BEGE | ARX(1,1) | -177.9403 | -177.9096 | -177.8556 | 0.0540 | 7/17 |
| Constant-n Full BEGE | ARX(2,1) | -176.6989 | -176.6962 | -176.6906 | 0.0056 | 9/26 |
| Constant-n Full BEGE | ARX(2,2) | -176.6814 | -176.6790 | -176.6741 | 0.0049 | 5/29 |
| Full BEGE | Zero | -247.9010 | -247.9010 | -248.0116 | -0.1106 | 3/18 |
| Full BEGE | SPF forecast | -178.5527 | -178.5527 | -177.9250 | 0.6277 | 4/28 |
| Full BEGE | ARX(1,1) | -171.5869 | -171.5869 | -171.5789 | 0.0080 | 6/33 |
| Full BEGE | ARX(2,1) | -170.6852 | -170.6852 | -169.8627 | 0.8225 | 5/12 |
| Full BEGE | ARX(2,2) | -168.9699 | -168.9699 | -168.9796 | -0.0097 | 3/36 |
| BEGE-EGARCH | Zero | -237.5217 | -237.5217 | -239.8116 | -2.2899 | 2/27 |
| BEGE-EGARCH | SPF forecast | -175.4384 | -175.4384 | -174.0304 | 1.4080 | 3/33 |
| BEGE-EGARCH | ARX(1,1) | -167.3416 | -167.3416 | -167.9694 | -0.6278 | 9/37 |
| BEGE-EGARCH | ARX(2,1) | -167.6026 | -167.6026 | -168.5764 | -0.9738 | 2/31 |
| BEGE-EGARCH | ARX(2,2) | -169.7827 | -169.7827 | -168.2715 | 1.5113 | 3/17 |

Evaluating the stabilized estimates with the exact density moves 13 of 40 log likelihoods by more than 0.001 (at most 0.7961). The exact search improves on the stabilized estimate by more than 0.001 in 18 pairs (at most 3.7375, Inflation/Deflation BEGE with the Zero mean) and falls short of it by more than 0.001 in 8 (at most 2.2899, BEGE-EGARCH with the Zero mean). Where it falls short, the stabilized estimate is itself an admissible point of the exact likelihood with the higher value, so the shortfall comes from the search: from the same starting points the optimizer follows a different path when the density differs, and in the BEGE-EGARCH search (3 of these pairs) the band penalty also rejects some trial points. Taking the better of the two estimates for every pair leaves every selection below unchanged.

**Selected models (quarterly)**

| Criterion | Stabilized density | Exact density |
| --- | --- | --- |
| AIC | BEGE-EGARCH, ARX(1,1) | BEGE-EGARCH, ARX(1,1) |
| BIC | Constant-p Full BEGE, SPF forecast | Constant-p Full BEGE, SPF forecast |

**Monthly (692 observations)**

| Specification | Mean | Stabilized search, stabilized density | Same estimate, exact density | Exact search | Gain | Exact-search seed/draw |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Constant BEGE | Zero | -226.4295 | -226.4295 | -226.4227 | 0.0068 | 5/40 |
| Constant BEGE | SPF forecast | -27.1678 | -27.1678 | -27.1678 | 0.0000 | 8/28 |
| Constant BEGE | ARX(1,1) | 60.4353 | 60.4353 | 60.4353 | 0.0000 | 2/32 |
| Constant BEGE | ARX(2,1) | 60.7418 | 60.7418 | 60.7418 | 0.0000 | 4/5 |
| Constant BEGE | ARX(2,2) | 60.9996 | 60.9996 | 60.9996 | 0.0000 | 9/26 |
| Symmetric BEGE | Zero | -128.5816 | -127.9836 | -124.9371 | 3.0465 | 1/29 |
| Symmetric BEGE | SPF forecast | 44.0557 | 44.3771 | 44.4695 | 0.0924 | 6/33 |
| Symmetric BEGE | ARX(1,1) | 104.2258 | 104.2485 | 104.2489 | 0.0003 | 1/18 |
| Symmetric BEGE | ARX(2,1) | 105.1415 | 105.1644 | 105.1647 | 0.0003 | 2/6 |
| Symmetric BEGE | ARX(2,2) | 105.3633 | 105.3859 | 105.3861 | 0.0002 | 5/23 |
| BadGood BEGE | Zero | -113.9169 | -113.5225 | -112.8963 | 0.6262 | 9/17 |
| BadGood BEGE | SPF forecast | 45.2233 | 45.3570 | 45.3754 | 0.0184 | 9/39 |
| BadGood BEGE | ARX(1,1) | 102.7542 | 102.7542 | 102.7545 | 0.0004 | 10/31 |
| BadGood BEGE | ARX(2,1) | 103.3870 | 103.3870 | 103.3871 | 0.0001 | 5/30 |
| BadGood BEGE | ARX(2,2) | 103.7101 | 103.7101 | 103.7144 | 0.0043 | 7/27 |
| Inflation/Deflation BEGE | Zero | -121.1412 | -120.9175 | -120.6986 | 0.2189 | 4/30 |
| Inflation/Deflation BEGE | SPF forecast | 33.3299 | 33.3596 | 33.4754 | 0.1158 | 4/18 |
| Inflation/Deflation BEGE | ARX(1,1) | 100.6411 | 100.6814 | 100.6819 | 0.0005 | 3/16 |
| Inflation/Deflation BEGE | ARX(2,1) | 101.6400 | 101.6826 | 101.6830 | 0.0004 | 6/25 |
| Inflation/Deflation BEGE | ARX(2,2) | 101.9370 | 101.9780 | 101.9793 | 0.0013 | 7/20 |
| Constant-p Full BEGE | Zero | -106.6285 | -106.6285 | -106.6285 | 0.0000 | 9/2 |
| Constant-p Full BEGE | SPF forecast | 40.1667 | 40.1667 | 40.1669 | 0.0002 | 9/16 |
| Constant-p Full BEGE | ARX(1,1) | 103.0246 | 103.0246 | 103.0251 | 0.0004 | 1/2 |
| Constant-p Full BEGE | ARX(2,1) | 103.7032 | 103.7032 | 103.7037 | 0.0005 | 1/8 |
| Constant-p Full BEGE | ARX(2,2) | 104.2254 | 104.2254 | 104.2302 | 0.0048 | 9/2 |
| Constant-n Full BEGE | Zero | -141.7604 | -139.4134 | -137.2640 | 2.1494 | 8/19 |
| Constant-n Full BEGE | SPF forecast | 28.7195 | 29.2838 | 30.1344 | 0.8506 | 7/8 |
| Constant-n Full BEGE | ARX(1,1) | 93.4747 | 93.5122 | 93.5146 | 0.0024 | 2/8 |
| Constant-n Full BEGE | ARX(2,1) | 94.5068 | 94.5446 | 94.5459 | 0.0013 | 7/19 |
| Constant-n Full BEGE | ARX(2,2) | 94.7731 | 94.8122 | 94.8143 | 0.0021 | 3/25 |
| Full BEGE | Zero | -84.9362 | -84.9110 | -84.8911 | 0.0199 | 6/26 |
| Full BEGE | SPF forecast | 57.9923 | 57.9985 | 58.0033 | 0.0048 | 2/1 |
| Full BEGE | ARX(1,1) | 106.7472 | 106.7472 | 106.7475 | 0.0003 | 5/20 |
| Full BEGE | ARX(2,1) | 107.5103 | 107.5103 | 107.5105 | 0.0002 | 6/25 |
| Full BEGE | ARX(2,2) | 108.0682 | 108.0682 | 108.0695 | 0.0013 | 5/8 |
| BEGE-EGARCH | Zero | -36.8595 | -36.4923 | -36.4631 | 0.0292 | 7/36 |
| BEGE-EGARCH | SPF forecast | 61.9981 | 61.9987 | 62.2788 | 0.2801 | 10/2 |
| BEGE-EGARCH | ARX(1,1) | 106.0281 | 106.0294 | 106.0442 | 0.0148 | 8/13 |
| BEGE-EGARCH | ARX(2,1) | 106.6195 | 106.6197 | 106.6281 | 0.0084 | 3/27 |
| BEGE-EGARCH | ARX(2,2) | 106.9987 | 106.9987 | 107.1597 | 0.1610 | 7/40 |

Evaluating the stabilized estimates with the exact density moves 21 of 40 log likelihoods by more than 0.001 (at most 2.3470). The exact search improves on the stabilized estimate by more than 0.001 in 23 pairs (at most 3.0465, Symmetric BEGE with the Zero mean).

**Selected models (monthly)**

| Criterion | Stabilized density | Exact density |
| --- | --- | --- |
| AIC | Symmetric BEGE, ARX(1,1) | Symmetric BEGE, ARX(1,1) |
| BIC | Symmetric BEGE, ARX(1,1) | Symmetric BEGE, ARX(1,1) |
