```{raw:typst}
#set page(margin: auto)
```

# Test of the New BEGE Density Method (`bege_current`)

This note tests the BEGE density code in `BEGE_GARCH/BEGE_Density/Justin_Code` (package `bege_current`, version 1.0.0) against the evaluators compared in the BEGE Density section of the report (`BEGE_GARCH/BEGE_Density/BEGE_Density.md`). It reruns that section's tests, adds a high-precision reference, a random stress test, a gradient check, an estimation comparison, and a rescoring of the committed BEGE results. Everything here lives in `new_method_test/`, except the project's fixed copy of the density (`BEGE_GARCH/BEGE_Density/BEGE_density_exact.py`, see The Project's Fixed Copy). No data was changed.

**Status (2026-12-21).** After these tests the user made the project's fixed copy the default density, re-estimated every BEGE specification with it, and replaced the BEGE results and the report with the exact-density ones; every BEGE estimator also imposes the variance band during estimation. In this note, *committed results* are the earlier stabilized-density results that the tests examined (git commit `6d826e4`, archived in `Archive/StabilizedDensity_20261221`). The paired comparison of the two searches is in `BEGE_GARCH/BEGE_Density/BEGE_Density_Exact.md`.

## Verdict

- **The new density is better, and by a wide margin, on accuracy.** It matched a 40-digit reference at all 15,719 evaluations in the report's own tests (largest error 2.1e-10 in log density) and at 2,988 of 3,000 random stress points (largest error 8.8e-11). The current stabilized density is off by up to 1.4e-02 per observation on the report's tests, which adds up to 0.50 in one stored row's log likelihood, and by up to 432 at one stress point, because its saddlepoint and Gaussian substitutes are approximations, not the BEGE density.
- **It fails safely.** At 12 stress points with total shape 1,291–16,435 it returns NaN instead of a number. These are false alarms: the value it computed and then rejected was within 1.8e-11 of the reference at all of them, but its accuracy checks are stricter than double precision allows at these magnitudes (see the stress test). The project's estimates never reach these shapes, but an optimizer can, so callers must treat NaN as a rejected point.
- **The saddlepoint guard is no longer needed.** The large-shape failures that motivated the stabilized rule are failures of `scipy`/`mpmath` `hyperu`, not of the closed form. The new code evaluates the closed form accurately wherever it returns a value, at shapes up to 10,000, so the 40/50–80/500 thresholds and their approximation error (up to 0.021 in log L and 0.25 in its slope inside the blend band) go away.
- **Speed depends on the shapes.** At the report's fixed parameter sets the new density takes 1.0–1.3 ms per 215-observation likelihood against 1.2–2.2 ms for the stabilized density, except one set where 2 observations need its quadrature fallback (8.2 ms). At median total shapes of 78–195, where the stabilized density calls `mpmath`, the new density is 55 to 396 times as fast. At median total shapes of 390 and above, where the stabilized density uses its cheap saddlepoint and Gaussian formulas, the new density is 4 to 14 times slower.
- **The analytical score is exact but does not pay off with SLSQP.** The partial derivatives match high-precision differences to about 1e-11. In a 128-start Full BEGE estimation the score-based search found the same best likelihood as finite differences but used 11 times the CPU time, because the parameter bounds allow shapes at which the new code must fall back to numerical integration. The best use of the new code right now is the density value with the existing finite-difference SLSQP search.
- **The shipped estimator (`estimate_bege`) does not follow the project's BEGE conventions** (bounds, stability constraint, initial shape state), so its estimates are not comparable with the committed results. Use the density, not the estimator.
- **The committed model selections do not change.** Rescoring the top 10 estimates of every reported BEGE specification and mean (1,120 estimates) with the new density moves 45 of 112 best log likelihoods by more than 0.001 (largest 2.35), but every AIC and BIC selection stays the same at both frequencies.

**Recommendation.** Replace the stabilized density with the new density for likelihood evaluation and for rescoring at the collection stage, keeping the project's bounds, stability constraint, initial state, and SLSQP with finite differences. Treat a NaN log density as an infeasible point. Rescoring alone leaves the current selections unchanged and moves the reported log likelihoods of the affected models by up to 2.35; a re-estimation with the new density could still move the optima of those models, so whether to rerun the searches is a separate decision. (These were proposals when written; see Status above for what was adopted.)

## The Project's Fixed Copy (2026-12-20; item 5 added 2026-12-21)

At the user's request, `BEGE_GARCH/BEGE_Density/BEGE_density_exact.py` is a copy of the package's `density.py` with the changes below; the package in `Justin_Code` is unchanged, and `bege_current_fix.patch` lists every difference. `BEGE_density.BEGE_log_density` returns this density, the default since 2026-12-21, unless the environment variable `BEGE_DENSITY=stabilized` is set, so one setting switches every likelihood, collection check and standard error of a run.

1. **Rounding-aware certificate.** The asymptotic expansion is accepted when its recurrence residual is below $\max(5\times10^{-13},\ 8\epsilon\max|\log U|)$, the rule tested above. The first-omitted-term check is unchanged.
2. **Narrow peaks.** The package's terminal integral splits the line only at the saddle point $s_0$ of its integrand. When the peak is much narrower than the first quadrature nodes (width below about $10^{-3}$ in $s=\log t$, which occurs for shapes in the hundreds of millions), every node sees a negligible value and the rule returns a far too small, finite value with a small error estimate, without a warning: two points of the extreme scan below were wrong by 108 and 63. The copy integrates a peak narrower than 0.02 on windows $s_0\pm 2^k w$ scaled to the curvature width $w$, and checks every accepted package integral against an exact lower bound: the integrand increases up to $s_0$ and decreases after it, so the integral is at least $w\,(f(s_0-w)+f(s_0+w))$.
3. **Terminal fallbacks.** If the package's integral fails its own error check or the bound, the windowed integral is used (its slowly decaying left tail mapped to a bounded integrand on $(0,1]$), accepted when its error estimate is below $\max(10^{-10},\ 64\epsilon\cdot\text{scale})$ relative, where the scale is the size of the terms of the log integrand; then the same integral in 30-digit (or wider) `mpmath` arithmetic on finite intervals. The package returned NaN in these cases.
4. **Compiled integrands.** The positive integrals evaluate their integrand in compiled code (a numba `cfunc` passed to `quad` as a `LowLevelCallable`) with the same expressions in the same order, so QUADPACK runs the same rule. Each integral is about 20 times faster, which matters when an optimizer explores very small shapes: there many points take the integral route, and the first exact-density Constant BEGE search spent most of its time in the Python integrand. Floating-point overflow inside the integral route, whose limit is the correct value, is silenced instead of writing a numpy warning per evaluation to the job logs.
5. **Large shapes.** The closed form adds terms of size $(p+n)\ln(p+n)$ that cancel to a log density of order one, so its rounding error is about $\epsilon(p+n)\ln(p+n)$ and it carries no information near shape $10^{21}$, which the BEGE-EGARCH log-shape recursion reaches (the first exact-density BEGE-EGARCH search reported log likelihoods of order $10^{10}$ there and was discarded). When $\max(p,n)\ge10^5$ the copy integrates the gamma convolution $f(u)=\sigma_n^{-1}\int g_p(p+t)\,g_n(n+(\sigma_p t-u)/\sigma_n)\,dt$ instead, with each large-shape gamma density in centred coordinates (Stirling remainder and $\ln(1+w)-w$) so that no term is larger than the result; a small partner shape keeps its own coordinate from the end of its support, where $v=s^n$ removes the singular factor of $n<1$ and the integral is split at every decade of $s$, because for very small $n$ the mass spreads over many decades. `test_large_shapes.py` checks it against a 60-digit `mpmath` convolution (`large_shape_reference.py`).

Large-shape check: the reference agrees with the exact density to 1.6e-12 at 60 points with moderate shapes. At 1,039 random points with the larger shape between $10^5$ and $10^{22}$ (partner shapes from $10^{-6}$ to $10^{22}$, scales from $10^{-5}$ to 2) the copy is within 5.0e-09 of it (no NaN), while the closed form alone is off by up to 3.5e-09 for shapes 1e+05 to 1e+06, 2.4e-07 for shapes 1e+06 to 1e+08, 4.1e-05 for shapes 1e+08 to 1e+10, 5.2e-01 for shapes 1e+10 to 1e+14, 1.1e+08 for shapes 1e+14 to 1e+22.

Evaluated in the same process as the package (`compare_fixed_with_package.py`), the copy returns the package's value to the last bit at 18,315 of the 18,719 test points. The other 12 are the former NaN values, and 392 values changed (none of these test points has a shape of $10^5$ or more, so item 5 does not apply). At 347 points (313 on the threshold path and 34 in the stress test, total shapes 476 to 10,330) the asymptotic expansion now passes the rounding-aware certificate instead of falling back to the recurrence or the integral: their largest error falls from 2.1e-10 to 1.8e-11 (23 of them become worse, by at most 1.5e-11). At 45 points both use the integral, and the values differ by rounding only (at most 1.4e-14) because the copy evaluates the integrand in compiled code. Numba compiles for the host processor, so values can also differ by about 1e-11 between grid nodes with different processors.

Accuracy against the 40-digit reference (absolute error in the pointwise log density):

| Points | Count | Package: NaN | Package: max error | Fixed copy: NaN | Fixed copy: max error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Report's tests | 15,719 | 0 | 2.1e-10 | 0 | 1.1e-11 |
| Stress test | 3,000 | 12 | 8.8e-11 | 0 | 2.9e-11 |

**Extreme-domain scan** (`test_fixed_density.py`). 20,000 points with $p,n$ log-uniform on $[10^{-6}, 10^{10}]$, $\sigma_p,\sigma_n$ log-uniform on the estimation bounds $[10^{-5}, 2]$, and standardized residual $z$ uniform on $[-5,5]$ (70%) or $[-60,60]$ (30%), every point compared with the 40-digit reference. There is no NaN. 64 points use the windowed integral for a narrow peak and 2 after the package integral failed; none needs `mpmath`.

| Total shape $p+n$ | Points | Convolution route | NaN | Max error | Median error | Median $\epsilon(p+n)\ln(1+p+n)$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| below $10^3$ | 6,335 | 0 | 0 | 9.3e-10 | 4.1e-15 | 6.9e-16 |
| $10^3$ to $10^5$ | 3,125 | 0 | 0 | 3.7e-09 | 7.4e-12 | 2.3e-11 |
| $10^5$ to $10^6$ | 1,841 | 1,821 | 0 | 2.3e-10 | 1.8e-15 | 9.5e-10 |
| $10^6$ to $10^8$ | 4,064 | 4,064 | 0 | 5.8e-11 | 1.8e-15 | 4.1e-08 |
| $10^8$ and above | 4,635 | 4,635 | 0 | 1.8e-12 | 1.8e-15 | 4.9e-06 |

Points with $\max(p,n)<10^5$ use the closed form, whose error grows with the shapes as double-precision rounding predicts: it adds terms such as $\ln\Gamma(p)\approx p\ln p$ to reach a log density of order one to a thousand, so its rounding error is about $\epsilon(p+n)\ln(1+p+n)$. Only 3 of them exceed eight times that floor (and $10^{-9}$), all with log densities below $-10^{7}$, where 3.7e-09 is the last digit of the value. The 10,520 points with $\max(p,n)\ge10^5$ use the convolution integral of item 5; their largest error is 1.2e-10. Median time per point is 0.3 ms and the maximum 17 ms.

## What Was Compared

| Label | Code | How it evaluates the BEGE log density |
| --- | --- | --- |
| New | `Justin_Code/src/bege_current/density.py` | Closed form with $\log U(a,b,z)$ computed by route: small-parameter series, uniform asymptotic expansion, or a Temme/Miller–Wronskian recurrence. Each route's answer is checked by a recurrence residual; a point that fails the check, or sits near $a,b\to 0$ or $b\approx a$, falls back to adaptive quadrature of a positive integral. Returns NaN rather than an unchecked value. Analytical partials in $u,p,n,\sigma_p,\sigma_n$. |
| Stabilized (current) | `BEGE_density.py` | Closed form with `scipy.special.hyperu`, switching to 35-digit `mpmath.hyperu` when $a > 50$ or $b \ge 40$; saddlepoint guard from total shape 40, blend 50–80, saddlepoint used directly when $\max(p,n) \ge 180$, Gaussian density above total shape 500 when skewness and excess kurtosis are below 0.03. |
| Old closed-form | `BEGE_density_Justin.py` | The report's "Justin's closed-form": `scipy` `hyperu`, with 25-digit `mpmath.hyperu` when $b \ge 40$ or `scipy` fails, and no shape cutoff. |
| Saddlepoint, Gaussian, Numerical | `BEGE_density.py`, `BEGE_density_Numerical_Integration.py` | As in the report. |
| Reference | `new_method_test/reference_density.py` | Convolution integral of the two gamma densities in 40-digit `mpmath` tanh-sinh quadrature, split at the integrand's mode and scale points. |

The tests use the report's inputs: ARX(1,1) OLS residuals for 1969Q2–2022Q4 (215 observations, 2023 vintage, read from git commit `6403755`), the five fixed parameter sets, the shape-consistency grids, the seed 45/draw 25 threshold path, the eight stored BadGood rows with large stored likelihoods, and their pointwise diagnostics. The inputs reproduce the report: the stabilized density gives the report's numbers to about 1e-10 on the fixed sets and to 1.3e-12 on the stored BadGood rows. The estimation and rescoring tests use the 2026-10-20 vintage (230 quarterly and 692 monthly observations), as the committed results do. Likelihoods are compared only within a vintage.

### Validating the reference

The reference was computed at 18,052 distinct points. Every quadrature error estimate is below 1.0e-31. Very small shapes needed a change of variable (without it the error was 5e-4 at a shape of 1e-4); after it, the reference matches a 60-digit run and an 80-digit `mpmath.hyperu` closed form. On a random 5% subset plus all pointwise rows, a 50-digit `mpmath.hyperu` closed form agrees with the reference to 1e-8 at 821 of 858 points. All 37 disagreements have total shape 349 or more, and there `mpmath.hyperu` is wrong without a warning (values up to 3678 for a log density near −3.4). At 400 digits it agrees with the reference at 34 of 37 of them, and the remaining 3 have $p \ge 3,050$. This matters for reading the report: its "Exact mpmath" column is reliable only below a total shape of about 200 (see the threshold and stored-row tables below).

## Accuracy

### Fixed-shape parameter sets

Log likelihoods over the 215 residuals:

| Parameter set | Reference | New | Stabilized | Old closed-form | Numerical 5000 | Numerical 50000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| $p$ q05, $n$ median | -214.162839 | -214.162839 | -214.162839 | -214.162839 | -214.148282 | -214.160080 |
| $p$ median, $n$ median | -188.957117 | -188.957117 | -188.957117 | -188.957117 | -189.033173 | -188.954400 |
| $p$ q95, $n$ median | -194.340481 | -194.340481 | -194.340481 | -194.340481 | -194.464527 | -194.347495 |
| $p$ median, $n$ q05 | -212.877473 | -212.877473 | -212.877473 | -212.877473 | -212.976377 | -212.904257 |
| $p$ median, $n$ q95 | -235.887717 | -235.887717 | -235.887717 | -235.887717 | -235.859932 | -235.885265 |

Absolute error against the reference:

| Parameter set | New | Stabilized | Old closed-form | Numerical 5000 | Numerical 50000 | New, max pointwise |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| $p$ q05, $n$ median | 5.7e-14 | 3.1e-10 | 3.1e-10 | 1.5e-02 | 2.8e-03 | 1.0e-14 |
| $p$ median, $n$ median | 5.7e-14 | 3.5e-10 | 3.5e-10 | 7.6e-02 | 2.7e-03 | 3.6e-15 |
| $p$ q95, $n$ median | 2.8e-13 | 1.3e-12 | 1.3e-12 | 1.2e-01 | 7.0e-03 | 7.1e-15 |
| $p$ median, $n$ q05 | 1.7e-13 | 5.9e-10 | 5.9e-10 | 9.9e-02 | 2.7e-02 | 2.0e-14 |
| $p$ median, $n$ q95 | 8.5e-14 | 4.4e-11 | 4.4e-11 | 2.8e-02 | 2.5e-03 | 2.9e-15 |

At these moderate shapes every closed form is accurate; the new method is closer by three to four digits. The numerical integrator's error (1e-2 at 5,000 grid points, 3e-3 at 50,000) shows why the report treated it as a convergence check rather than a benchmark.

### Shape-consistency grids

One shape varies over the report's grid (0.05 to 5,000) with the others at their medians. Errors are for the 215-observation log likelihood:

| Grid | Method | Max abs. log L error | Nonfinite log L | Worst grid value |
| --- | ---: | ---: | ---: | ---: |
| vary $p$ | New | 2.8e-10 | 0 | 5000 |
| vary $p$ | Stabilized | 1.3e-01 | 0 | 100 |
| vary $p$ | Old closed-form | 1.1e-09 | 0 | 5000 |
| vary $p$ | Saddlepoint | 5.8e+01 | 0 | 0.05 |
| vary $n$ | New | 1.3e-09 | 0 | 100 |
| vary $n$ | Stabilized | 1.6e-01 | 0 | 100 |
| vary $n$ | Old closed-form | 1.7e-09 | 0 | 5000 |
| vary $n$ | Saddlepoint | 4.1e+01 | 0 | 0.05 |

![Consistency error](figures/consistency_error.png)

The stabilized density is off by 0.13–0.16 in log L when one shape is near 100, where the saddlepoint blend takes over. The old closed form survives these grids because the other shape stays at its median; it breaks when both shapes are large, as on the threshold path.

### Threshold experiment

The report's variance-preserving path, extended to $c = 20$ (median total shape about 3,900):

| $c$ | Med. total shape | Reference | New | Stabilized | Old closed-form | Exact mpmath (stored) | Original cutoff (stored) | Saddlepoint | Gaussian | New err. | Stabilized err. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1000 | 19.5 | -728.2549 | -728.2549 | -728.2549 | -728.2549 | -728.2549 | -728.2549 | -727.1415 | -720.5045 | 2.3e-13 | 5.3e-09 |
| 0.2000 | 39.0 | -725.7835 | -725.7835 | -725.7835 | -725.7835 | -725.7835 | -725.7835 | -725.3067 | -720.5045 | 1.4e-12 | 1.1e-08 |
| 0.3000 | 58.5 | -724.6815 | -724.6815 | -724.6882 | -724.6815 | -724.6815 | -724.6815 | -724.4692 | -720.5045 | 1.1e-12 | 6.7e-03 |
| 0.4000 | 78.0 | -724.0184 | -724.0184 | -724.0388 | -724.0184 | -724.0184 | -724.0184 | -723.9614 | -720.5045 | 1.1e-12 | 2.0e-02 |
| 0.5000 | 97.4 | -723.5612 | -723.5612 | -723.5694 | -723.5612 | -723.5612 | -723.5612 | -723.6108 | -720.5045 | 2.5e-11 | 8.2e-03 |
| 0.6000 | 116.9 | -723.2094 | -723.2094 | -723.2117 | -723.2094 | -723.2094 | -723.2094 | -723.3498 | -720.5045 | 2.7e-11 | 2.2e-03 |
| 0.7000 | 136.4 | -722.8392 | -722.8392 | -722.8384 | -722.8392 | -722.8392 | -722.8392 | -723.1455 | -720.5045 | 1.6e-11 | 8.4e-04 |
| 0.8000 | 155.9 | -722.6555 | -722.6555 | -722.6530 | -722.6555 | -722.6555 | -722.6555 | -722.9801 | -720.5045 | 1.5e-11 | 2.5e-03 |
| 0.9000 | 175.4 | -722.5327 | -722.5327 | -722.5294 | 360.9067 | -722.5327 | -722.5327 | -722.8424 | -720.5045 | 2.2e-12 | 3.3e-03 |
| 1.0000 | 194.9 | -722.4380 | -722.4380 | -722.4342 | 3980.1301 | -722.4380 | -722.4380 | -722.7255 | -720.5045 | 1.4e-11 | 3.9e-03 |
| 1.0500 | 204.6 | -722.3973 | -722.3973 | -722.3933 | -4815.2249 | -722.3973 | -722.3973 | -722.6733 | -720.5045 | 1.8e-12 | 4.0e-03 |
| 1.1000 | 214.4 | -722.3599 | -722.3599 | -722.3558 | -14800.8613 | -1187.7835 | -1187.7835 | -722.6246 | -720.5045 | 6.1e-12 | 4.1e-03 |
| 1.1200 | 218.3 | -722.3457 | -722.3457 | -722.3415 | -16777.5997 | -1257.9631 | -1257.9631 | -722.6060 | -720.5045 | 3.8e-12 | 4.1e-03 |
| 1.1395 | 222.1 | -722.3322 | -722.3322 | -722.3280 | -17587.5403 | -94.4486 | -174.4248 | -722.5884 | -720.5045 | 6.5e-12 | 4.2e-03 |
| 1.1400 | 222.2 | -722.3319 | -722.3319 | -722.3277 | -17798.0563 | -16.3466 | -174.3385 | -722.5880 | -720.5045 | 6.4e-12 | 4.2e-03 |
| 1.1600 | 226.1 | -722.3185 | -722.3185 | -722.3143 | -18166.3481 | -3461.2594 | -1063.9578 | -722.5703 | -720.5045 | 5.7e-12 | 4.2e-03 |
| 1.2000 | 233.9 | -722.2927 | -722.2927 | -722.2885 | -18957.8317 | 3934.4808 | -1329.2867 | -722.5364 | -720.5045 | 2.0e-12 | 4.3e-03 |
| 1.4000 | 272.9 | -722.1808 | -722.1808 | -722.1765 | -22494.3971 | -11964.1461 | -1456.1356 | -722.3887 | -720.5045 | 8.2e-12 | 4.4e-03 |
| 1.6000 | 311.8 | -722.0893 | -722.0893 | -722.0850 | -25845.7525 | -12922.1402 | -793.2194 | -722.2692 | -720.5045 | 2.2e-12 | 4.3e-03 |
| 1.8000 | 350.8 | -722.0119 | -722.0119 | -722.0077 | -29204.4781 | 8749.6077 | -722.0183 | -722.1699 | -720.5045 | 4.3e-12 | 4.2e-03 |
| 2.0000 | 389.8 | -721.9450 | -721.9450 | -721.9408 | -32485.3736 | 10616.6236 | -721.9500 | -722.0858 | -720.5045 | 7.2e-12 | 4.1e-03 |
| 2.5000 | 487.2 | -721.8103 | -721.8103 | -721.8068 | -40688.9645 | NA | NA | -721.9209 | -720.5045 | 1.8e-11 | 3.5e-03 |
| 3.0000 | 584.7 | -721.7072 | -721.7072 | -721.7040 | -48910.0724 | NA | NA | -721.7988 | -720.5045 | 4.7e-12 | 3.2e-03 |
| 5.0000 | 974.5 | -721.4529 | -721.4529 | -721.4503 | -81642.9703 | NA | NA | -721.5090 | -720.5045 | 7.1e-11 | 2.6e-03 |
| 10.0000 | 1948.9 | -721.1851 | -721.1851 | -721.1840 | -163545.2364 | NA | NA | -721.2157 | -720.5045 | 2.4e-10 | 1.2e-03 |
| 20.0000 | 3897.9 | -720.9909 | -720.9909 | -721.0038 | NA | NA | NA | -721.0076 | -720.5045 | 3.5e-11 | 1.3e-02 |

![Threshold experiment](figures/threshold_error.png)

The new density matches the reference to 1e-10 along the whole path. The stabilized density is accurate up to $c = 0.2$ and then off by 8e-4 to 2e-2 for every larger $c$: the error is the saddlepoint approximation's, not a failure. The stored "Exact mpmath" column agrees with the reference up to $c = 1.05$ and is wrong from $c = 1.1$; the report attributed those values to the closed form, but they are `mpmath.hyperu` failures at the precision used. The old closed form fails from $c = 0.9$.

### Stored BadGood rows with large likelihoods

| Mean | Seed | Draw | Stored | Exact mpmath (stored) | Reference | New | Stabilized | Old closed-form | Saddlepoint | Gaussian | New err. | Stabilized err. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ARX(2,1) | 45 | 25 | 4920.7089 | -722.4380 | -722.4380 | -722.4380 | -722.4342 | 3980.1301 | -722.7255 | -720.5045 | 1.4e-11 | 3.9e-03 |
| constant | 29 | 31 | 4846.4315 | -1889.5667 | -770.6406 | -770.6406 | -770.7119 | -18798.5102 | -770.6706 | -770.2032 | 9.1e-12 | 7.1e-02 |
| ARX(2,1) | 15 | 3 | 3098.3394 | -1186.8621 | -599.0404 | -599.0404 | -599.0093 | -16446.9626 | -598.9692 | -598.1718 | 4.9e-12 | 3.1e-02 |
| ARX(2,2) | 35 | 31 | 2892.0304 | -807.8124 | -734.5040 | -734.5040 | -734.4489 | 826.8502 | -734.2511 | -730.1723 | 7.8e-12 | 5.5e-02 |
| ARX(1,1) | 20 | 14 | 1330.8412 | -584.8732 | -590.1553 | -590.1553 | -590.1301 | -2261.4770 | -590.0846 | -592.7498 | 8.9e-12 | 2.5e-02 |
| ARX(2,1) | 41 | 2 | 1113.7517 | -684.8619 | -684.8619 | -684.8619 | -684.6683 | 1113.7517 | -684.6022 | -680.7040 | 1.6e-11 | 1.9e-01 |
| ARX(1,1) | 13 | 32 | 846.3034 | -791.0434 | -694.3271 | -694.3271 | -694.3325 | 456.2701 | -694.2827 | -692.9410 | 7.6e-12 | 5.4e-03 |
| constant | 1 | 9 | 651.3535 | -1101.1363 | -561.6110 | -561.6110 | -561.1096 | -6259.8972 | -561.0324 | -561.6200 | 6.3e-12 | 5.0e-01 |

The new density reproduces the reference for all eight rows. The stabilized density is off by 0.004 to 0.50. For 6 rows the report's "Exact mpmath" value is far from the truth (for example −1,889.5667 for Constant seed 29 draw 31, whose true value is −770.6406), so those cells should not be read as exact. In the Constant seed 1 draw 9 row the Gaussian density (−561.6200) is closer to the truth than the stabilized density (−561.1096).

### Pointwise diagnostics

The six observations with the largest stored exact-versus-stabilized gaps:

| Mean | Seed | Draw | Obs. | $p_t$ | $n_t$ | Exact mpmath (stored) | Fourier (stored) | Reference | New | Stabilized | Saddlepoint | New err. | Stabilized err. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ARX(2,1) | 15 | 3 | 177 | 42.92 | 187.80 | 90.3648 | -2.8007 | -2.800727 | -2.800727 | -2.800762 | -2.800762 | 4.2e-14 | 3.5e-05 |
| ARX(2,1) | 15 | 3 | 171 | 42.94 | 189.97 | 87.2647 | -2.8051 | -2.805129 | -2.805129 | -2.805167 | -2.805167 | 5.7e-14 | 3.8e-05 |
| ARX(2,1) | 15 | 3 | 160 | 44.33 | 199.71 | 77.4285 | -2.8191 | -2.819067 | -2.819067 | -2.819141 | -2.819141 | 1.8e-13 | 7.4e-05 |
| constant | 1 | 9 | 185 | 188.83 | 17.05 | 32.6685 | -2.6503 | -2.650270 | -2.650270 | -2.647971 | -2.647971 | 3.6e-14 | 2.3e-03 |
| constant | 1 | 9 | 148 | 180.37 | 17.11 | 30.6176 | -2.6090 | -2.609025 | -2.609025 | -2.606851 | -2.606851 | 1.2e-14 | 2.2e-03 |
| constant | 1 | 9 | 85 | 174.50 | 17.04 | 28.9611 | -2.5979 | -2.597855 | -2.597855 | -2.595740 | -2.595740 | 1.4e-13 | 2.1e-03 |

The new density agrees with the stored Fourier inversion and with the reference to 1e-13. The stabilized density is accurate to 7e-5 at the first three observations but off by about 2e-3 at the last three, which the report's own Fourier column already showed.

### Random stress test

3,000 points with $p,n$ log-uniform on $[10^{-4}, 10^{4}]$, $\sigma_p,\sigma_n$ log-uniform on $[10^{-3}, 2]$, and standardized residual $z$ uniform on $[-5,5]$ (75%) or $[-40,40]$ (25%). Errors are absolute errors in the pointwise log density; nonfinite values count as errors above 0.01.

| Residual | Total shape | Points | New: max error | New: error > 0.01 | New: nonfinite | Stabilized: max error | Stabilized: error > 0.01 | Stabilized: nonfinite | Old closed-form: max error | Old closed-form: error > 0.01 | Old closed-form: nonfinite |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| \|z\| <= 5 | < 1 | 565 | 1.9e-13 | 0 | 0 | 2.1e-07 | 0 | 0 | 2.1e-07 | 0 | 0 |
| \|z\| <= 5 | 1-10 | 325 | 6.5e-13 | 0 | 0 | 6.1e-07 | 0 | 0 | 6.1e-07 | 0 | 0 |
| \|z\| <= 5 | 10-40 | 228 | 2.1e-12 | 0 | 0 | 3.8e-07 | 0 | 0 | 3.8e-07 | 0 | 0 |
| \|z\| <= 5 | 40-200 | 303 | 5.0e-12 | 0 | 0 | 3.2e+00 | 37 | 0 | 2.3e+01 | 7 | 0 |
| \|z\| <= 5 | 200-1000 | 341 | 9.1e-12 | 0 | 0 | 4.0e+00 | 33 | 0 | 9.6e+02 | 38 | 2 |
| \|z\| <= 5 | > 1000 | 570 | 8.8e-11 | 10 | 10 | 3.7e+00 | 152 | 0 | 2.9e+04 | 225 | 139 |
| \|z\| > 5 | < 1 | 171 | 6.7e-13 | 0 | 0 | 8.2e-08 | 0 | 0 | 8.2e-08 | 0 | 0 |
| \|z\| > 5 | 1-10 | 78 | 2.3e-12 | 0 | 0 | 5.2e-07 | 0 | 0 | 5.2e-07 | 0 | 0 |
| \|z\| > 5 | 10-40 | 71 | 4.5e-12 | 0 | 0 | 4.3e-10 | 0 | 0 | 4.3e-10 | 0 | 0 |
| \|z\| > 5 | 40-200 | 87 | 2.9e-11 | 0 | 0 | 3.2e+00 | 31 | 0 | 8.1e+00 | 13 | 0 |
| \|z\| > 5 | 200-1000 | 91 | 1.8e-11 | 0 | 0 | 6.0e+01 | 34 | 0 | 2.1e+02 | 42 | 1 |
| \|z\| > 5 | > 1000 | 170 | 4.2e-11 | 2 | 2 | 4.3e+02 | 82 | 0 | 4.5e+03 | 79 | 37 |

![Stress test](figures/stress_error.png)

Below a total shape of 40 the stabilized and old closed-form densities give the same values and are accurate (largest error 6.1e-07). Above 40 the stabilized density has errors above 0.01 at hundreds of points, including in the body of the distribution ($|z| \le 5$, errors up to 4.0). All 55 errors above 10 (up to 432) are points where the Gaussian substitute applies and $|z| \ge 14$, far in the tail. The old closed form produces 179 nonfinite values. The new density's only failures are the 12 NaN values.

**Why the new density returns NaN** (`nan_diagnostics.py`). All 12 NaN points have total shape of at least 1,291, and the shape that enters $U$ for that residual's sign is at least 1,124, so $|\log U|$ is between 11,947 and 119,171. Three steps fail in turn:

- The uniform asymptotic expansion gives the right value (within 1.8e-11 of the reference), but its recurrence-residual check has a fixed tolerance of 5.0e-13. That residual is rounding error proportional to $|\log U|$ (median 0.7 times machine epsilon times $|\log U|$ at these points), so the check cannot pass once $|\log U|$ is in the thousands.
- The recurrence backup needs about $p+n$ steps and is capped at 8,192; 11 points exceed the cap and 1 fails its series.
- The quadrature fallback reaches a relative error estimate of about 5e-11 to 9e-11, just above its acceptance bound of 4e-11, so it is rejected and the result is NaN.

Letting the check's tolerance grow with the magnitude, residual <= max(5e-13, 8 * eps * $|\log U|$), accepts all 12 NaN points and 78 values in total that the fixed tolerance rejects; the largest log-density error among them is 2.8e-11. The project's fixed copy applies this rule (see The Project's Fixed Copy); the package itself was not changed.

### Smoothness along the threshold path

A finer path of 381 values of $c$ in $[0.1, 2]$. The new density equals the reference here, so the plot shows the stabilized density's error and the error in the slope of log L with respect to $c$:

![Smoothness](figures/smoothness.png)

The stabilized density's error reaches 0.021 in log L and 0.25 in the slope (the true slope is about 3 to 5) in and around the 50–80 blend band. An optimizer sees this as a distorted gradient; the new density has none of it.

## Speed

Median milliseconds per 215-observation log-likelihood call, all methods in the same process after warm-up (median of seven repeats):

| Input (215 obs) | Med. total shape | New | New + partials | Stabilized | Old closed-form | Saddlepoint | Numerical 5000 | New: obs. on terminal integral |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| $p$ q05, $n$ median | 1.8 | 8.16 | 29.13 | 1.17 | 1.76 | 2.22 | 1821.8 | 2 |
| $p$ median, $n$ median | 3.1 | 1.32 | 2.65 | 1.68 | 2.25 | 2.29 | 1517.4 | 0 |
| $p$ q95, $n$ median | 6.8 | 1.00 | 2.10 | 1.42 | 2.00 | 2.33 | 1303.3 | 0 |
| $p$ median, $n$ q05 | 2.9 | 1.01 | 2.13 | 1.36 | 2.01 | 2.25 | 1318.5 | 0 |
| $p$ median, $n$ q95 | 5.6 | 1.06 | 2.28 | 2.22 | 2.63 | 2.15 | 1001.6 | 0 |
| Threshold path, $c$ = 0.4 | 78.0 | 1.38 | 3.14 | 546.52 | 552.74 | 2.12 |  | 0 |
| Threshold path, $c$ = 1 | 194.9 | 18.06 | 20.87 | 999.11 | 997.97 | 0.63 |  | 0 |
| Threshold path, $c$ = 2 | 389.8 | 17.68 | 23.45 | 4.04 | 1291.42 | 0.53 |  | 0 |
| Threshold path, $c$ = 20 | 3897.9 | 30.81 | 80.57 | 2.20 | not timed | 0.47 |  | 0 |
| Gigantic row ARX(2,1) seed 45 draw 25 | 194.9 | 17.29 | 20.27 | 983.13 | 987.87 | 0.66 |  | 0 |

- On the five fixed sets the new density is 1.3 times as fast as the stabilized density (median); the exception is the first set, where 2 observations use the quadrature fallback. Computing the five partial derivatives as well costs 2.1 times the density alone.
- The stabilized density is slow at median total shapes of 78–195 because, for observations with $\max(p,n) < 180$, it still evaluates the closed form with scalar 35-digit `mpmath` calls before blending or replacing it; at larger shapes it uses the saddlepoint directly and is fast. The old closed form was not timed at $c = 20$: there it sends every observation to `mpmath`, many calls fail after about 20 seconds each, and the result is nonfinite.
- Absolute times are about 4 times those in the report's speed table because this node is slower (the stabilized density took 0.3–0.4 ms there and 1.2–2.2 ms here on the same inputs); compare methods within this table.
- A single-point call of the new density takes about 0.6–0.7 ms on its fast routes, mostly call overhead, and about 2.6 ms when it uses the quadrature fallback (stress-test medians by route). The fallback was used for 5 of 15,719 points in the report's tests and 680 of 3,000 stress points; 569 of the latter fall under its boundary rule (a shape, or $|b-a|$, below 1e-3).
- First call in a fresh process with an empty Numba cache: import 2.0 s, first density call 2.1 s, first call with partials 2.3 s. Later processes reuse the on-disk cache. On the grid, `NUMBA_CACHE_DIR` should point to a writable folder on scratch.

## Analytical Score

Relative error of each partial derivative of the pointwise log density at 400 random points ($p,n$ in $[10^{-3},10^3]$, $\sigma$ in $[0.01,2]$, $z$ in $[-6,6]$), against central differences of the 40-digit reference. The last three columns give forward differences of the stabilized density, which is what the production SLSQP gradient uses:

| Partial | New: median | New: 99% | New: max | FD of stabilized: median | FD: 99% | FD: max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| $\partial/\partial u$ | 1.7e-16 | 2.9e-14 | 1.3e-13 | 1.0e-07 | 5.7e-01 | 1.7e+00 |
| $\partial/\partial p$ | 6.2e-15 | 1.2e-11 | 3.1e-11 | 6.4e-07 | 5.0e-01 | 1.2e+02 |
| $\partial/\partial n$ | 7.1e-15 | 3.5e-11 | 8.4e-11 | 7.5e-07 | 5.0e-01 | 4.4e+02 |
| $\partial/\partial\sigma_p$ | 3.3e-16 | 8.1e-13 | 4.7e-12 | 6.8e-07 | 8.6e-01 | 7.4e+00 |
| $\partial/\partial\sigma_n$ | 2.8e-16 | 3.5e-13 | 2.6e-12 | 7.5e-07 | 1.3e+00 | 7.4e+00 |

The new partials are exact to about 1e-11. Finite differences of the stabilized density are fine at the median but wrong by 50% or more at the worst 1% of points, all of which have total shape above 80, where the saddlepoint guard is active. For the full Full BEGE likelihood the chain rule through the shape recursion was coded in `run_estimation_test.py`; it matches central differences of the new-density likelihood to 4e-7 (relative).

## Estimation

### Full BEGE with the Constant mean, quarterly 2026-10-20 vintage

Three estimators share the project's setting (bounds, stability constraint $\rho+(\phi^++\phi^-)/2<1-10^{-6}$, first shape state at its unconditional value, shape floor 1e-4, SLSQP with `maxiter` 800 and `ftol` 1e-8) and the same 128 random starts drawn as in the BEGE README. They differ only in the density and the gradient. Every final estimate is rescored with the new density. The benchmark is the best committed estimate from the 10,000-start production search, whose log L is -178.5527 stored and -178.5527 under the new density.

| Method | Starts | Converged | Best log L | Median log L | Within 0.5 of benchmark | Within 2 | Median s | Mean s | Max s | CPU hours | Median density calls | Max \|objective − exact\| | Objective off by > 1e-3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A. Production: stabilized density, SLSQP, FD gradient | 128 | 128 | -178.8832 | -180.6868 | 13 | 63 | 3.1 | 8.6 | 83 | 0.31 | 965 | 8.0e-01 | 37 |
| B. New density, SLSQP, FD gradient | 128 | 126 | -178.8830 | -179.9862 | 10 | 70 | 6.5 | 8.5 | 40 | 0.30 | 741 | 0 | 0 |
| C. New density, SLSQP, analytical score | 128 | 128 | -178.8830 | -179.9468 | 14 | 71 | 88.7 | 94.7 | 202 | 3.37 | 104 | 0 | 0 |

- All three reach essentially the same best likelihood from these 128 starts (-178.8832 to -178.8830); none reaches the 10,000-start benchmark, which is expected with 1.3% of the starts.
- The new density gives a better median end point (by about 0.74 in log L). Start by start, the score-based search ends higher than production in 70 and lower in 55 of 128 starts; the finite-difference search with the new density ends higher in 73 and lower in 51. Neither split is far from even.
- The production objective (stabilized density) differs from the exact log likelihood at its own end point by more than 1e-3 in 37 of 128 runs and by up to 0.80; in 36 of those the stabilized value is lower. The ranking of the ten best end points is the same under both densities.
- The finite-difference search with the new density costs about the same CPU time as production (0.30 versus 0.31 hours). The score-based search is 11 times as expensive even though it needs far fewer density calls: with the project bounds, SLSQP visits points where a shape sits at the 1e-4 floor (below the new code's 1e-3 boundary threshold) or is in the millions, and the new code then uses quadrature for those observations. In one traced start, 595 of 708 likelihood calls used the quadrature fallback for at least one observation. 2 finite-difference runs with the new density stopped with "Inequality constraints incompatible"; their estimates are kept in the table.

### The shipped estimator

`bege_current.estimate_bege` was run as shipped (L-BFGS-B, mean fixed at zero for comparability, 64 starts), once with its own `DEFAULT_BOUNDS` and once with the project bounds. Its likelihood convention differs from the project's: the shape recursion starts at $\bar p/(1-\rho)$ (the zero-shock level), has no floor, and imposes no stability constraint. The "project convention" column rescores each estimate with the project's initial state and floor:

| Bounds | Starts | Converged | Best log L (pipeline convention) | Median | Stationary (project constraint) | Best stationary log L (project convention) | Median s | Mean s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shipped `DEFAULT_BOUNDS` | 64 | 64 | -182.6230 | -184.1742 | 64 | -182.0412 | 25.2 | 29.4 |
| Project bounds | 64 | 64 | -177.7252 | -194.5373 | 34 | -184.4366 | 25.6 | 30.4 |

- With the shipped bounds ($\phi\le 0.5$, $\rho\le 0.999$) every run converges, but 64 of 64 estimates have a $\phi$ at its upper bound. Most committed best estimates have a largest $\phi$ between 0.5 and 1.55, outside the shipped box.
- With the project bounds its best estimate has log L -177.7252, but it is nonstationary ($\rho_n+(\phi_n^++\phi_n^-)/2 = 1.51$, $\rho_p+(\phi_p^++\phi_p^-)/2 = 0.15$); only 34 of 64 estimates satisfy the project's constraint.
- The same parameters give a different likelihood under the two initial-state conventions (for one estimate, −180.19 with the zero-shock start and −178.92 with the project's), so the shipped estimator's log likelihoods cannot be compared with the committed ones. Each start took about 25 seconds.

## Effect on the Committed BEGE Results

`rescore_reported_models.py` rebuilt the residuals and shape paths of the ten best stored estimates for every specification and mean used in `BEGE_GARCH/model_selection` (112 pairs, 1,120 estimates, both frequencies, 2026-10-20 vintage) and evaluated them with both densities. The stabilized density reproduces the stored log likelihoods to 1.5e-05, so the paths are right. The new density is finite for all of them. The absolute change in log L has median 1.4e-07, 90th percentile 0.136, 99th percentile 0.635, and maximum 2.35. Among the 112 stored best estimates, 45 move by more than 0.001 and 12 by more than 0.1. Within the top 10, a different estimate would be best under the new density in 32 pairs, but the gain exceeds 0.01 in only 1 (largest 0.036).

Largest changes among the stored best estimates:

| Frequency | Specification | Mean | Stored log L | Exact log L (new) | Exact - stored | Max total shape | Best exact log L in top 10 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Monthly | Constant-n Full BEGE | zero | -141.7604 | -139.4134 | 2.3470 | 160.3 | -139.4134 |
| Quarterly | Symmetric BEGE | zero | -268.5233 | -267.7272 | 0.7961 | 182.2 | -267.7272 |
| Monthly | Symmetric BEGE | zero | -128.5816 | -127.9836 | 0.5980 | 87.8 | -127.9475 |
| Monthly | Constant-n Full BEGE | constant | 28.7195 | 29.2838 | 0.5643 | 205.3 | 29.2841 |
| Quarterly | Constant-n Full BEGE | constant | -184.4953 | -184.0293 | 0.4660 | 128.3 | -184.0293 |
| Monthly | BadGood BEGE | zero | -113.9169 | -113.5225 | 0.3944 | 83.4 | -113.5225 |
| Monthly | BEGE-EGARCH | zero | -36.8595 | -36.4923 | 0.3672 | 797.1 | -36.4883 |
| Monthly | Symmetric BEGE | constant | 44.0557 | 44.3771 | 0.3214 | 194.0 | 44.3791 |
| Quarterly | Inflation/Deflation BEGE | constant | -183.5131 | -183.2527 | 0.2604 | 117.7 | -183.2523 |
| Monthly | Inflation/Deflation BEGE | zero | -121.1412 | -120.9175 | 0.2237 | 82.1 | -120.9175 |

AIC and BIC selection over the same candidates, using stored and exact log likelihoods (values are the criteria):

| Frequency | Criterion | Candidates | Selected (stored log L) | Value | Selected (exact log L) | Value | Same model |
| --- | --- | --- | --- | ---: | --- | ---: | --- |
| Monthly | AIC | All means | Symmetric BEGE, ARX(1,1) | -188.4515 | Symmetric BEGE, ARX(1,1) | -188.4973 | yes |
| Monthly | AIC | Excluding Constant | Symmetric BEGE, ARX(1,1) | -188.4515 | Symmetric BEGE, ARX(1,1) | -188.4973 | yes |
| Monthly | BIC | All means | Symmetric BEGE, ARX(1,1) | -143.0557 | Symmetric BEGE, ARX(1,1) | -143.1014 | yes |
| Monthly | BIC | Excluding Constant | Symmetric BEGE, ARX(1,1) | -143.0557 | Symmetric BEGE, ARX(1,1) | -143.1014 | yes |
| Quarterly | AIC | All means | BEGE-EGARCH, ARX(1,1) | 360.6832 | BEGE-EGARCH, ARX(1,1) | 360.6832 | yes |
| Quarterly | AIC | Excluding Constant | BEGE-EGARCH, ARX(1,1) | 360.6832 | BEGE-EGARCH, ARX(1,1) | 360.6832 | yes |
| Quarterly | BIC | All means | Constant-p Full BEGE, constant | 399.0462 | Constant-p Full BEGE, constant | 399.0462 | yes |
| Quarterly | BIC | Excluding Constant | Constant-p Full BEGE, ARX(1,1) | 401.5119 | Constant-p Full BEGE, ARX(1,1) | 401.5119 | yes |

The selected models do not change. Their own log likelihoods move by at most 0.023 (monthly Symmetric BEGE, ARX(1,1)); the quarterly selections are unchanged to 1e-8. A full re-estimation with the new density could still find different optima for the models whose likelihoods shifted; this test checked only the existing candidates.

## Caveats

- The new code's 1e-3 boundary threshold for $a, b$ and $|b-a|$ is below the project's 1e-4 shape floor, so shapes near the floor always use quadrature: correct but slow.
- NaN at extreme shapes must be handled by the caller (reject the trial point or return a large penalty). In this test the SLSQP wrapper returned a penalty value for nonfinite likelihoods.
- These tests cover the Full BEGE recursion for estimation. The density is shared by all specifications, so the accuracy results carry over, but the speed of a search depends on how far each specification's shapes travel.
- `BEGE_density_Justin.py` sets `mpmath` to 25 digits when imported, and the setting is global, so in these test processes (as in `BEGE_density_audit.py`, which built the report's tables) the stabilized density's `mpmath` calls ran at 25 rather than 35 digits. Production estimation does not import that module. Rerunning the stabilized density at 35 digits changed no value in the report's tests and 2 of 3,000 stress points, both already wrong at either precision (errors 0.035 and 0.13 at total shape 61; 1.17 and 1.24 at total shape 66), so no table count changes. The rescoring reproduces the stored production likelihoods to 1.5e-5, so the estimation and rescoring comparisons are unaffected.
- Wall-clock times are from CBS Grid nodes (estimation, rescoring) and an interactive research node (density timings); ratios within a table are comparable, absolute times only roughly.

## Files and Reproduction

| Step | Script | Output |
| --- | --- | --- |
| Test points | `build_points.py` | `outputs/points.csv`, `outputs/score_points.csv` |
| 40-digit reference (grid job) | `compute_reference.py` | `outputs/reference_points.csv`, `outputs/reference_scores.csv` |
| 400-digit `hyperu` recheck | `crosscheck_hyperu_highprec.py` | `outputs/hyperu_highprec_recheck.csv` |
| Density tests, speed, figures | `run_density_tests.py` | accuracy and speed CSVs, `figures/` |
| Estimation comparison (grid job) | `run_estimation_test.py` | `outputs/estimation_runs.csv` |
| Shipped estimator (grid job) | `run_shipped_pipeline_test.py` | `outputs/shipped_pipeline_runs.csv` |
| Rescoring committed results (grid job) | `rescore_reported_models.py` | `outputs/rescored_reported_models.csv`, `outputs/rescored_selection.csv` |
| Diagnosis of NaN values | `nan_diagnostics.py` | `outputs/nan_points.csv`, `outputs/nan_scaled_tolerance.json` |
| Fixed copy of the density | `../BEGE_density_exact.py` | `bege_current_fix.patch` (differences from the package) |
| Tests of the fixed copy (grid job) | `test_fixed_density.py` | `outputs/fixed_density_points.csv`, `outputs/fixed_density_extreme.csv`, `outputs/fixed_density_summary.json` |
| Fixed copy against the package, same process | `compare_fixed_with_package.py` | `outputs/fixed_vs_package.csv`, `outputs/fixed_vs_package.json` |
| This report | `write_report.py` | `README.md` |

Run the scripts in the order listed with the project environment (`~/.conda/envs/inflation_dynamics/bin/python`) from `new_method_test/`. Grid job scripts and logs are in `/scratch/hs3370/Inflation_Dynamics/BEGE_Density_new_method_test/`.

