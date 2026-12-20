```{raw:typst}
#set page(margin: auto)
```

# Regime-Switching Inflation Models

The identification and likelihood-maximization procedure follows
[Bekaert, Engstrom and Ermolov (2015)](../Bekaert2015.md), Section 4.1.2 and
Appendix B. I apply their Gaussian regime-switching likelihood, unconditional
initial regime probabilities, variance-based labeling, multiple initial
parameter vectors, and final-solution perturbation checks to the inflation
mean processes below.

## Model Specification

**The parameters of the equation for $\pi_{t+1}$ depend on the regime at
$t+1$.** With two regimes, $S_{t+1}\in\{0,1\}$, the ARX(1,1) model is

$$
\pi_{t+1}=\alpha_0+\alpha_1S_{t+1}
+\left[\rho_0+\rho_1S_{t+1}\right]\pi_t
+\phi\,SPF_t+\sigma(S_{t+1})\,z_{t+1}.
$$

Here $\pi_t$ is inflation, $SPF_t$ is the professional forecast of
$\pi_{t+1}$ available at $t$, and the shocks $z_{t+1}$ are independent
standard normals, independent of the regime process. In regime 0 the
intercept and AR coefficient are $\alpha_0$ and $\rho_0$; in regime 1 they
are $\alpha_0+\alpha_1$ and $\rho_0+\rho_1$. The volatility $\sigma(S_{t+1})$
is $\sigma(0)$ or $\sigma(1)$. In this example the SPF coefficient $\phi$ is
common to both regimes.

**Timing.** All parameters of the equation for $\pi_{t+1}$, including its
volatility, are those of $S_{t+1}$, the regime in effect when $\pi_{t+1}$ is
realized. The regressors $\pi_t$ and $SPF_t$ are known at $t$; the regime
$S_{t+1}$ is not, because it is drawn from the transition probabilities
given $S_t$. Conditional on the current regime, the mean and variance of
$\pi_{t+1}$ therefore average over the regime at $t+1$, and the variance
contains a jump term from the difference between regime means (see
Conditional Mean and Variance below). Every reported estimate uses this
timing. Earlier versions of this report denoted the same regime by $Z_t$,
defined as the regime that generates $\pi_{t+1}$; only the notation has
changed. An independent implementation of the likelihood recursion below
reproduces the log likelihood of every reported specification, at both
frequencies, to within $10^{-11}$.

### General Specification

With $K$ regimes, $S_{t+1}\in\{0,1,\ldots,K-1\}$. Let
$I_t=\{\pi_t,\pi_{t-1},\ldots;\,SPF_t,SPF_{t-1},\ldots\}$ be the information
observed at $t$, and let $\mu_{t+1}(s)=E[\pi_{t+1}\mid S_{t+1}=s,I_t]$ be the
mean of $\pi_{t+1}$ in regime $s$. For ARX(2,2),

$$
\begin{aligned}
\pi_{t+1}&=\mu_{t+1}(S_{t+1})+\sigma(S_{t+1})\,z_{t+1},\\
\mu_{t+1}(s)&=\alpha(s)+\rho_1(s)\,\pi_t+\rho_2(s)\,\pi_{t-1}
+\phi_1(s)\,SPF_t+\phi_2(s)\,SPF_{t-1}.
\end{aligned}
$$

A coefficient written as a function of $s$ can take a different value in
each regime; a coefficient shared by all regimes is written without the
argument, for example $\phi_1$. The subscript of $\rho_\ell$ and $\phi_m$
is the lag. ARX(2,1) omits $SPF_{t-1}$; ARX(1,1) also omits $\pi_{t-1}$, so
its AR coefficient $\rho_1(s)$ is $\rho_0+\rho_1s$ in the notation of the
two-regime example. In general, with two regimes every switching
coefficient has the level-plus-shift form of the example: for instance
$\alpha(s)=\alpha_0+\alpha_1s$ with $\alpha_0=\alpha(0)$ and
$\alpha_1=\alpha(1)-\alpha(0)$. The results tables report the regime
values $\alpha(s)$, $\rho_\ell(s)$, $\phi_m(s)$, and $\sigma(s)$.

At the row for $\pi_{t+1}$, the forecast $SPF_t$ is stored in `SPF`;
`SPF_lag_1` supplies $SPF_{t-1}$. The precomputed inflation-lag columns
supply $\pi_t$ and $\pi_{t-1}$. No observations are removed to construct
these lags. The estimator (statsmodels `MarkovRegression`) evaluates each
row with the regime of the same row, which for the row of $\pi_{t+1}$ is
$S_{t+1}$.

**Estimated menu.** The mean processes are Zero, Constant, ARX(1,1),
ARX(2,1), and ARX(2,2). The volatility $\sigma(S_{t+1})$ switches in every
specification. With two regimes, the ARX mean switches in all coefficients,
only in the intercept and AR coefficients (shared SPF coefficients), or in
no coefficient. With three regimes, the latter two cases are estimated.
Constant fixes $\mu_{t+1}(s)=SPF_t$ and Zero (added 2026-11-29) fixes
$\mu_{t+1}(s)=0$; neither has estimated mean coefficients, so each
contributes one specification, with switching volatility only, for each
number of regimes. This gives $3\times5+2\times2=19$ specifications at each
frequency. All switching parameters depend on the same regime $S_{t+1}$.
Zero is listed last (R18 and R19), so the identifiers of the earlier
specifications are unchanged. This is a conditional inflation regression:
the observed SPF series is an input, and no separate law of motion or
likelihood for SPF is estimated.

### Switching Selected Parameter Blocks

A block that is fixed across regimes still has estimated coefficients unless
its values are explicitly anchored, as in Constant. Sharing is an equality
restriction on parameters, not a separate estimation of each block.

| Case | Restrictions | Density of $\pi_{t+1}$ given $S_{t+1}=s$ |
| --- | --- | --- |
| Only volatility switches | $\mu_{t+1}(s)=\mu_{t+1}$; $\sigma(s)$ can differ | $N(\mu_{t+1},\sigma(s)^2)$ |
| Only the mean switches | $\mu_{t+1}(s)$ can differ; $\sigma(s)=\sigma$ | $N(\mu_{t+1}(s),\sigma^2)$ |
| Mean and volatility switch | Both can differ | $N(\mu_{t+1}(s),\sigma(s)^2)$ |
| Selected mean coefficients and volatility switch | Selected coefficients are shared; $\sigma(s)$ can differ | $N(\mu_{t+1}(s),\sigma(s)^2)$ |

In the ARX(2,2) case with shared SPF coefficients, $\phi_1$ and $\phi_2$ are
two unknowns shared by every regime. They are estimated jointly with all
switching coefficients, volatilities, and transition probabilities. Sharing
the entire mean would additionally impose a shared intercept. Independent
mean and volatility chains would be a different model with a joint state
space; they are not used here. The mean-only row explains the general
restriction; it is not an estimated specification.

### Regime Transitions

$S_{t+1}$ follows a first-order Markov chain with constant transition
probabilities

$$
p_{ij}=\Pr(S_{t+1}=j\mid S_t=i),\qquad
\Pi=\begin{pmatrix}p_{00}&p_{01}\\p_{10}&p_{11}\end{pmatrix}
=\begin{pmatrix}p_{00}&1-p_{00}\\1-p_{11}&p_{11}\end{pmatrix}.
$$

Rows index the current regime $S_t$ and sum to one; with $K$ regimes $\Pi$
is $K\times K$. I write $p_{ij}$ rather than $\pi_{ij}$ because $\pi$
denotes inflation. Given $S_t$, the next regime is independent of $I_t$ and
of past shocks. A prime denotes transpose and $e$ is a vector of ones. The
unconditional regime probabilities solve

$$
\bar P=\Pi'\bar P,\qquad e'\bar P=1,
$$

so every row of $\Pi^m$ converges to $\bar P'$ as $m\to\infty$.

## Filtering and the Likelihood

**Regime probabilities.** Define

$$
P_{t+1\mid t}=\begin{pmatrix}\Pr(S_{t+1}=0\mid I_t)\\\vdots\\
\Pr(S_{t+1}=K-1\mid I_t)\end{pmatrix},\qquad
P_{t+1\mid t+1}=\begin{pmatrix}\Pr(S_{t+1}=0\mid I_{t+1})\\\vdots\\
\Pr(S_{t+1}=K-1\mid I_{t+1})\end{pmatrix}.
$$

$P_{t+1\mid t}$ is the ex-ante probability of the regime governing
$\pi_{t+1}$, before $\pi_{t+1}$ is observed; $P_{t+1\mid t+1}$ is the
ex-post probability after it is observed; $P_{t+1\mid T}$, which conditions
on the full sample $I_T$, is the smoothed probability. $P_{t+1\mid t}(j)$
denotes element $j$. All probabilities are evaluated at a fixed parameter
vector $\theta$, suppressed in the notation.

**Regime densities.** Stack the Gaussian densities of the observed
$\pi_{t+1}$ in each regime:

$$
f_{t+1}=\begin{pmatrix}f(\pi_{t+1}\mid S_{t+1}=0,I_t)\\\vdots\\
f(\pi_{t+1}\mid S_{t+1}=K-1,I_t)\end{pmatrix},
$$

$$
f(\pi_{t+1}\mid S_{t+1}=j,I_t)=\frac{1}{\sqrt{2\pi\sigma(j)^2}}
\exp\left[-\frac{(\pi_{t+1}-\mu_{t+1}(j))^2}{2\sigma(j)^2}\right].
$$

**Recursion.** Bayes' rule updates the ex-ante probabilities with the
density of $\pi_{t+1}$, and the transition matrix carries the result to the
next date:

$$
P_{t+1\mid t+1}=\frac{f_{t+1}\odot P_{t+1\mid t}}
{(f_{t+1}\odot P_{t+1\mid t})'e},\qquad
P_{t+2\mid t+1}=\Pi'P_{t+1\mid t+1}
=\Pi'\,\frac{f_{t+1}\odot P_{t+1\mid t}}{(f_{t+1}\odot P_{t+1\mid t})'e},
$$

where $\odot$ is element-by-element multiplication. The second equation
uses $\Pr(S_{t+2}=j\mid I_{t+1})=\sum_ip_{ij}\Pr(S_{t+1}=i\mid I_{t+1})$.
The recursion starts at the unconditional probabilities, $P_{1\mid0}=\bar P$,
which are recomputed whenever $\Pi$ changes.

**Log likelihood.** The density of $\pi_{t+1}$ given $I_t$ mixes the regime
densities with the ex-ante probabilities as weights; it is the denominator
of the recursion:

$$
f(\pi_{t+1}\mid I_t)=\sum_{j=0}^{K-1}f(\pi_{t+1}\mid S_{t+1}=j,I_t)
\Pr(S_{t+1}=j\mid I_t)=(f_{t+1}\odot P_{t+1\mid t})'e.
$$

With $\pi_1,\ldots,\pi_T$ the $T$ observations of the effective sample, and
conditioning on its initial observations,

$$
\ln L(\theta)=\sum_{t=0}^{T-1}\ln\left[(f_{t+1}\odot P_{t+1\mid t})'e\right]
=\sum_{t=0}^{T-1}\ln\left[\sum_{j=0}^{K-1}f(\pi_{t+1}\mid S_{t+1}=j,I_t)
\Pr(S_{t+1}=j\mid I_t)\right].
$$

$\theta$ collects the free mean coefficients, the volatilities $\sigma(s)$,
and the free transition probabilities; a shared coefficient is a single
parameter. In the two-regime ARX(1,1) example,
$\theta=(\alpha_0,\alpha_1,\rho_0,\rho_1,\phi,\sigma(0),\sigma(1),p_{00},p_{11})$,
the regime-0 density has mean $\alpha_0+\rho_0\pi_t+\phi SPF_t$ and
volatility $\sigma(0)$, the regime-1 density has mean
$\alpha_0+\alpha_1+(\rho_0+\rho_1)\pi_t+\phi SPF_t$ and volatility
$\sigma(1)$, and

$$
\ln L(\theta)=\sum_{t=0}^{T-1}\ln\left[
P_{t+1\mid t}(0)\,f(\pi_{t+1}\mid S_{t+1}=0,I_t)
+P_{t+1\mid t}(1)\,f(\pi_{t+1}\mid S_{t+1}=1,I_t)\right],
$$

with $P_{t+2\mid t+1}(1)=p_{01}P_{t+1\mid t+1}(0)+p_{11}P_{t+1\mid t+1}(1)$.

In implementation the likelihood is evaluated in log space to avoid
underflow in small Gaussian densities.
`RegimeSwitching/check_teaching_note_likelihood.py` implements the
recursion above literally, with numpy and the saved parameters only, and
writes `RegimeSwitching/timing_check/teaching_note_likelihood_check.csv`.
On 2026-12-19 it reproduced the saved log likelihood of all 28 reported
specifications (14 quarterly, 14 monthly) to within $5.1\times10^{-12}$, and
of 36 of the 38 saved specifications to within $6.8\times10^{-12}$. The two
exceptions are the quarterly three-regime ARX(2,1) and ARX(2,2)
specifications with only the volatility switching. Their selected optima
have a regime variance near $10^{-32}$, so their likelihoods cannot be
reproduced from the stored parameters; both fail the final-solution checks
and are not reported.

### How Partial Switching Changes the Update

For two regimes, the ex-post odds after observing inflation are

$$
\frac{P_{t+1\mid t+1}(1)}{P_{t+1\mid t+1}(0)}
=\frac{P_{t+1\mid t}(1)}{P_{t+1\mid t}(0)}
\,\frac{f(\pi_{t+1}\mid S_{t+1}=1,I_t)}{f(\pi_{t+1}\mid S_{t+1}=0,I_t)}.
$$

Only the density ratio changes when a parameter block is shared. With a
common mean $\mu_{t+1}$, write $r_{t+1}=\pi_{t+1}-\mu_{t+1}$.
Volatility-only switching gives

$$
\ln\frac{P_{t+1\mid t+1}(1)}{P_{t+1\mid t+1}(0)}
=\ln\frac{P_{t+1\mid t}(1)}{P_{t+1\mid t}(0)}+\ln\frac{\sigma(0)}{\sigma(1)}
-\frac{r_{t+1}^2}{2}\left(\frac{1}{\sigma(1)^2}-\frac{1}{\sigma(0)^2}\right).
$$

With $\sigma(0)<\sigma(1)$, large surprises favor the high-volatility regime
and small surprises favor the low-volatility regime. In the illustrative
mean-only case, with a common volatility $\sigma$,

$$
\ln\frac{P_{t+1\mid t+1}(1)}{P_{t+1\mid t+1}(0)}
=\ln\frac{P_{t+1\mid t}(1)}{P_{t+1\mid t}(0)}
-\frac{(\pi_{t+1}-\mu_{t+1}(1))^2-(\pi_{t+1}-\mu_{t+1}(0))^2}{2\sigma^2}.
$$

Observations favor the closer regime mean. When both blocks switch, both
the residual fit and the volatility normalization matter. The transition
step $P_{t+2\mid t+1}=\Pi'P_{t+1\mid t+1}$ is identical in all cases. If
means and volatilities are both identical, the densities cancel:
$P_{t+1\mid t+1}=P_{t+1\mid t}$, so inflation provides no information about
the regime.

## Conditional Mean and Variance

**Given the current regime.** Suppose the current regime $S_t=i$ were
known at $t$. The regime at $t+1$ is $j$ with probability $p_{ij}$, so

$$
\begin{aligned}
e_{i,t}&=E[\pi_{t+1}\mid S_t=i,I_t]=\sum_{j}p_{ij}\,\mu_{t+1}(j),\\
\Omega_{i,t}&=\operatorname{Var}[\pi_{t+1}\mid S_t=i,I_t]
=\underbrace{\sum_{j}p_{ij}\,\sigma(j)^2}_{\text{innovation variances}}
+\underbrace{\sum_{j}p_{ij}\left[\mu_{t+1}(j)-e_{i,t}\right]^2}_{\text{jump term}}.
\end{aligned}
$$

With two regimes,

$$
\begin{aligned}
e_{0,t}&=p_{00}\,\mu_{t+1}(0)+(1-p_{00})\,\mu_{t+1}(1),\\
\Omega_{0,t}&=p_{00}\,\sigma(0)^2+(1-p_{00})\,\sigma(1)^2
+p_{00}(1-p_{00})\left[\mu_{t+1}(0)-\mu_{t+1}(1)\right]^2,\\
e_{1,t}&=(1-p_{11})\,\mu_{t+1}(0)+p_{11}\,\mu_{t+1}(1),\\
\Omega_{1,t}&=(1-p_{11})\,\sigma(0)^2+p_{11}\,\sigma(1)^2
+p_{11}(1-p_{11})\left[\mu_{t+1}(0)-\mu_{t+1}(1)\right]^2.
\end{aligned}
$$

In the ARX(1,1) example, $\mu_{t+1}(1)-\mu_{t+1}(0)=\alpha_1+\rho_1\pi_t$. The
jump term is the variance of the regime mean caused by a possible switch
between $t$ and $t+1$. It vanishes when the mean does not switch, and it
varies over time with $\pi_t$ when the AR coefficient switches.

**Given only observed information.** The regime is not observed, so the
forecast weights the regimes at $t+1$ by their ex-ante probabilities
$P_{t+1\mid t}(j)=\sum_iP_{t\mid t}(i)\,p_{ij}$. Expected inflation and the
residual are

$$
\hat{\pi}_{t+1}=E[\pi_{t+1}\mid I_t]=\sum_jP_{t+1\mid t}(j)\,\mu_{t+1}(j),
\qquad u_{t+1}=\pi_{t+1}-\hat{\pi}_{t+1},
$$

and the conditional variance of inflation and of the residual is

$$
\operatorname{Var}(\pi_{t+1}\mid I_t)=\operatorname{Var}(u_{t+1}\mid I_t)
=\underbrace{\sum_jP_{t+1\mid t}(j)\,\sigma(j)^2}_{\text{innovation variances}}
+\underbrace{\sum_jP_{t+1\mid t}(j)\left[\mu_{t+1}(j)-\hat{\pi}_{t+1}\right]^2}_{\text{jump term}}.
$$

By the law of total variance, this equals
$\sum_iP_{t\mid t}(i)\,\{\Omega_{i,t}+(e_{i,t}-\hat{\pi}_{t+1})^2\}$: the
variance given the current regime, averaged over its ex-post probability,
plus the dispersion of the regime-conditional forecasts $e_{i,t}$. The
residual inside regime $j$'s density is instead
$\pi_{t+1}-\mu_{t+1}(j)=\sigma(j)z_{t+1}$; the two residuals coincide when
the mean does not switch. The best-model pages report the distribution of
$\operatorname{Var}(\pi_{t+1}\mid I_t)$ over the sample, the part due to the
jump term, and the averages of $e_{i,t}$ and $\Omega_{i,t}$ for each current
regime $i$.

### Conditional Skewness and Kurtosis

For each date, set $d_{j,t}=\mu_{t+1}(j)-\hat{\pi}_{t+1}$. A shared SPF
contribution cancels from $d_{j,t}$, although it affects filtering and
therefore the probabilities $P_{t+1\mid t}$. For Gaussian regimes, the
conditional central moments are

$$
\begin{aligned}
v_{t+1}&=\sum_jP_{t+1\mid t}(j)\left[\sigma(j)^2+d_{j,t}^2\right],\\
a_{3,t+1}&=\sum_jP_{t+1\mid t}(j)\left[d_{j,t}^3+3d_{j,t}\sigma(j)^2\right],\\
a_{4,t+1}&=\sum_jP_{t+1\mid t}(j)\left[d_{j,t}^4+6d_{j,t}^2\sigma(j)^2+3\sigma(j)^4\right].
\end{aligned}
$$

These follow by expanding $(d_{j,t}+\sigma(j)z_{t+1})^r$ and using
$E(z_{t+1})=E(z_{t+1}^3)=0$, $E(z_{t+1}^2)=1$, and $E(z_{t+1}^4)=3$.
Here $v_{t+1}=\operatorname{Var}(\pi_{t+1}\mid I_t)$, and

$$
\operatorname{Skew}_{t+1}=\frac{a_{3,t+1}}{v_{t+1}^{3/2}},\qquad
\operatorname{Kurt}_{t+1}=\frac{a_{4,t+1}}{v_{t+1}^{2}}.
$$

Kurtosis is Pearson kurtosis, with Gaussian benchmark 3; excess kurtosis
subtracts 3. Inflation and its forecast residual have the same conditional
variance, skewness, and kurtosis; their conditional means are respectively
$\hat{\pi}_{t+1}$ and zero. If only the volatility switches, every
$d_{j,t}=0$, conditional skewness is zero, and conditional kurtosis is
$3\sum_jP_{t+1\mid t}(j)\sigma(j)^4/(\sum_jP_{t+1\mid t}(j)\sigma(j)^2)^2$.

### Unconditional Moments and the Observed-Sample Distribution

A stationary unconditional distribution of inflation would require the
joint stationary law of the regressors and $S_{t+1}$, including a law of
motion for SPF. The conditional regression does not specify this law.
Replacing $P_{t+1\mid t}$ by $\bar P$ while holding regressors at their
sample averages does not, in general, give unconditional inflation moments.

The best-model reports instead give the exact moments of the
**sample-averaged predictive distribution**,

$$
\bar f_T(y)=\frac{1}{T}\sum_{t=0}^{T-1}\sum_jP_{t+1\mid t}(j)\,
f(y\mid S_{t+1}=j,I_t).
$$

This chooses a sample date uniformly, then draws inflation from its fitted
predictive distribution. Let $M=T^{-1}\sum_t\hat{\pi}_{t+1}$ and
$b_t=\hat{\pi}_{t+1}-M$. Its central moments follow from iterated
expectations:

$$
\begin{aligned}
V&=\frac{1}{T}\sum_t(v_{t+1}+b_t^2),\\
A_3&=\frac{1}{T}\sum_t(a_{3,t+1}+3b_tv_{t+1}+b_t^3),\\
A_4&=\frac{1}{T}\sum_t(a_{4,t+1}+4b_ta_{3,t+1}+6b_t^2v_{t+1}+b_t^4).
\end{aligned}
$$

The reported mean, variance, skewness, and kurtosis are $M$, $V$,
$A_3/V^{3/2}$, and $A_4/V^2$. For the analogous sample-averaged distribution
of the forecast residual $u_{t+1}$, the mean is zero and the central moments
are the averages of $v_{t+1}$, $a_{3,t+1}$, and $a_{4,t+1}$. Averaging
date-specific skewness or kurtosis is generally not equivalent to computing
these moments of the averaged distribution.

A different quantity does have stationary unconditional moments without an
SPF model: the regime shock $\varepsilon_{t+1}=\sigma(S_{t+1})z_{t+1}$. With
$\bar P=\Pi'\bar P$,

$$
E(\varepsilon)=0,\qquad
\operatorname{Var}(\varepsilon)=\sum_j\bar P_j\,\sigma(j)^2,\qquad
\operatorname{Skew}(\varepsilon)=0,\qquad
\operatorname{Kurt}(\varepsilon)=\frac{3\sum_j\bar P_j\,\sigma(j)^4}
{(\sum_j\bar P_j\,\sigma(j)^2)^2}.
$$

When the mean switches, $u_{t+1}=d_{j,t}+\varepsilon_{t+1}$ in regime $j$,
so the forecast residual and the regime shock are different objects. The
reports label all three distributions separately.

### Empirical Distributions of Conditional Moments

For each conditional moment series
$g_{t+1}\in\{\hat{\pi}_{t+1},v_{t+1},\operatorname{Skew}_{t+1},
\operatorname{Kurt}_{t+1}\}$, its empirical distribution over dates is

$$
\widehat H_g(x)=\frac{1}{T}\sum_{t=0}^{T-1}\mathbf{1}\{g_{t+1}\leq x\}.
$$

The best-model reports show these empirical CDFs and the average, 5th, 25th,
50th, 75th, and 95th percentiles. Every effective-sample date receives the
same weight. These describe the time variation of fitted predictive
moments; they are not confidence distributions for estimated parameters.
All calculations use the ex-ante probabilities $P_{t+1\mid t}$, not the
ex-post $P_{t+1\mid t+1}$ or smoothed $P_{t+1\mid T}$ probabilities.

## Smoothed Regime Probabilities

The smoothed probabilities $P_{t\mid T}$ use the full sample (Kim's
algorithm). Starting from $P_{T\mid T}$, for $t=T-1,\ldots,1$,

$$
P_{t\mid T}=P_{t\mid t}\odot\left\{\Pi\left[P_{t+1\mid T}\oslash
P_{t+1\mid t}\right]\right\},
$$

where $\oslash$ is element-by-element division. Element $i$ is

$$
\begin{aligned}
\Pr(S_t=i\mid I_T)&=\sum_j\Pr(S_t=i\mid S_{t+1}=j,I_t)\Pr(S_{t+1}=j\mid I_T),\\
\Pr(S_t=i\mid S_{t+1}=j,I_t)&=\frac{P_{t\mid t}(i)\,p_{ij}}{P_{t+1\mid t}(j)},
\end{aligned}
$$

by Bayes' rule; given $S_{t+1}$, later observations carry no further
information about $S_t$. For two regimes,

$$
\begin{aligned}
P_{t\mid T}(0)&=P_{t\mid t}(0)\left[p_{00}\frac{P_{t+1\mid T}(0)}{P_{t+1\mid t}(0)}
+p_{01}\frac{P_{t+1\mid T}(1)}{P_{t+1\mid t}(1)}\right],\\
P_{t\mid T}(1)&=P_{t\mid t}(1)\left[p_{10}\frac{P_{t+1\mid T}(0)}{P_{t+1\mid t}(0)}
+p_{11}\frac{P_{t+1\mid T}(1)}{P_{t+1\mid t}(1)}\right].
\end{aligned}
$$

Regimes with zero ex-ante probability are outside the support and are
omitted rather than divided by zero. The joint smoothed probabilities

$$
J_{ij,t}=\Pr(S_t=i,S_{t+1}=j\mid I_T)
=P_{t\mid t}(i)\,p_{ij}\,\frac{P_{t+1\mid T}(j)}{P_{t+1\mid t}(j)}
$$

are expected transition counts, used by EM. Their row sums are
$P_{t\mid T}(i)$ and their column sums are $P_{t+1\mid T}(j)$. The regime
classification plot assigns each $\pi_{t+1}$ to
$\arg\max_jP_{t+1\mid T}(j)$.

## Estimation with Shared Coefficients

I use both expectation-maximization (EM) and maximum likelihood estimation
(MLE) to estimate the parameters. EM improves the initial parameter values,
and joint numerical maximization of the log likelihood produces the final
MLE. I first describe the MLE objective, then the EM updates.

### Maximum Likelihood Estimation

The estimate maximizes the log likelihood $\ln L(\theta)$ defined in
Filtering and the Likelihood,

$$
\boldsymbol{\widehat{\theta}=\arg\max_{\theta}\ln L(\theta)},
$$

over the free mean coefficients, volatilities, and transition
probabilities, with each shared coefficient represented by a single
parameter. At every trial $\theta$, $P_{1\mid0}=\bar P(\Pi)$ is recomputed
and the recursion is rerun to obtain $P_{t+1\mid t}(\theta)$.

### Expectation-Maximization

![EM iteration: E-step, transition update, constrained weighted regression and residual variances, repeat, and final joint MLE](em_iteration_chart.svg)

**1. E-step: fix the parameters and compute the smoothed probabilities.**

At $\theta^{\mathrm{old}}$, filter and smooth to obtain $P_{t\mid T}(i)$ and
$J_{ij,t}$. Hold these weights fixed throughout the parameter updates below.
The expected complete-data log likelihood, up to constants, is

$$
\begin{aligned}
\mathcal Q(\theta\mid\theta^{\mathrm{old}})
={}&\sum_i P_{1\mid T}(i)\ln\bar P_i(\Pi)
 +\sum_{t=1}^{T-1}\sum_{i,j}J_{ij,t}\ln p_{ij}\\
&-\frac{1}{2}\sum_{t=0}^{T-1}\sum_j P_{t+1\mid T}(j)
 \left[\ln\sigma(j)^2+\frac{(\pi_{t+1}-\mu_{t+1}(j))^2}{\sigma(j)^2}\right].
\end{aligned}
$$

**2. Update transition probabilities using expected transition counts.**

$$
p_{ij}^{\mathrm{new}}=\frac{\sum_{t=1}^{T-1}J_{ij,t}}{\sum_{t=1}^{T-1}P_{t\mid T}(i)}.
$$

This count ratio is exact when initial probabilities are fixed independently
of $\Pi$. Here $P_{1\mid0}=\bar P(\Pi)$, so it omits the initial-distribution
term in $\mathcal{Q}$ and is used only for initialization; final joint MLE
includes that term.

**3. Update the coefficients by constrained weighted least squares, then update the volatilities.**

The smoothed probabilities are computed at the previous iteration's
parameters. Hold them and $\sigma^{\mathrm{old}}(j)^2$ fixed during the
coefficient update. The problem is therefore weighted least squares:

$$
\boldsymbol{\min\;\sum_{t=0}^{T-1}\sum_j
\frac{P_{t+1\mid T}^{\mathrm{old}}(j)}{\sigma^{\mathrm{old}}(j)^2}
\left(\pi_{t+1}-\mu_{t+1}(j)\right)^2}
\quad\text{subject to coefficient-sharing constraints.}
$$

For the two-regime ARX(1,1) example, the objective is

$$
\begin{aligned}
&\sum_{t=0}^{T-1}\frac{P_{t+1\mid T}^{\mathrm{old}}(0)}{\sigma^{\mathrm{old}}(0)^2}
\left(\pi_{t+1}-\alpha_0-\rho_0\pi_t-\phi SPF_t\right)^2\\
+{}&\sum_{t=0}^{T-1}\frac{P_{t+1\mid T}^{\mathrm{old}}(1)}{\sigma^{\mathrm{old}}(1)^2}
\left(\pi_{t+1}-\alpha_0-\alpha_1-(\rho_0+\rho_1)\pi_t-\phi SPF_t\right)^2.
\end{aligned}
$$

Minimize jointly over $(\alpha_0,\alpha_1,\rho_0,\rho_1)$ and the single
shared $\phi$, without a ridge penalty. The probabilities remain fixed as
these coefficients change. Then update each volatility from the fitted
residuals, using the same weights:

$$
\sigma^{\mathrm{new}}(j)^2
=\frac{\sum_{t=0}^{T-1}P_{t+1\mid T}^{\mathrm{old}}(j)
\left(\pi_{t+1}-\mu_{t+1}^{\mathrm{new}}(j)\right)^2}
{\sum_{t=0}^{T-1}P_{t+1\mid T}^{\mathrm{old}}(j)}.
$$

For Constant and Zero, the mean is fixed and only the volatilities update.

**4. Repeat, then maximize the log likelihood jointly.**

Recompute the smoothed probabilities at the new parameters and repeat.
Use the resulting parameter vector to initialize joint BFGS/L-BFGS
maximization of $\ln L(\theta)$ over all free parameters, recomputing
$\bar P(\Pi)$ and the filter at every likelihood evaluation.
The EM objective $\mathcal{Q}$ supplies initialization updates; the final
MLE maximizes the log likelihood $\ln L$.

An independent implementation of these equations agrees with the production
likelihood and with the ex-ante, ex-post, smoothed, and joint smoothed
probabilities for the 34 specifications saved before the Zero mean was
added. The largest absolute likelihood difference is below
$3\times10^{-14}$; the largest probability difference is below
$8\times10^{-15}$. Separate short-sample checks sum over every possible
regime path and verify the same recursions, including the illustrative
mean-only case. The teaching-note likelihood check described above covers
all 38 current specifications. These checks verify the calculations; the
final-solution checks below determine which estimates enter the results.

## Identification

Following the identification convention in Section 4.1.2 of Bekaert et al.,
I label regimes in increasing order of their innovation volatilities,

$$
\sigma(0)\leq\sigma(1)\leq\cdots\leq\sigma(K-1).
$$

For distinct volatilities, regime 0 is the low-volatility regime and regime
$K-1$ is the high-volatility regime. This labeling removes equivalent
permutations of the regime names; it does not change the likelihood. The
same permutation is applied to all switching coefficients, both rows and
columns of the transition matrix, and the regime probability paths. The
model, the CSV files, and the tables all number regimes from 0, so regime 0
has the lowest volatility. Exact volatility ties retain their original order and do
not identify a unique ordering within the tied group.

## Perturbation after Estimation

I numerically maximize the likelihood using different initial parameter
vectors to reduce the risk of selecting a local maximum. I then check
the stability of the final solution by randomly deviating from the
estimates and verifying that the optimization routine returns to the
provisional maximum. If a higher admissible maximum is found, it becomes
the provisional estimate and is checked again. These are the
multiple-start and final-solution checks described in Appendix B of
Bekaert et al.

### Numerical Implementation

Bekaert et al. do not specify the optimizer, number or distribution of
starts, EM initialization, perturbation size, or numerical return tolerance.
The following values document this implementation of their procedure.

Each Gaussian specification uses 5,000 independent initial parameter vectors,
including start 1, drawn from the full-sample OLS ranges and uniform Dirichlet
transition rows specified below. This replaces the former default-plus-perturbation
initialization. The optional Student-t starts retain their previous construction.
Search blocks from different initialization methods are not combined.

Up to 1,000 EM iterations improve each starting vector (raised from 50 on
2026-11-11 at the user's request; in a 40-start test on the leading quarterly
specification, more EM iterations brought more starts to the best optimum
without longer run times), after which BFGS
(even-numbered starts) or L-BFGS (odd-numbered starts) maximizes the exact
Hamilton-filter likelihood for up to 1,500 iterations. EM is used only for
initialization: the final optimization estimates all free parameters jointly.
Transition probabilities use a multinomial-logit parameterization and
variances use $\sigma(s)^2=\zeta_s^2$; mean coefficients are unrestricted
during optimization.

On 2026-11-12, I corrected the Gaussian EM mean update to estimate shared
and switching coefficients jointly. At each iteration it minimizes
$\sum_t\sum_jP_{t+1\mid T}(j)(\pi_{t+1}-\mu_{t+1}(j))^2/\sigma(j)^2$
at the preceding volatility estimates, with equality restrictions on shared
coefficients. A stacked weighted least-squares solve implements this update;
the weighted residual sums of squares then update the variances. The
statsmodels 0.14.2 initializer instead estimates shared coefficients by pooled
OLS before estimating switching coefficients. That shortcut need not maximize
the mean-block EM objective. It does not invalidate the final joint likelihood
optimization, but it can change which local optimum the search reaches.
The transition update remains an initialization step: its expected-count
formula does not account for the dependence of the stationary initial
distribution on the transition parameters. The subsequent BFGS/L-BFGS stage
maximizes the full stationary-initialized likelihood jointly.

This correction was motivated by comparison with the weighted M-step in
[`TenuousBeliefs`, `QuantMFR`](https://github.com/lphansen/TenuousBeliefs/tree/QuantMFR),
commit `f207800b7927f175839ebb74bc6c9187741afc09`. That repository estimates a
multivariate VAR with all coefficients switching; its equations cannot be
substituted directly for the inflation models with shared SPF coefficients.
The inflation implementation retains its existing model menu, precomputed
regressors, 5,000 starts, variance ordering, and final perturbation checks.
No ridge penalty or variance floor is added. The optional Student-t initializer
is unchanged. Search blocks from before this correction are not combined with
the corrected search. See [the estimation audit](audit_20261112/report.md)
for the code comparison and empirical results.

After combining all search blocks for a specification, I perturb the
provisional estimate in unrestricted optimization coordinates. If $a_j$ is
one such coordinate, each verification start is

$$
a_j^*=\hat a_j+0.05\max\{1,|\hat a_j|\}z_j,
\qquad z_j\stackrel{\mathrm{i.i.d.}}{\sim}N(0,1).
$$

All free coordinates, including transition logits, are perturbed. Each
batch has 20 refits, alternating L-BFGS and BFGS, with no EM initialization
and at most 1,500 optimizer iterations. L-BFGS uses `pgtol=1e-7` and
`factr=1e4`; BFGS uses `gtol=1e-7`. A return requires optimizer convergence,
all collection checks, and an absolute log-likelihood difference no greater
than $10^{-4}$. Parameter differences are recorded after variance ordering
as an additional diagnostic. Every refit in the final batch must return.
If a higher admissible likelihood is found, verification restarts around
that solution, for at most three batches. An unverified solution is flagged
and excluded from the reported model tables.

These checks establish stability under the specified local perturbations;
they do not prove global maximization. Each initial start and verification
refit has a reproducible seed. Verification occurs once per collected
specification, so changing the Grid block size does not change the procedure.

## Parameter Validity and Collection

For each Gaussian specification, I draw **5,000 starting parameter vectors**. From each start, I run **up to 1,000 EM iterations**, followed by joint maximization of the log likelihood $\ln L(\theta)$ over the mean coefficients, volatilities, and transition probabilities. The MLE stage uses BFGS for even-numbered starts and L-BFGS for odd-numbered starts, with **up to 1,500 iterations**. I retain the highest-likelihood admissible candidate and apply the perturbation check in Section 7.f.

**OLS reference.** I use the OLS estimates and HAC(12) standard errors from [Section 2](../MeanProcess/README.md#ols-results), with the [corresponding monthly results](../MeanProcess/OLS_Results_Monthly.md#ols-results-monthly) for monthly estimation. As in the BEGE-GARCH mean initialization, $\hat\theta_j$ and $\widehat{SE}_j$ denote the OLS estimate of mean parameter $j$ and its standard error. For ARX(2,2), $j$ indexes $(\alpha,\rho_1,\rho_2,\phi_1,\phi_2)$. All regimes use the same intervals $\hat\theta_j\pm2\,\widehat{SE}_j$: switching coefficients are drawn independently for each regime, and each shared coefficient is drawn once.

For the innovation scale, $\hat\sigma$ is the root mean square of the residuals from the same OLS estimates, and $\widehat{SE}_\sigma$ is its delta-method HAC(12) standard error. For Constant, the mean is fixed at $\mu_{t+1}(s)=SPF_t$, so the residuals are $\pi_{t+1}-SPF_t$ and there are no mean coefficients to draw; for Zero, the residuals are $\pi_{t+1}$.

**Starting draws.** Write $\Pi=(p_{ij})$, where $i$ is the current regime $S_t$ and $j$ the next regime $S_{t+1}$. In ARX(2,2) with shared SPF coefficients, the regime-$s$ coefficients are $(\alpha(s),\rho_1(s),\rho_2(s),\phi_1,\phi_2)$; if SPF also switches, use $\phi_1(s),\phi_2(s)$ instead. The following rules apply to every start, including the first.

| Parameter | Bounds and selection restrictions | Random-start draw |
|---|---|---|
| Intercepts $\alpha(s)$; SPF coefficients $\phi_1,\phi_2$ (or $\phi_1(s),\phi_2(s)$) | No finite bounds; preserve coefficient sharing | $U[\hat\theta_j\pm2\,\widehat{SE}_j]$ |
| $\rho_1(s)$ in ARX(1,1) | $\lvert\rho_1(s)\rvert<1-\delta$ at selection | $U[\hat\theta_j\pm2\,\widehat{SE}_j]$ |
| $(\rho_1(s),\rho_2(s))$ in ARX(2,1) and ARX(2,2) | $\rho_1(s)+\rho_2(s)<1-\delta$, $\rho_2(s)-\rho_1(s)<1-\delta$, $\rho_2(s)>-1+\delta$ at selection | $U[\hat\theta_j\pm2\,\widehat{SE}_j]$, independently for each free coefficient |
| Volatility $\sigma(s)$ | Finite and strictly positive; no fitted floor or upper bound | Positive part of $U[\hat\sigma\pm2\,\widehat{SE}_\sigma]$; initialize variance at $\sigma(s)^2$ |
| Transition row $(p_{i0},\ldots,p_{i,K-1})$ | $0\le p_{ij}\le1$, $\sum_jp_{ij}=1$ | Independently across rows, $\operatorname{Dirichlet}(1,\ldots,1)$ |

**At selection, I check AR stationarity separately in every regime: all eigenvalues of each regime's inflation-lag AR companion matrix must lie strictly inside the unit circle. The regime-specific restrictions are given in the table above.**

Here $U[a,b]$ denotes the uniform distribution on $[a,b]$, and $\delta=10^{-6}$ is the stationarity margin. Dirichlet$(1,\ldots,1)$ is uniform over the probability simplex. The OLS intervals restrict only the starting draws; subsequent optimization is unrestricted in the mean coefficients.

The reported estimate must have successful optimizer convergence and a
finite likelihood. Innovation variances must be finite and strictly
positive. Transition probabilities must be finite, belong to $[0,1]$, and
sum to one for every origin regime, allowing numerical roundoff.
Following the user's decision on 2026-11-10 to use the paper's stated
procedure, I impose neither the former $10^{-4}$ transition-probability
cutoff nor the former variance floor
$\max\{10^{-6},10^{-3}\widehat{\operatorname{Var}}(y)\}$.

Without a variance floor, the Gaussian likelihood is unbounded: when a
regime's variance approaches zero, that regime can fit a few observations
exactly. The 2026-11-11 search found such degenerate optima in several
switching-AR specifications, with a regime variance between $10^{-31}$ and
$10^{-4}$. The user decided on 2026-11-12 to keep the floor removed and to
rely on the final-solution verification to reject degenerate optima. They
fail it because the perturbation refits do not return to them. If the saved
parameters of an optimum do not reproduce its saved likelihood to $10^{-6}$,
it is recorded as not reproducible and is not verified. Only the selected
optimum of each specification is stored, so a specification whose selected
optimum fails verification is excluded from the results tables. Its likelihood, smallest regime variance,
and rejection reason remain in the diagnostic CSV files.
It is not replaced by a lower optimum.

For the inflation ARX specifications, collection also retains the project's
mean-process stationarity condition, checked separately in every regime.
This is an assumption of the inflation application; the paper's benchmark
return equation has no AR coefficients. Only inflation-lag coefficients
enter the check. With $\delta=10^{-6}$, ARX(1,1) requires
$|\rho_1(s)|<1-\delta$ for every regime $s$. ARX(2,1) and ARX(2,2) require

$$
\rho_1(s)+\rho_2(s)<1-\delta,\qquad
\rho_2(s)-\rho_1(s)<1-\delta,\qquad
\rho_2(s)>-1+\delta.
$$

The SPF loadings are excluded from the AR polynomial. Constant has no AR
coefficients. Final-solution stability must also be verified before a
selected estimate enters the reported table. Within a specification,
selection is by log likelihood; the best-model page selects across
specifications by AIC and also reports BIC. The results table also reports
the AIC- and BIC-selected specifications with the Constant mean excluded from
the candidates, because that mean estimates no coefficients and is rejected by
the OLS regressions.

Only Normal specifications enter the main tables. The optional
`--include-student-t` robustness exercise retains its documented
$2.05<\nu_k<200$ estimation transform and $2.05+10^{-6}<\nu_k<80$
collection restriction; it is not part of the paper's Gaussian procedure.

## Data Frequency and Running the Search

The [derivation-to-code audit](notation_audit/report.md) gives the exact
array/date correspondence, coefficient-sharing checks, numerical comparisons,
and the finite-sample qualification on the transition initializer. It uses
the earlier $Z_t$ notation, in which $Z_t=e_i$ means $S_{t+1}=i$.
Run `python RegimeSwitching/audit_derivation.py` to repeat the comparison
against all saved parameters, and
`python RegimeSwitching/check_teaching_note_likelihood.py` for the
likelihood check in the notation of this section; neither re-estimates the
models.

Quarterly estimation uses the newest effective-sample pickle,
`DataSummary/Aggregate_CPI_inflation_Quarterly.pkl`: 1969Q2--2026Q3,
230 observations, vintage 2026-10-20. The same procedure and menu are used
for the monthly effective sample, 1969M2--2026M9, 692 observations.
The shared data construction, including interpolation of October 2025 CPI,
is documented in the Data Summary.

Production runs use the CBS Grid:

```bash
bash RegimeSwitching/submit_regime_switching_grid.sh submit
```

Each frequency has one job per block of 1,000 starts for each specification,
followed by a collector that runs the final-solution checks and writes
`results/` (quarterly) or `results_monthly/` (monthly). The 20 verification
refits per batch are additional to the 5,000 initial starts. All search
blocks must use the current methodology; old blocks selected under the
removed cutoffs cannot be reused as a complete search of the expanded set.
Each run keeps a frozen copy of its estimator, a job list, and checksums of
the code and input datasets. The collected `regime_switching_initialization.json`
records the full-sample OLS coefficient estimates, HAC standard errors,
residual scale, and scale standard error used to construct the draw ranges.

Saved provisional estimates can be relabeled and locally verified with:

```bash
python RegimeSwitching/estimate_regime_switching_models.py --verify-saved
python RegimeSwitching/estimate_regime_switching_models.py --verify-saved \
    --data-path DataSummary/Aggregate_CPI_inflation_Monthly.pkl \
    --output-dir RegimeSwitching/results_monthly
```

This checks the saved sample window, observation count, and recomputed
likelihood before verification. It does not repeat the initial search.
Reports identify saved searches that used the former cutoffs: those searches
must be rerun before claiming likelihood-best selection over the expanded
admissible set. `regime_switching_stability_attempts.csv` records every
verification refit, including failed or non-returning attempts.
The initial-search attempt log retains the optimizer's original state indices
in failure diagnostics; selected parameters and report probability paths use
the common variance ordering.
`--report-only` rebuilds reports and variance labels without performing
optimization or inventing a missing verification result.
For illustration, each best-model report also gives the sample mean of observed
inflation for dates assigned to each regime by the largest smoothed probability.
This uses the same classification as the plot and reports the number of assigned
dates. These descriptive averages are not model-implied unconditional means.
The date assignments and means are saved in `best_model_regime_classification.csv`
and `best_model_regime_sample_means.csv`, respectively.
The best-model report also lists the 5%, median, and 95% empirical quantiles
over the effective sample of the conditional variance of the residual
$u_{t+1}=\pi_{t+1}-E(\pi_{t+1}\mid I_t)$,
$\operatorname{Var}(u_{t+1}\mid I_t)$ derived above, using $P_{t+1\mid t}$
and the regime conditional means, as in the BEGE reports.

```{raw:typst}
#set text(fill: rgb("#808080"))
#show text: set text(fill: rgb("#808080"))
```

For sequential monthly estimation:

```bash
python RegimeSwitching/estimate_regime_switching_models.py \
    --data-path DataSummary/Aggregate_CPI_inflation_Monthly.pkl \
    --output-dir RegimeSwitching/results_monthly
```

The best-model pages also report Gaussian predictive mean, variance,
skewness, and Pearson kurtosis, the split of the variance into innovation
variances and the jump term, and the moments given the current regime.
`regime_moments.py` implements the formulas above; `report_regime_moments.py`
regenerates both frequencies' best-model pages and the moment outputs without
re-estimation. Each results folder contains `best_model_conditional_moments.csv`,
`best_model_conditional_moment_quantiles.csv`, `best_model_moment_summary.csv`,
`best_model_variance_decomposition.csv` (innovation variances, jump term,
$e_{i,t}$, and $\Omega_{i,t}$ by date), `best_model_current_regime_moments.csv`,
`best_model_stationary_probabilities.csv`, and the empirical-CDF figure in
PNG and PDF formats. Sample-averaged predictive moments and stationary
regime-shock moments are labeled separately.
