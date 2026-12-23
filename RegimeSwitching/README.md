```{raw:typst}
#set page(margin: auto)
```

# Regime-Switching Inflation Models

The identification and likelihood-maximization procedure follows
[Bekaert, Engstrom and Ermolov (2015)](../Bekaert2015.md), Section 4.1.2 and
Appendix B, and the model, filter, and likelihood follow the appendix
(General Estimation) of Geert Bekaert's lecture slides on regime-switching
models, for a single dependent variable and with the time index shifted
forward one period. I apply their Gaussian regime-switching likelihood,
unconditional initial regime probabilities, variance-based labeling,
multiple initial parameter vectors, and final-solution perturbation checks
to the inflation mean processes below.

The methodology is stated for the general model, with $K$ regimes and any
of the mean processes below; the conditional mean of each estimated
specification is written out after the general model.

## Model Specification

**General model.** The dependent variable is inflation $\pi_{t+1}$, a single
($1\times1$) variable, and the exogenous (predetermined) variable is the
professional forecast $SPF_t$ of $\pi_{t+1}$, made at $t$. Let $\theta$ be the
parameter set and $S_{t+1}\in\{1,\ldots,K\}$ a latent Markov chain with $K$
regimes: $S_{t+1}$ is the regime in effect when $\pi_{t+1}$ is realized, and
it is not observed. Inflation follows

$$
\pi_{t+1}=\mu(S_{t+1},\mathcal{F}_t;\theta)+\sigma(S_{t+1};\theta)\,z_{t+1},
$$

where

- $\mathcal{F}_t\equiv\{\pi_t,\ldots,\pi_0;\,SPF_t,\ldots,SPF_0\}$ is the
  information at $t$;
- $\mu(S_{t+1},\mathcal{F}_t;\theta)$ is the conditional mean of $\pi_{t+1}$,
  which can depend on the regime and on $\mathcal{F}_t$; its value in regime
  $s$ is $\mu_{s,t+1}=E[\pi_{t+1}\mid S_{t+1}=s,\mathcal{F}_t]$;
- $\sigma(S_{t+1};\theta)>0$ is the conditional volatility, a scalar that
  depends on the regime only; its value in regime $s$ is $\sigma_s$;
- $z_{t+1}\sim N(0,1)$ is the noise term, a single ($1\times1$) standard
  normal shock, independent over time and of the regime process; it is the
  residual given the regime, $\pi_{t+1}-\mu(S_{t+1},\mathcal{F}_t;\theta)$,
  divided by the volatility. When the mean does not switch, this residual is
  the forecast residual $u_{t+1}=\pi_{t+1}-\hat{\pi}_{t+1}$, so
  $z_{t+1}=u_{t+1}/\sigma(S_{t+1};\theta)$.

**Mean specifications.** The mean processes are Zero, SPF forecast,
ARX(1,1), ARX(2,1), and ARX(2,2). The conditional mean is linear in
observed variables. In every specification the volatility switches,
$\sigma(S_{t+1};\theta)=\sigma_{S_{t+1}}$, and the ARX mean switches in one
of three ways:

- (a) every mean coefficient switches (two regimes);
- (b) the intercept and the AR coefficients switch, and the SPF
  coefficients are common to all regimes (two and three regimes);
- (c) no mean coefficient switches, so only the volatility switches (two
  and three regimes).

In the formulas below, a coefficient with the subscript $S_{t+1}$ switches:
it takes its regime-$s$ value when $S_{t+1}=s$. A coefficient without this
subscript is common to all regimes. For $\rho$ and $\phi$ the first
subscript is the lag; a mean with a single inflation lag or a single SPF
term drops the lag subscript.

*ARX(1,1).*

$$
\begin{aligned}
\text{(a)}\quad\mu(S_{t+1},\mathcal{F}_t;\theta)&=\alpha_{S_{t+1}}+\rho_{S_{t+1}}\,\pi_t+\phi_{S_{t+1}}\,SPF_t,\\
\text{(b)}\quad\mu(S_{t+1},\mathcal{F}_t;\theta)&=\alpha_{S_{t+1}}+\rho_{S_{t+1}}\,\pi_t+\phi\,SPF_t,\\
\text{(c)}\quad\mu(S_{t+1},\mathcal{F}_t;\theta)&=\alpha+\rho\,\pi_t+\phi\,SPF_t.
\end{aligned}
$$

*ARX(2,1).*

$$
\begin{aligned}
\text{(a)}\quad\mu(S_{t+1},\mathcal{F}_t;\theta)&=\alpha_{S_{t+1}}+\rho_{1,S_{t+1}}\,\pi_t+\rho_{2,S_{t+1}}\,\pi_{t-1}+\phi_{S_{t+1}}\,SPF_t,\\
\text{(b)}\quad\mu(S_{t+1},\mathcal{F}_t;\theta)&=\alpha_{S_{t+1}}+\rho_{1,S_{t+1}}\,\pi_t+\rho_{2,S_{t+1}}\,\pi_{t-1}+\phi\,SPF_t,\\
\text{(c)}\quad\mu(S_{t+1},\mathcal{F}_t;\theta)&=\alpha+\rho_1\,\pi_t+\rho_2\,\pi_{t-1}+\phi\,SPF_t.
\end{aligned}
$$

*ARX(2,2).*

$$
\begin{aligned}
\text{(a)}\quad\mu(S_{t+1},\mathcal{F}_t;\theta)&=\alpha_{S_{t+1}}+\rho_{1,S_{t+1}}\,\pi_t+\rho_{2,S_{t+1}}\,\pi_{t-1}
+\phi_{1,S_{t+1}}\,SPF_t+\phi_{2,S_{t+1}}\,SPF_{t-1},\\
\text{(b)}\quad\mu(S_{t+1},\mathcal{F}_t;\theta)&=\alpha_{S_{t+1}}+\rho_{1,S_{t+1}}\,\pi_t+\rho_{2,S_{t+1}}\,\pi_{t-1}
+\phi_1\,SPF_t+\phi_2\,SPF_{t-1},\\
\text{(c)}\quad\mu(S_{t+1},\mathcal{F}_t;\theta)&=\alpha+\rho_1\,\pi_t+\rho_2\,\pi_{t-1}+\phi_1\,SPF_t+\phi_2\,SPF_{t-1}.
\end{aligned}
$$

In (c) the mean does not depend on the regime, so the regimes differ only
in their volatility. The SPF forecast mean fixes
$\mu(S_{t+1},\mathcal{F}_t;\theta)=SPF_t$ and Zero fixes
$\mu(S_{t+1},\mathcal{F}_t;\theta)=0$; neither has estimated mean
coefficients, so each contributes one specification, with switching
volatility only, for each number of regimes.

**Transition probabilities.** The transition probabilities are constant,

$$
\Pi=\begin{pmatrix}p_{11}&\cdots&p_{1K}\\\vdots&&\vdots\\p_{K1}&\cdots&p_{KK}\end{pmatrix},
\qquad p_{ij}=\Pr[S_{t+1}=j\mid S_t=i].
$$

Row $i$ gives the probabilities of moving from regime $i$ to every regime,
so $\Pi e=e$ with $e$ a vector of ones. Given $S_t$, the next regime is
independent of $\mathcal{F}_t$ and of past shocks. Constant means that
$p_{ij}$ does not depend on inflation, the SPF forecast, or any other
observed state variable; regime-switching models with time-varying
transition probabilities, in which $p_{ij}$ is a function of observed
variables (for example a logistic function of lagged inflation), are not
estimated. When the chain is ergodic, every row of $\lim_{m\to\infty}\Pi^m$
equals $\bar P'$, the vector of unconditional regime probabilities, which
solves $\bar P=\Pi'\bar P$ and $e'\bar P=1$; a prime denotes transpose. The
expected duration of regime $i$ is $1/(1-p_{ii})$ periods.

**Parameters.** $\theta$ collects the free mean coefficients, the
volatilities $\sigma_s$, and the free transition probabilities; a common
coefficient is a single parameter. The volatilities are strictly positive,
each row of $\Pi$ is a probability vector, and regimes are labeled so that
$\sigma_1\le\cdots\le\sigma_K$.

## Filtering and the Likelihood

All probabilities and densities are evaluated at a given $\theta$. In this
section $\pi_t$ denotes inflation, not a transition probability: the
transition matrix is the capital $\Pi$, with elements $p_{ij}$. The
effective sample has observations $\pi_1,\ldots,\pi_T$; $\mathcal{F}_0$
contains the lags and forecasts that the first observation needs.

**Ex-ante regime probabilities.** To evaluate the likelihood function we
need

$$
P_{t+1\mid t}=\begin{pmatrix}\Pr[S_{t+1}=1\mid\mathcal{F}_t]\\\vdots\\
\Pr[S_{t+1}=K\mid\mathcal{F}_t]\end{pmatrix}
=g(P_{t\mid t-1},\mathcal{F}_t;\theta),
$$

whose element $i$ is written $P^i_{t+1\mid t}$. The model is a first-order
regime-switching model: given $S_{t+1}$ and $\mathcal{F}_t$, the density of
$\pi_{t+1}$ does not depend on earlier regimes, so $P_{t+1\mid t}$ depends on
the past only through $P_{t\mid t-1}$ and the new information in
$\mathcal{F}_t$, and the likelihood of each observation is a mixture of $K$
normal densities whose weights, the ex-ante probabilities, vary over time.
A mean that depended on $S_t$ as well as $S_{t+1}$, for example through a
jump at the time of a switch, would require the $K^2$ pairs $(S_t,S_{t+1})$
as the state. Analogously, $P_{t\mid t}$, with elements
$P^i_{t\mid t}=\Pr[S_t=i\mid\mathcal{F}_t]$, collects the filtered (ex-post)
probabilities, and $P_{t\mid T}$ the smoothed probabilities. Steps 1 and 2
below give the map $g$.

**Step 1 (transition).**

$$
P_{t+1\mid t}=\Pi'P_{t\mid t}.
$$

To see this, condition on the current regime:

$$
\begin{aligned}
P^i_{t+1\mid t}=\Pr[S_{t+1}=i\mid\mathcal{F}_t]
&=\sum_{l=1}^{K}\Pr[S_{t+1}=i\mid S_t=l,\mathcal{F}_t]\cdot\Pr[S_t=l\mid\mathcal{F}_t]\\
&=\sum_{l=1}^{K}\Pr[S_{t+1}=i\mid S_t=l]\cdot\Pr[S_t=l\mid\mathcal{F}_t]
=\sum_{l=1}^{K}p_{li}\,P^l_{t\mid t}.
\end{aligned}
$$

The second line uses that, given $S_t$, the next regime is independent of
$\mathcal{F}_t$.

**Step 2 (update).**

$$
P_{t\mid t}=\frac{f_t\odot P_{t\mid t-1}}{(f_t\odot P_{t\mid t-1})'e},\qquad
f_t=\begin{pmatrix}f(\pi_t\mid S_t=1,\mathcal{F}_{t-1})\\\vdots\\
f(\pi_t\mid S_t=K,\mathcal{F}_{t-1})\end{pmatrix},
$$

where $\odot$ is element-by-element multiplication (the Hadamard product),
$e$ is a vector of ones, and $f_t$ stacks the densities of $\pi_t$ in each
regime: $f(\pi_t\mid S_t=j,\mathcal{F}_{t-1})$ is the normal density with
mean $\mu_{j,t}$ and variance $\sigma_j^2$. To see this, apply Bayes' rule
and condition on $S_t$:

$$
\begin{aligned}
P^l_{t\mid t}=\Pr[S_t=l\mid\mathcal{F}_t]
&=\frac{f(\pi_t\mid S_t=l,\mathcal{F}_{t-1})\Pr[S_t=l\mid\mathcal{F}_{t-1}]}
{f(\pi_t\mid\mathcal{F}_{t-1})}\\
&=\frac{f(\pi_t\mid S_t=l,\mathcal{F}_{t-1})\,P^l_{t\mid t-1}}
{\sum_{j=1}^{K}f(\pi_t\mid S_t=j,\mathcal{F}_{t-1})\,P^j_{t\mid t-1}}.
\end{aligned}
$$

The model takes the SPF forecast as given, so $SPF_t$, the other new
element of $\mathcal{F}_t$, carries no information about the regime.

**Bringing the two steps together,**

$$
P_{t+1\mid t}=\Pi'\,\frac{f_t\odot P_{t\mid t-1}}{(f_t\odot P_{t\mid t-1})'e},
$$

the transition probabilities from each starting regime, weighted by the
relative likelihood of that starting regime. This is the map $g$. The
recursion starts from the unconditional probabilities, $P_{1\mid0}=\bar P$,
which are recomputed whenever $\Pi$ changes.

**Log likelihood.** Conditioning on the initial observations $\mathcal{F}_0$,
the density of the sample factors into one-step-ahead densities,

$$
f(\pi_1,\ldots,\pi_T\mid\mathcal{F}_0)=\prod_{t=0}^{T-1}f(\pi_{t+1}\mid\mathcal{F}_t),
$$

so that

$$
\begin{aligned}
\ln L(\theta)&=\sum_{t=0}^{T-1}\ln f(\pi_{t+1}\mid\mathcal{F}_t)
=\sum_{t=0}^{T-1}\ln\left[\sum_{j=1}^{K}f(\pi_{t+1}\mid S_{t+1}=j,\mathcal{F}_t)
\cdot\Pr[S_{t+1}=j\mid\mathcal{F}_t]\right]\\
&=\sum_{t=0}^{T-1}\ln\left[(f_{t+1}\odot P_{t+1\mid t})'e\right].
\end{aligned}
$$

The likelihood of each observation is the denominator of Step 2 one period
later, and the ex-ante probabilities come from the recursion. The
recursion is evaluated in logarithms, which avoids underflow in small
densities; LogLik in the results tables is $\ln L(\widehat\theta)$.

## Smoothed Probabilities

The smoothed probabilities use the full sample,

$$
P_{t\mid T}=\begin{pmatrix}\Pr[S_t=1\mid\mathcal{F}_T]\\\vdots\\
\Pr[S_t=K\mid\mathcal{F}_T]\end{pmatrix},
$$

with elements $P^i_{t\mid T}$. They are computed backward from the last
filtered probabilities, $P_{T\mid T}$ (Kim's algorithm).

**Step 1 (joint probabilities).** For consecutive regimes,

$$
\begin{aligned}
\Pr[S_t=i,S_{t+1}=j\mid\mathcal{F}_T]
&=\Pr[S_t=i\mid S_{t+1}=j,\mathcal{F}_T]\cdot\Pr[S_{t+1}=j\mid\mathcal{F}_T]\\
&=\Pr[S_t=i\mid S_{t+1}=j,\mathcal{F}_t]\cdot P^j_{t+1\mid T}
=\frac{p_{ij}\,P^i_{t\mid t}}{P^j_{t+1\mid t}}\,P^j_{t+1\mid T}.
\end{aligned}
$$

The second equality uses the first-order structure: given $S_{t+1}$ and
$\mathcal{F}_t$, the later inflation rates $\pi_{t+1},\ldots,\pi_T$ depend on
$S_t$ only through $S_{t+1}$, and the later SPF forecasts carry no
information about the regime, so the information after $t$ says nothing
more about $S_t$ once $S_{t+1}$ is known. The last equality is Bayes' rule,
$\Pr[S_t=i\mid S_{t+1}=j,\mathcal{F}_t]
=\Pr[S_{t+1}=j\mid S_t=i]\Pr[S_t=i\mid\mathcal{F}_t]/\Pr[S_{t+1}=j\mid\mathcal{F}_t]$.

**Step 2 (marginal probabilities).** Summing over $S_{t+1}$,

$$
P^i_{t\mid T}=\sum_{j=1}^{K}\Pr[S_t=i,S_{t+1}=j\mid\mathcal{F}_T]
=P^i_{t\mid t}\sum_{j=1}^{K}p_{ij}\,\frac{P^j_{t+1\mid T}}{P^j_{t+1\mid t}},
$$

or, in vector form,

$$
P_{t\mid T}=P_{t\mid t}\odot\left\{\Pi\left[P_{t+1\mid T}\oslash P_{t+1\mid t}\right]\right\},
$$

where $\oslash$ is element-by-element division. Running this for
$t=T-1,\ldots,1$ requires only the filtered probabilities $P_{t\mid t}$ and
the ex-ante probabilities $P_{t+1\mid t}$ stored in the forward pass; a
regime with zero ex-ante probability is omitted rather than divided by
zero. By Step 1 of the filter, $\sum_ip_{ij}P^i_{t\mid t}=P^j_{t+1\mid t}$,
so summing the joint probabilities over $S_t$ returns $P^j_{t+1\mid T}$. The
joint probabilities are the expected transition counts used by EM. The
regime of $\pi_{t+1}$ is $S_{t+1}$, so the figures show $P^i_{t+1\mid T}$ at the
date of $\pi_{t+1}$. When the data identify the regimes well, the smoothed
probabilities are close to 0 or 1.

## Estimation

### Maximum Likelihood

The estimate maximizes the log likelihood of the filter,

$$
\boldsymbol{\widehat{\theta}=\arg\max_{\theta}\ln L(\theta)}.
$$

At every trial $\theta$ the unconditional probabilities $\bar P(\Pi)$ that
start the filter are recomputed and the recursion is rerun. The
maximization uses BFGS or L-BFGS in unrestricted coordinates: the
transition probabilities are logistic functions of free parameters, each
variance is the square of a free parameter, and the mean coefficients are
unrestricted. The likelihood is not globally concave and is unbounded (see
Admissibility below), so each specification is maximized from 5,000
starting vectors, and each start is first improved by EM.

### Expectation-Maximization

![EM iteration: E-step, transition update, constrained weighted regression and residual variances, repeat, and final joint MLE](em_iteration_chart.svg)

EM alternates between the smoother and closed-form parameter updates.

**E-step.** At the current parameters $\theta^{\mathrm{old}}$, run the filter
and the smoother to obtain $P^i_{t\mid T}$ and
$\Pr[S_t=i,S_{t+1}=j\mid\mathcal{F}_T]$, and hold them fixed. The expected
complete-data log likelihood is, up to constants,

$$
\begin{aligned}
\mathcal Q(\theta\mid\theta^{\mathrm{old}})
={}&\sum_i P^i_{1\mid T}\ln\bar P_i(\Pi)
 +\sum_{t=1}^{T-1}\sum_{i,j}\Pr[S_t=i,S_{t+1}=j\mid\mathcal{F}_T]\ln p_{ij}\\
&-\frac{1}{2}\sum_{t=0}^{T-1}\sum_j P^j_{t+1\mid T}
 \left[\ln\sigma_j^2+\frac{(\pi_{t+1}-\mu_{j,t+1})^2}{\sigma_j^2}\right].
\end{aligned}
$$

**M-step.** The transition probabilities are the expected numbers of
transitions divided by the expected time spent in the origin regime,

$$
p_{ij}^{\mathrm{new}}=\frac{\sum_{t=1}^{T-1}\Pr[S_t=i,S_{t+1}=j\mid\mathcal{F}_T]}
{\sum_{t=1}^{T-1}P^i_{t\mid T}}.
$$

The mean coefficients minimize, subject to the coefficient-sharing
restrictions and without a ridge penalty,

$$
\boldsymbol{\sum_{t=0}^{T-1}\sum_j
\frac{P^j_{t+1\mid T}}{(\sigma_j^{\mathrm{old}})^2}
\left(\pi_{t+1}-\mu_{j,t+1}\right)^2},
$$

a weighted least-squares problem, and each variance is then the
probability-weighted mean squared residual at the new coefficients,

$$
(\sigma_j^{\mathrm{new}})^2
=\frac{\sum_{t=0}^{T-1}P^j_{t+1\mid T}
\left(\pi_{t+1}-\mu_{j,t+1}^{\mathrm{new}}\right)^2}
{\sum_{t=0}^{T-1}P^j_{t+1\mid T}}.
$$

When a coefficient is common to all regimes, as the SPF coefficients in
setting (b), the regimes' regressions are linked and
$\sigma_j^{\mathrm{old}}$ does not cancel from the weights; when every mean
coefficient switches, as in setting (a), the problem splits into one
weighted regression per regime. For the SPF forecast and Zero means, the
mean is fixed and only the volatilities update.

**Iteration and final MLE.** Rerun the E-step at the new parameters and
repeat, for up to 1,000 iterations. The resulting parameter vector starts
the joint BFGS/L-BFGS maximization of $\ln L(\theta)$, for up to 1,500
iterations (BFGS for even-numbered starts, L-BFGS for odd-numbered ones).
EM only initializes: its transition update omits the first term of
$\mathcal Q$, which depends on $\Pi$ through $\bar P(\Pi)$, and the final
maximization of $\ln L$ includes it. As implemented, the transition update
also counts the move into the first observation from a pre-sample regime
distributed as $\bar P$, divides by the expected time in regime $i$ over
all $T$ observations, and sets $p_{iK}$ to one minus the other elements of
row $i$. At the reported estimates this changes the update by less than
$5\times10^{-3}$, and because EM only provides starting values it does not
affect the likelihood that is maximized.

### Starting Values and Parameter Restrictions

The starting draws are centered on the OLS estimates and HAC(12) standard
errors of [the mean-process section](../MeanProcess/README.md#ols-results),
with the [corresponding monthly results](../MeanProcess/OLS_Results_Monthly.md#ols-results-monthly)
for monthly estimation. $\hat\theta_j$ and $\widehat{SE}_j$ denote the OLS
estimate of mean parameter $j$ and its standard error; for ARX(2,2), $j$
indexes $(\alpha,\rho_1,\rho_2,\phi_1,\phi_2)$. $\hat\sigma$ is the root mean
square of the OLS residuals and $\widehat{SE}_\sigma$ its delta-method HAC(12)
standard error. For the SPF forecast mean, the residuals are
$\pi_{t+1}-SPF_t$ and there are no mean coefficients to
draw; for Zero, the residuals are $\pi_{t+1}$. All regimes use the same
intervals: switching coefficients are drawn independently for each regime,
and each common coefficient is drawn once.

| Parameter | Restriction | Random-start draw |
|---|---|---|
| Intercepts $\alpha_{S_{t+1}}$ or $\alpha$; SPF coefficients | None; preserve coefficient sharing | $U[\hat\theta_j\pm2\,\widehat{SE}_j]$ |
| AR coefficient in ARX(1,1) | $\lvert\rho_s\rvert<1-\delta$ in every regime at selection | $U[\hat\theta_j\pm2\,\widehat{SE}_j]$ |
| AR coefficients in ARX(2,1) and ARX(2,2) | $\rho_{1,s}+\rho_{2,s}<1-\delta$, $\rho_{2,s}-\rho_{1,s}<1-\delta$, $\rho_{2,s}>-1+\delta$ in every regime at selection | $U[\hat\theta_j\pm2\,\widehat{SE}_j]$, independently for each free coefficient |
| Volatility $\sigma_s$ | Finite and strictly positive; no floor or upper bound | Positive part of $U[\hat\sigma\pm2\,\widehat{SE}_\sigma]$ |
| Transition row $(p_{i1},\ldots,p_{iK})$ | $0\le p_{ij}\le1$, $\sum_jp_{ij}=1$ | $\operatorname{Dirichlet}(1,\ldots,1)$, independently across rows |

Here $U[a,b]$ is the uniform distribution on $[a,b]$, $\delta=10^{-6}$ is the
stationarity margin, $\rho_s$ and $\rho_{l,s}$ denote the regime-$s$ values of
the AR coefficients (equal across regimes when they do not switch), and
$\operatorname{Dirichlet}(1,\ldots,1)$ is uniform over the probability
simplex. The AR restrictions are the conditions for all eigenvalues of each
regime's inflation-lag companion matrix to lie strictly inside the unit
circle; they are checked separately in every regime, and the SPF loadings do
not enter them. The OLS intervals restrict only the starting draws; the
subsequent optimization is unrestricted in the mean coefficients. Every
start, including the first, follows these rules.

### Identification

The likelihood is unchanged when the regime labels are permuted. I label
regimes in increasing order of their innovation volatilities,
$\sigma_1\le\cdots\le\sigma_K$, so regime 1 is the low-volatility regime. The
same permutation is applied to all switching coefficients, to both rows
and columns of the transition matrix, and to the regime probability paths.
Exact volatility ties retain their original order.

### Admissibility and the Final-Solution Check

The reported estimate must have successful optimizer convergence, a finite
likelihood, finite and strictly positive volatilities, transition
probabilities in $[0,1]$ that sum to one in each row (allowing numerical
roundoff), and stationary AR coefficients in every regime, as in the table
above. Only inflation lags enter the stationarity check.

No variance floor is imposed, so the Gaussian likelihood is unbounded: as a
regime variance approaches zero, that regime can fit a few observations
exactly. Such degenerate optima arise in several switching-AR
specifications. The final-solution check rejects them.

**Final-solution check.** I numerically maximize the likelihood from
different initial parameter vectors to reduce the risk of selecting a local
maximum, and then check the stability of the final solution by randomly
deviating from the estimates and verifying that the optimizer returns to
the provisional maximum. The highest-likelihood admissible estimate from
the 5,000 starts is perturbed in all free coordinates of the unrestricted
parameterization. For each coordinate $a_j$,

$$
a_j^*=\hat{a}_j+0.05\max\{1,|\hat{a}_j|\}\,\xi_j,
\qquad \xi_j\stackrel{\mathrm{i.i.d.}}{\sim}N(0,1).
$$

Each batch contains 20 refits, alternating BFGS and L-BFGS, with no EM
initialization and at most 1,500 optimizer iterations per refit. Every
refit in the final batch must converge, pass the admissibility checks, and
return within $10^{-4}$ of the reference log likelihood in absolute value.
If a refit finds a higher admissible maximum, it becomes the new reference
and requires a fresh batch, for at most three batches. A specification
whose selected optimum fails this check, including a degenerate optimum or
one whose likelihood its parameters do not reproduce, is excluded from the
results tables; it is not replaced by a lower optimum. The perturbation
scale, refit count, and return tolerance are numerical choices of this
application. The refits are additional to the 5,000 starts and establish
stability under local perturbations, not global maximization.

### Search Diagnostics

Three diagnostics accompany the reported estimates. First, the results
tables report the number of the 5,000 starts whose admissible optimum lies
within $10^{-3}$ of the reported log likelihood (Hits), which shows how
reliably the search reaches it. Second, the specifications are nested: one
with fewer regimes, fewer switching coefficients, or fewer mean regressors
restricts a larger one. Two regimes are the limit of three in which the
third regime is never entered ($p_{13}=p_{23}=0$, so its unconditional
probability is zero), and the SPF forecast mean is the ARX mean with zero
intercept and AR coefficients and a unit SPF loading. At global maxima the
larger specification therefore has at least the log likelihood of the
smaller one; the results sections state whether this holds for every
nested pair of reported estimates. Third, the best-model sections compare
the selected estimate with every reported specification it nests, which
shows how its likelihood gain divides between the number of regimes and
the switching coefficients. A restriction to fewer regimes leaves the
parameters of the omitted regime unidentified, so the likelihood-ratio
statistic does not have its usual chi-square distribution there; the
comparison is descriptive.

### Model Selection

Within a specification, the estimate is the verified optimum with the
highest log likelihood. Across specifications, the best-model section
selects by AIC and also reports BIC,

$$
\mathrm{AIC}=2k-2\ln L(\widehat\theta),\qquad
\mathrm{BIC}=k\ln T-2\ln L(\widehat\theta),
$$

where $k$ is the number of estimated parameters. Each selection is reported
twice: with every mean process as a candidate, and without the SPF forecast
mean, which the OLS regressions reject. The reported results use normal
innovations.

## Reported Statistics

The reported statistics are computed at $\widehat\theta$ from the filtered,
ex-ante, and smoothed probabilities.

### Conditional Mean and Variance

**Given the current regime.** Suppose the current regime $S_t=i$ were known
at $t$. The regime at $t+1$ is $j$ with probability $p_{ij}$, so

$$
\begin{aligned}
E[\pi_{t+1}\mid S_t=i,\mathcal{F}_t]&=\sum_{j}p_{ij}\,\mu_{j,t+1},\\
\operatorname{Var}[\pi_{t+1}\mid S_t=i,\mathcal{F}_t]
&=\underbrace{\sum_{j}p_{ij}\,\sigma_j^2}_{\text{innovation variances}}
+\underbrace{\sum_{j}p_{ij}\left(\mu_{j,t+1}-E[\pi_{t+1}\mid S_t=i,\mathcal{F}_t]\right)^2}_{\text{jump term}}.
\end{aligned}
$$

The jump term is the variance of the regime mean caused by a possible
switch between $t$ and $t+1$. It vanishes when the mean does not switch, as
in setting (c), and it varies over time with $\pi_t$ when the AR
coefficients switch.

**Given only observed information.** The regime is not observed, so the
forecast weights the regimes at $t+1$ by their ex-ante probabilities:

$$
\begin{aligned}
\hat{\pi}_{t+1}&=E[\pi_{t+1}\mid\mathcal{F}_t]=\sum_jP^j_{t+1\mid t}\,\mu_{j,t+1},
\qquad u_{t+1}=\pi_{t+1}-\hat{\pi}_{t+1},\\
v_{t+1}&=\operatorname{Var}(\pi_{t+1}\mid\mathcal{F}_t)=\operatorname{Var}(u_{t+1}\mid\mathcal{F}_t)\\
&=\underbrace{\sum_jP^j_{t+1\mid t}\,\sigma_j^2}_{\text{innovation variances}}
+\underbrace{\sum_jP^j_{t+1\mid t}\left[\mu_{j,t+1}-\hat{\pi}_{t+1}\right]^2}_{\text{jump term}}.
\end{aligned}
$$

By the law of total variance,

$$
v_{t+1}=\sum_iP^i_{t\mid t}\left\{\operatorname{Var}[\pi_{t+1}\mid S_t=i,\mathcal{F}_t]
+\left(E[\pi_{t+1}\mid S_t=i,\mathcal{F}_t]-\hat{\pi}_{t+1}\right)^2\right\}:
$$

the variance given the current regime, averaged over its filtered
probability, plus the dispersion of the forecasts given the current
regime. The residual inside regime $j$ is instead $\pi_{t+1}-\mu_{j,t+1}=\sigma_jz_{t+1}$;
the two residuals coincide when the mean does not switch.

### Conditional Skewness and Kurtosis

Let $d_{j,t}=\mu_{j,t+1}-\hat{\pi}_{t+1}$ be the deviation of regime $j$'s
mean from the forecast. A common SPF term cancels from $d_{j,t}$, although
it affects the filter and therefore the probabilities. Expanding
$(d_{j,t}+\sigma_jz_{t+1})^r$ with $E(z)=E(z^3)=0$, $E(z^2)=1$, and
$E(z^4)=3$ gives the conditional central moments

$$
\begin{aligned}
v_{t+1}&=\sum_jP^j_{t+1\mid t}\left[\sigma_j^2+d_{j,t}^2\right],\qquad
a_{3,t+1}=\sum_jP^j_{t+1\mid t}\left[d_{j,t}^3+3d_{j,t}\sigma_j^2\right],\\
a_{4,t+1}&=\sum_jP^j_{t+1\mid t}\left[d_{j,t}^4+6d_{j,t}^2\sigma_j^2+3\sigma_j^4\right],
\end{aligned}
$$

and the conditional skewness and (Pearson) kurtosis

$$
\operatorname{Skew}_{t+1}=\frac{a_{3,t+1}}{v_{t+1}^{3/2}},\qquad
\operatorname{Kurt}_{t+1}=\frac{a_{4,t+1}}{v_{t+1}^{2}}.
$$

The Gaussian benchmark for kurtosis is 3. If only the volatility switches,
every $d_{j,t}=0$, skewness is zero, and kurtosis is
$3\sum_jP^j_{t+1\mid t}\sigma_j^4/v_{t+1}^2\ge3$. Skewness therefore
requires switching means. Because $\sum_jP^j_{t+1\mid t}d_{j,t}=0$, the term
$3\sum_jP^j_{t+1\mid t}d_{j,t}\sigma_j^2$ of $a_{3,t+1}$ is positive, skewing the
forecast distribution to the right, when the regimes with higher volatility
have means above the forecast.
Inflation and its forecast residual have the same conditional variance,
skewness, and kurtosis; their conditional means are $\hat{\pi}_{t+1}$ and
zero.

**Distribution over dates.** Each date gives one value of $\hat{\pi}_{t+1}$,
$v_{t+1}$, $\operatorname{Skew}_{t+1}$, and $\operatorname{Kurt}_{t+1}$, with
the ex-ante probabilities $P_{t+1\mid t}$, never the filtered or smoothed
ones. The best-model sections report the average and the 5th, 25th, 50th,
75th, and 95th percentiles of each over the sample dates, with equal weight
on every date; the average, 5th, 50th, and 95th percentiles of $v_{t+1}$, of
its innovation-variance part, and of its jump term, and the average share
of the jump term. These describe the time variation of
the fitted forecast distribution, not sampling uncertainty about the
parameters.

### Persistence

The best-model sections report the transition matrix $\Pi$, the
unconditional probabilities $\bar P_i$, and the expected duration of each
regime, $1/(1-p_{ii})$ periods, the mean of the geometric number of periods
spent in regime $i$ once entered.

### Reported Tables

For every specification with a verified estimate, the results sections
report the number of regimes $K$, which coefficient blocks switch, LogLik,
AIC, BIC, and Hits, followed by the AIC and BIC selections with and
without the SPF forecast mean and the nesting check. For the AIC-selected
model, the best-model sections report the comparison with the
specifications it nests; the estimated equation and the value of each
parameter in each regime; the transition matrix with $\bar P_i$ and the
expected durations; the distribution over dates of the conditional mean,
variance, skewness, and kurtosis; the conditional variance with its jump
term; the sample mean of inflation by regime; and the figure of inflation
with the smoothed regime probabilities.

## Data Frequency

The quarterly estimates use the effective sample 1969Q2--2026Q3 (230
observations) and the monthly estimates 1969M2--2026M9 (692 observations),
both from the 2026-10-20 data vintage. The shared data construction,
including the interpolation of October 2025 CPI, is documented in the Data
Summary. The specification menu, estimation procedure, and admissibility
criteria are identical across frequencies.

## Implementation Notes

These notes document the implementation, its checks, and the history of
the estimation decisions. They are not part of the report.

**Regime numbering in files.** The text and the generated tables number
regimes from 1, as in the lecture slides and teaching notes. The estimator and every CSV file
number them from 0: parameter `const[r]`, column `regime`, and the variables
`e_{r}`, `omega_{r}` refer to regime $r+1$ of the text. Regimes are ordered by
volatility in both numberings.

**Data rows.** At the row for $\pi_{t+1}$, the forecast $SPF_t$ is stored in
`SPF`; `SPF_lag_1` supplies $SPF_{t-1}$. The precomputed inflation-lag columns
supply $\pi_t$ and $\pi_{t-1}$. No observations are removed to construct
these lags. The estimator (statsmodels `MarkovRegression`) evaluates each row
with the regime of the same row, which for the row of $\pi_{t+1}$ is
$S_{t+1}$.

**Notation source.** Since 2026-12-23 (user request) the model, filter,
likelihood, and their derivations follow the appendix (General Estimation)
of the lecture slides `BGLectureNotes/EAPINonLinRSMod-2026.pptx`, slides
67--71, for a single dependent variable, with the time index shifted forward
one period and in this report's notation. The general model follows slide
67 line by line: the $1\times1$ dependent variable $\pi_{t+1}$ (the slides'
$L\times1$ vector $y_t$), the exogenous variable $SPF_t$ (the slides' $z_t$),
the information set $\mathcal{F}_t$ (the slides' $I_{t-1}$), the parameter
set $\theta$, the latent chain $S_{t+1}$ (the slides' $S_t$), the function
form $\pi_{t+1}=\mu(S_{t+1},\mathcal{F}_t;\theta)+\sigma(S_{t+1};\theta)z_{t+1}$
(the slides' $\mu(S_t,I_{t-1};\theta)$ and $L\times L$ matrix $h(\cdot)$, here a
scalar that depends on the regime only), the $1\times1$ standard normal shock
$z_{t+1}$, the residual given the regime divided by the volatility ($u/\sigma$ when the mean does not switch; the slides' $L\times1$ vector
$\eta_t\sim N(0,I)$; $z$ as in the teaching notes and the GARCH sections,
user decision 2026-12-23). The regime values $\mu_{s,t+1}$ and $\sigma_s$
(the slides' $\mu_{it}$ and $h_{it}$) are defined in the list after the
equation; the slides' compact equation $y_t=\mu_{it}+h_{it}\eta_t$ is not
repeated. The conditional mean of each estimated specification follows
directly, with the subscript $S_{t+1}$ on every switching coefficient (user
requests, same day; the same day the user also removed the paragraphs on
the estimated specifications and on timing, the parameter count, and the
partial-switching block with its two odds equations, and asked for a reminder that
$\pi$ is inflation in the filtering section). The transition matrix is
$\Pi$ with elements $p_{ij}$ (the slides' $\pi$, which here denotes
inflation); $P_{t\mid t-1}=g(P_{t-1\mid t-2},I_{t-1};\theta)$ becomes
$P_{t+1\mid t}=g(P_{t\mid t-1},\mathcal{F}_t;\theta)$, and Steps 1 and 2 shift
accordingly. The likelihood $\ln L(\theta)$ conditions on $\mathcal{F}_0$,
dropping the slides' $\ln f(y_0)$. The slides contain no smoother; the
smoother derivation (joint probabilities from the first-order property and
Bayes' rule, then the marginal and vector forms) was written for this
document.

**Earlier notation.** Earlier versions of this document denoted the same
regime by $Z_t$, defined as the regime that generates $\pi_{t+1}$, numbered
regimes from 0, and wrote the information set as $I_t$, the standard normal
shock as $z_{t+1}$ (from 2026-12-19 to 2026-12-23 as $\varepsilon_{t+1}$), and
regime probabilities as $P_{t+1\mid t}(j)$. From 2026-12-22 to 2026-12-23 the
main text presented only the two-regime ARX(1,1) example and the general
case was a report appendix; on 2026-12-23 each general step was briefly
followed by a two-regime ARX(1,1) illustration in grey type, first in the
slides' symbols ($y$, $z$ for SPF, $h$, $\eta$, $\mathcal{L}$) and then in this
report's notation, until the user asked for the general model alone with
the mean of every specification written out. Only the notation and
presentation have changed (2026-12-19, 2026-12-22, and 2026-12-23, at the
advisor's and the user's request); the estimates have not. The
[derivation-to-code audit](notation_audit/report.md) uses the $Z_t$
notation, in which $Z_t=e_i$ means $S_{t+1}=i$.

**Likelihood checks.** `RegimeSwitching/check_teaching_note_likelihood.py`
implements the filter literally, with numpy and the saved parameters only,
and writes `RegimeSwitching/timing_check/teaching_note_likelihood_check.csv`.
On 2026-12-19 it reproduced the saved log likelihood of all 28 reported
specifications (14 quarterly, 14 monthly) to within $5.1\times10^{-12}$, and
of 36 of the 38 saved specifications to within $6.8\times10^{-12}$. The two
exceptions are the quarterly three-regime ARX(2,1) and ARX(2,2)
specifications with only the volatility switching. Their selected optima
have a regime variance near $10^{-32}$, so their likelihoods cannot be
reproduced from the stored parameters; both fail the final-solution checks
and are not reported. An independent implementation of the filter,
smoother, and EM equations agrees with the production likelihood and with
the ex-ante, ex-post, smoothed, and joint smoothed probabilities for the 34
specifications saved before the Zero mean was added: the largest absolute
likelihood difference is below $3\times10^{-14}$ and the largest probability
difference below $8\times10^{-15}$. Separate short-sample checks sum over
every possible regime path and verify the same recursions, including the
illustrative mean-only case. These checks verify the calculations; the
final-solution checks determine which estimates enter the results. Run
`python RegimeSwitching/audit_derivation.py` to repeat the comparison
against all saved parameters, and
`python RegimeSwitching/check_teaching_note_likelihood.py` for the
likelihood check; neither re-estimates the models.

**Derivation-to-code check (2026-12-23).**
`RegimeSwitching/check_derivation_alignment.py` implements every step of
this document literally with numpy, in its notation, and compares it with
the production estimator for all 38 saved Normal estimates at both
frequencies (`timing_check/derivation_alignment.csv`). For the 28 reported
estimates, $\bar P=\Pi'\bar P$ holds to $4\times10^{-16}$, and $P_{1\mid0}$,
the ex-ante, filtered, smoothed, and joint smoothed probabilities agree
with the production results to $6\times10^{-12}$; $\ln L(\theta)$ reproduces
LogLik to $5\times10^{-12}$; one EM step at the estimate reproduces the
production mean update to $10^{-14}$ and the variance update to $10^{-12}$;
$k$, AIC, and BIC agree; and every reported estimate is labeled by
increasing volatility and has stationary AR coefficients in every regime.
The one difference is the EM transition update, described under
Expectation-Maximization: statsmodels 0.14.2
(`MarkovSwitching._em_regime_transition`) adds the smoothed transition from
the pre-sample regime into the first observation to the numerator, divides
by $\sum_{t=1}^{T}P^i_{t\mid T}$, and takes $p_{iK}$ as the residual of the
row. At the reported estimates it differs from the formula in the text by
at most $4.6\times10^{-3}$ (quarterly two-regime models; the difference is of
order $1/T$). It affects only the EM starting values, not the likelihood or
the verification of the final estimates, so the code was not changed;
changing it would require a new search to keep the saved estimates
reproducible. The two quarterly volatility-only three-regime ARX(2,1) and
ARX(2,2) optima are not reproducible from their stored parameters
(smallest volatility near $10^{-16}$) and are not reported.

**Monthly likelihood levels (2026-12-23).** The monthly log likelihoods
are positive and the three-regime switching-AR specifications reach about
117, roughly 24 above the two-regime ones and above every GARCH and BEGE
model at that frequency. The derivation-to-code check above confirms that
these values are computed correctly. Monthly inflation is measured in
percent per month, and the regime volatilities of the reported estimates
are 0.13--0.67 percentage points, so the normal densities exceed one at most dates (70 percent of
the per-observation log densities of the selected model are positive);
monthly and quarterly log likelihoods are not comparable. In the selected
ARX(2,1) model with three regimes, regimes 1 and 2 have similar
volatilities (0.132 and 0.139) and differ in persistence: regime 2
($\rho_1+\rho_2=0.67$) takes 83 percent of the smoothed probability in
1978--1981, when monthly inflation averaged 0.86 percent, and regime 1
($\rho_1=0.05$, $\rho_2=-0.35$) 59 percent in 1990--2006, when it averaged
0.23 percent; regime 3 ($\sigma=0.39$) takes the volatile months. With two
regimes one regime must absorb the volatile months, so the persistence of
calm months cannot change. The gain over the two-regime ARX(2,1) model,
24.4, comes from about 25 months (the largest: 2008M11, 1981M7, 2005M2,
1981M9, 2022M7), mostly late-1970s months of high, persistent inflation and
the months around large energy-price swings; the remaining months net
to about zero. The estimate is not degenerate (smallest volatility 0.13),
returned in all 20 perturbation refits, and was reached by 3,021 of the
5,000 starts. The higher saved optimum of the switching-AR ARX(1,1) model
with three regimes, 118.18, is degenerate: one regime has volatility 0.003
and fits mainly 1969M10--1970M4, when the published index (CPIAUCSL, reported to
one decimal from 1967 through 2006) rose by exactly 0.2 points every
month, so monthly inflation was $0.2/P_{t-1}$, a smooth deterministic path.
The final-solution check rejected it, and that specification is not
reported. The monthly results page states this in a footnote.

**Zero mean.** Zero was added on 2026-11-29 and is listed last (R18 and R19),
so the identifiers of the earlier specifications are unchanged. It is not
part of the report (user decision 2026-12-22); its estimates remain in the
result CSV files.

**Search settings.** Bekaert et al. do not specify the optimizer, number or
distribution of starts, EM initialization, perturbation size, or numerical
return tolerance; the values above document this implementation of their
procedure. Each Gaussian specification uses 5,000 independent initial
parameter vectors, including start 1, drawn from the full-sample OLS ranges
and uniform Dirichlet transition rows. This replaced the former
default-plus-perturbation initialization. Up to 1,000 EM iterations improve
each start (raised from 50 on 2026-11-11 at the user's request; in a
40-start test on the leading quarterly specification, more EM iterations
brought more starts to the best optimum without longer run times). The
transition probabilities use a multinomial-logit parameterization and the
variances $\sigma_s^2=\zeta_s^2$. In the perturbation refits, L-BFGS uses
`pgtol=1e-7` and `factr=1e4`, and BFGS uses `gtol=1e-7`; parameter
differences are recorded after variance ordering as an additional
diagnostic. Each initial start and verification refit has a reproducible
seed, and verification occurs once per collected specification, so
changing the Grid block size does not change the procedure. Search blocks
from different initialization methods are not combined.

**EM mean update.** On 2026-11-12, I corrected the Gaussian EM mean update
to estimate shared and switching coefficients jointly. At each iteration it
minimizes $\sum_t\sum_sP^s_{t+1\mid T}(\pi_{t+1}-\mu_{s,t+1})^2/\sigma_s^2$ at
the preceding volatility estimates, with equality restrictions on shared
coefficients. A stacked weighted least-squares solve implements this
update; the weighted residual sums of squares then update the variances.
The statsmodels 0.14.2 initializer instead estimates shared coefficients by
pooled OLS before estimating switching coefficients. That shortcut need not
maximize the mean-block EM objective. It does not invalidate the final
joint likelihood optimization, but it can change which local optimum the
search reaches. This correction was motivated by comparison with the
weighted M-step in
[`TenuousBeliefs`, `QuantMFR`](https://github.com/lphansen/TenuousBeliefs/tree/QuantMFR),
commit `f207800b7927f175839ebb74bc6c9187741afc09`. That repository estimates a
multivariate VAR with all coefficients switching; its equations cannot be
substituted directly for the inflation models with shared SPF coefficients.
No ridge penalty or variance floor is added. Search blocks from before this
correction are not combined with the corrected search. See
[the estimation audit](audit_20261112/report.md) for the code comparison and
empirical results.

**Removed cutoffs and the variance floor.** Following the user's decision
on 2026-11-10 to use the paper's stated procedure, I impose neither the
former $10^{-4}$ transition-probability cutoff nor the former variance floor
$\max\{10^{-6},10^{-3}\widehat{\operatorname{Var}}(y)\}$. The 2026-11-11
search found degenerate optima in several switching-AR specifications, with
a regime variance between $10^{-31}$ and $10^{-4}$. The user decided on
2026-11-12 to keep the floor removed and to rely on the final-solution
verification to reject degenerate optima. If the saved parameters of an
optimum do not reproduce its saved likelihood to $10^{-6}$, it is recorded
as `likelihood_not_reproducible` and is not verified. Only the selected
optimum of each specification is stored, so a specification whose selected
optimum fails verification is excluded from the results tables; its
likelihood, smallest regime variance, and rejection reason remain in the
diagnostic CSV files. The regime-specific AR stationarity check is an
assumption of the inflation application; the paper's benchmark return
equation has no AR coefficients.

**Student-t option.** Only Normal specifications enter the results tables.
The optional `--include-student-t` robustness exercise retains its
documented $2.05<\nu_k<200$ estimation transform and
$2.05+10^{-6}<\nu_k<80$ collection restriction, and its starting values
retain their previous construction; it is not part of the paper's Gaussian
procedure.

**Sample-averaged moments.** The source best-model pages (not the report)
also give the exact moments of the sample-averaged predictive distribution
$\bar f_T(y)=T^{-1}\sum_t\sum_sP^s_{t+1\mid t}\,f(y\mid S_{t+1}=s,\mathcal{F}_t)$,
which chooses a sample date uniformly and then draws inflation from its
fitted forecast distribution. With $M=T^{-1}\sum_t\hat{\pi}_{t+1}$ and
$b_t=\hat{\pi}_{t+1}-M$, its central moments are
$V=T^{-1}\sum_t(v_{t+1}+b_t^2)$,
$A_3=T^{-1}\sum_t(a_{3,t+1}+3b_tv_{t+1}+b_t^3)$, and
$A_4=T^{-1}\sum_t(a_{4,t+1}+4b_ta_{3,t+1}+6b_t^2v_{t+1}+b_t^4)$; the reported
mean, variance, skewness, and kurtosis are $M$, $V$, $A_3/V^{3/2}$, and
$A_4/V^2$. For the forecast residual, the mean is zero and the central
moments are the averages of $v_{t+1}$, $a_{3,t+1}$, and $a_{4,t+1}$. These are
not stationary unconditional moments of inflation, which would require the
joint stationary law of the regressors and $S_{t+1}$, including a law of
motion for SPF. The scaled regime shock $\sigma_{S_{t+1}}z_{t+1}$
does have stationary moments without an SPF model: mean and skewness zero,
variance $\sum_s\bar P_s\sigma_s^2$, and kurtosis
$3\sum_s\bar P_s\sigma_s^4/(\sum_s\bar P_s\sigma_s^2)^2$. When the mean
switches, $u_{t+1}=d_{s,t}+\sigma_sz_{t+1}$ in regime $s$, so the
forecast residual and the scaled shock differ. The source pages also show
the empirical CDFs of the four conditional moments.

**Running the search.** Quarterly estimation uses
`DataSummary/Aggregate_CPI_inflation_Quarterly.pkl` and monthly estimation
`DataSummary/Aggregate_CPI_inflation_Monthly.pkl`. Production runs use the
CBS Grid:

```bash
bash RegimeSwitching/submit_regime_switching_grid.sh submit
```

Each frequency has one job per block of 1,000 starts for each
specification, followed by a collector that runs the final-solution checks
and writes `results/` (quarterly) or `results_monthly/` (monthly). All search
blocks must use the current methodology; old blocks selected under the
removed cutoffs cannot be reused as a complete search of the expanded set.
Each run keeps a frozen copy of its estimator, a job list, and checksums of
the code and input datasets. The collected
`regime_switching_initialization.json` records the full-sample OLS
coefficient estimates, HAC standard errors, residual scale, and scale
standard error used to construct the draw ranges. For sequential monthly
estimation:

```bash
python RegimeSwitching/estimate_regime_switching_models.py \
    --data-path DataSummary/Aggregate_CPI_inflation_Monthly.pkl \
    --output-dir RegimeSwitching/results_monthly
```

Saved provisional estimates can be relabeled and locally verified with:

```bash
python RegimeSwitching/estimate_regime_switching_models.py --verify-saved
python RegimeSwitching/estimate_regime_switching_models.py --verify-saved \
    --data-path DataSummary/Aggregate_CPI_inflation_Monthly.pkl \
    --output-dir RegimeSwitching/results_monthly
```

This checks the saved sample window, observation count, and recomputed
likelihood before verification. It does not repeat the initial search.
Reports identify saved searches that used the former cutoffs: those
searches must be rerun before claiming likelihood-best selection over the
expanded admissible set. `regime_switching_stability_attempts.csv` records
every verification refit, including failed or non-returning attempts. The
initial-search attempt log retains the optimizer's original state indices
in failure diagnostics; selected parameters and report probability paths
use the common variance ordering. `--report-only` rebuilds reports and
variance labels without performing optimization or inventing a missing
verification result.

**Outputs.** `regime_moments.py` implements the moment formulas and
`regime_diagnostics.py` the search and nesting diagnostics; `report_regime_moments.py` regenerates both frequencies'
results and best-model pages, the moment outputs, and the diagnostics
without re-estimation or rewriting the saved estimates. Each results folder
contains `regime_switching_diagnostics.csv` (for every reported estimate,
the admissible starts and the starts that reached the reported optimum),
`best_model_regime_classification.csv` and
`best_model_regime_sample_means.csv` (the date assignments and the sample
means by regime), `best_model_conditional_moments.csv`,
`best_model_conditional_moment_quantiles.csv`,
`best_model_moment_summary.csv`, `best_model_variance_decomposition.csv`
(the conditional variance, its innovation-variance part, and its jump
term by date),
`best_model_stationary_probabilities.csv`, and the empirical-CDF figure in
PNG and PDF formats.
