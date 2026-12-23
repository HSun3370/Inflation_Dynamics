# Current BEGE density and estimation code

This directory is a self-contained Python package for the current BEGE
implementation. It contains:

- a certified, route-batched analytical BEGE log-density evaluator;
- a positive-integral terminal fallback for difficult parameter regions;
- analytical first derivatives with respect to the innovation, both shape
  parameters, and both scale parameters;
- a transparent filter for the two time-varying BEGE shape states; and
- a modular 11-parameter maximum-likelihood pipeline using the analytical
  score and L-BFGS-B.

Only the current production methodology is included. The public functions are
small and dependency-injectable so that the density or the complete likelihood
can be embedded in another project.

## Environment setup

Python 3.10 or newer is required. From this `code` directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

Numba is installed through `requirements.txt` to accelerate the recurrence
loops. The package remains functional without Numba if it is installed with
`python -m pip install -e .` instead.

## Density API

```python
import numpy as np
from bege_current import bege_logpdf, bege_logpdf_with_partials

u = np.array([-1.0, 0.2, 1.5])
p = np.array([2.0, 2.1, 2.2])
n = np.array([1.5, 1.6, 1.7])

log_density = bege_logpdf(u, p, n, sigma_p=0.8, sigma_n=1.1)
log_density, partials = bege_logpdf_with_partials(
    u, p, n, sigma_p=0.8, sigma_n=1.1
)
```

The last axis of `partials` is ordered as
`(innovation, p, n, sigma_p, sigma_n)`. Inputs `u`, `p`, and `n` broadcast;
the two scales are scalar. A `DensityRouteTracker` can be passed through
`route_tracker=` when route diagnostics are required.

## Likelihood and estimation API

The parameter order is:

```text
mu, p_bar, sigma_p, rho_p, n_bar, sigma_n, rho_n,
phi_p_positive, phi_p_negative, phi_n_positive, phi_n_negative
```

The state equations use the sign of the preceding centered innovation. Unless
an explicit presample state is supplied, the filter initializes the shapes at
the zero-shock fixed points `p_bar/(1-rho_p)` and `n_bar/(1-rho_n)`. This is a
declared initialization convention; it is not presented as an unconditional
moment identity. State clipping is not used. A nonpositive state rejects the
candidate parameter vector.

```python
from bege_current import BEGEModel, default_initial_guess, estimate_bege

model = BEGEModel(initial_state=None)
start = default_initial_guess(returns)
evaluation = model.log_likelihood_and_score(returns, start)
fit = estimate_bege(returns, start, model=model)

print(fit.log_likelihood)
print(fit.parameter_dict)
```

To plug the density into an existing likelihood, call `bege_logpdf` directly.
To plug a different compatible density into this filter, construct `BEGEModel`
with `density=` and `density_with_partials=` callables matching the public
signatures. To use a fixed presample state, pass
`BEGEModel(initial_state=(p0, n0))`.

## Example

The example simulates a deterministic-seed BEGE sample and runs the complete
estimation interface:

```bash
python examples/run_estimation.py
```

For a quick installation check:

```bash
python examples/run_estimation.py --smoke
```

## Reproducibility notes

- `pyproject.toml` defines the package and minimum dependency versions.
- `requirements.txt` installs the package in editable mode with the optional
  compiled acceleration.
- The numerical policy is fixed by the public density functions; callers do
  not select unchecked special-function routes.
- Parallel terminal integrations can be enabled with `terminal_workers=` and
  `terminal_executor="thread"` or `"process"`.
