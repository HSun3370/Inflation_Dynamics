"""Current certified BEGE density and modular estimation interfaces."""

from .density import (
    DensityRouteTracker,
    bege_logpdf,
    bege_logpdf_with_partials,
    density_engine_info,
    log_hyperu_integral,
    log_hyperu_integral_derivatives,
)
from .estimation import BEGEFit, default_initial_guess, estimate_bege
from .model import (
    BEGEModel,
    DEFAULT_BOUNDS,
    FilterResult,
    LikelihoodEvaluation,
    PARAMETER_NAMES,
    filter_states,
)

__all__ = [
    "BEGEFit",
    "BEGEModel",
    "DEFAULT_BOUNDS",
    "DensityRouteTracker",
    "FilterResult",
    "LikelihoodEvaluation",
    "PARAMETER_NAMES",
    "bege_logpdf",
    "bege_logpdf_with_partials",
    "default_initial_guess",
    "density_engine_info",
    "estimate_bege",
    "filter_states",
    "log_hyperu_integral",
    "log_hyperu_integral_derivatives",
]

__version__ = "1.0.0"
