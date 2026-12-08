"""IVON (Improved Variational Online Newton) optimizer for JAX/Optax."""

from ivon._ivon import (
    IVONState,
    ScaleByIVONState,
    ivon,
    ivon_mean_params,
    ivon_sample_params,
    scale_by_ivon,
)

__version__ = "0.1.0"

__all__ = [
    "IVONState",
    "ScaleByIVONState",
    "__version__",
    "ivon",
    "ivon_mean_params",
    "ivon_sample_params",
    "scale_by_ivon",
]
