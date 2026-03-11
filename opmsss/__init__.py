"""OPM AMM / SSS utilities."""

from .amm import (
    adaptive_multipole_model,
    apply_amm_to_forward,
    compute_proj_amm,
)
from .itsss import (
    apply_itsss_to_forward,
    compute_proj_itsss,
    iterated_signal_space_separation,
)
from .msss import (
    apply_msss_to_forward,
    compute_proj_msss,
    multiorigin_signal_space_separation,
    optimize_msss_origins,
)
from .projector import OPMSSSProjector, read_opmsss_projector

__all__ = (
    "adaptive_multipole_model",
    "apply_amm_to_forward",
    "apply_itsss_to_forward",
    "apply_msss_to_forward",
    "compute_proj_amm",
    "compute_proj_itsss",
    "compute_proj_msss",
    "iterated_signal_space_separation",
    "multiorigin_signal_space_separation",
    "OPMSSSProjector",
    "optimize_msss_origins",
    "read_opmsss_projector",
)
