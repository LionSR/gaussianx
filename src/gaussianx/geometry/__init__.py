"""Intrinsic non-Kähler variational geometry, horizontal lifts, Krylov, and Chart B QSK.

This package depends only on JAX/NumPy and NEVER imports `gaussianx.vqs` or
`gaussianx.models`, keeping the geometric engine completely decoupled from
specific variational state representations.
"""

from . import horizontal, krylov, phase, projection, spin_cartan, tangent
from .phase import PhasedState, berry_phase_rhs
from .projection import conserve_projector, entropy_velocity, project_flow
from .tangent import (
    TangentGeometry,
    kahler_defect,
    masked_symmetric_solve,
    masked_symplectic_solve,
    real_chart,
    safe_svd,
    symmetric_function,
    whitened_decompose,
)

__all__ = [
    "PhasedState",
    "TangentGeometry",
    "berry_phase_rhs",
    "conserve_projector",
    "entropy_velocity",
    "horizontal",
    "kahler_defect",
    "krylov",
    "masked_symmetric_solve",
    "masked_symplectic_solve",
    "phase",
    "project_flow",
    "projection",
    "real_chart",
    "safe_svd",
    "spin_cartan",
    "symmetric_function",
    "tangent",
    "whitened_decompose",
]
