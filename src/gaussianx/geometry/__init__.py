"""Intrinsic non-Kähler variational geometry, horizontal lifts, Krylov, and Chart B QSK.

This package depends only on JAX/NumPy and NEVER imports `gaussianx.vqs` or
`gaussianx.models`, keeping the geometric engine completely decoupled from
specific variational state representations.
"""

from . import horizontal, krylov, manifolds, phase, projection, spin_cartan, tangent
from .manifolds import (
    EuclideanManifold,
    GrassmannManifold,
    Manifold,
    OrthogonalGroupManifold,
    SymplecticGroupManifold,
    UnitaryGroupManifold,
    project_grassmann,
    project_hfb_uv,
    retract_bloch,
    retract_hfb_uv,
    retract_orthonormal,
    so_matrix_log,
    tree_frob_inner,
    wirtinger_to_euc,
)
from .phase import PhasedState, berry_phase_rhs, plaquette_chern_number
from .projection import conserve_projector, entropy_velocity, project_flow
from .tangent import (
    TangentGeometry,
    kahler_defect,
    lowest_projector,
    masked_symmetric_solve,
    masked_symplectic_solve,
    real_chart,
    safe_svd,
    symmetric_function,
    whitened_decompose,
)

__all__ = [
    "EuclideanManifold",
    "GrassmannManifold",
    "Manifold",
    "OrthogonalGroupManifold",
    "PhasedState",
    "SymplecticGroupManifold",
    "TangentGeometry",
    "UnitaryGroupManifold",
    "berry_phase_rhs",
    "conserve_projector",
    "entropy_velocity",
    "horizontal",
    "kahler_defect",
    "krylov",
    "lowest_projector",
    "manifolds",
    "masked_symmetric_solve",
    "masked_symplectic_solve",
    "phase",
    "plaquette_chern_number",
    "project_flow",
    "project_grassmann",
    "project_hfb_uv",
    "projection",
    "real_chart",
    "retract_bloch",
    "retract_hfb_uv",
    "retract_orthonormal",
    "safe_svd",
    "so_matrix_log",
    "spin_cartan",
    "symmetric_function",
    "tangent",
    "tree_frob_inner",
    "whitened_decompose",
    "wirtinger_to_euc",
]
