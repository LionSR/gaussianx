"""Intrinsic non-Kähler variational geometry, Krylov methods, and Chart B of the quantum SK model.

This package depends only on JAX and NumPy and never imports `gaussianx.vqs` or
`gaussianx.models`.
"""

from . import krylov, laplacian, manifolds, phase, projection, spin_cartan, tangent
from .laplacian import forward_laplacian
from .manifolds import (
    EuclideanManifold,
    GrassmannManifold,
    Manifold,
    OrthogonalGroupManifold,
    SymplecticGroupManifold,
    UnitaryGroupManifold,
    cayley_unitary,
    project_grassmann,
    project_hfb_uv,
    retract_bloch,
    retract_hfb_uv,
    retract_orthonormal,
    retract_su2,
    so_matrix_log,
    symplectic_inverse,
    tree_frob_inner,
    wirtinger_to_euc,
)
from .phase import PhasedState, berry_phase_rhs, plaquette_chern_number
from .projection import conserve_projector, project_flow
from .tangent import (
    TangentGeometry,
    eigh,
    expm,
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
    "cayley_unitary",
    "conserve_projector",
    "eigh",
    "expm",
    "forward_laplacian",
    "kahler_defect",
    "krylov",
    "laplacian",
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
    "retract_su2",
    "safe_svd",
    "so_matrix_log",
    "spin_cartan",
    "symmetric_function",
    "symplectic_inverse",
    "tangent",
    "tree_frob_inner",
    "whitened_decompose",
    "wirtinger_to_euc",
]
