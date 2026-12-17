r"""Optional tensor-network adapter (`VarGaussX[tn]` $\times$ `quimb`) for NGSMPS.

Not imported by core `vargaussx`; all `quimb` imports are deferred to call sites
so `import vargaussx` and `import vargaussx.tn` remain 100% pure JAX until a
tensor-network solver is explicitly invoked.
"""

from .mpo_builder import (
    build_effective_hubbard_mpo,
    exact_ket_to_mps,
    mps_to_exact_ket,
    snake_order_2d,
)
from .quimb_backend import QuimbMPSBackend, QuimbMPSConfig

__all__ = [
    "QuimbMPSBackend",
    "QuimbMPSConfig",
    "build_effective_hubbard_mpo",
    "exact_ket_to_mps",
    "mps_to_exact_ket",
    "snake_order_2d",
]
