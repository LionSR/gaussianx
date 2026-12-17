r"""Pure-JAX tensor-network engine (`gaussianx.tn`) and optional `quimb` adapter.

Not imported by core `gaussianx`; all `quimb` imports are strictly deferred to
call sites so `import gaussianx` and `import gaussianx.tn` remain 100% pure JAX
with zero optional tensor-network dependencies required for `MPS`, `MPO`,
`build_mpo`, `dmrg2`, `tdvp2_step`, `JaxMPSBackend`, and `ngsmps`.
"""

from .dmrg import DMRGResult, JaxMPSBackend, JaxMPSConfig, dmrg2
from .gaussian_init import (
    GivensGate,
    apply_givens_circuit_to_mps,
    correlation_matrix_to_givens_circuit,
    slater_to_mps,
    spin_slater_to_mps,
)
from .mpo_builder import (
    build_effective_hubbard_jax_mpo,
    build_effective_hubbard_mpo,
    build_mpo,
    exact_ket_to_jax_mps,
    exact_ket_to_mps,
    mps_to_exact_ket,
    normalize_site_order,
    snake_order_2d,
)
from .mps import MPO, MPS
from .ngsmps import (
    ElectronPhononSystem,
    GeneralizedHubbardHolstein,
    NGSMPSState,
    NaturalGradientPhononResult,
    cooper_channel_bonds,
    dressed_cooper_pair_correlations,
    dressed_one_rdm,
    dressed_pair_correlations,
    effective_V_nn,
    natural_gradient_phonon_step,
    optimal_squeezing_gamma_pp,
    optimize_phonons_natural_gradient,
    phonon_softening_matrix,
    pullback_effective_hamiltonian,
    solve_ngsmps_ground,
    solve_spinless_holstein_ngsmps,
)
from .observables import (
    mps_density_density_time_derivative,
    mps_expect_mpo,
    mps_moments,
    mps_pair_correlations,
    mps_spin_correlations,
)
from .quimb_backend import QuimbMPSBackend, QuimbMPSConfig
from .sites import (
    BosonSite,
    LocalSite,
    SpinSite,
    SpinfulFermionSite,
    SpinlessFermionSite,
)
from .tdvp import tdvp2_step

__all__ = [
    "BosonSite",
    "DMRGResult",
    "ElectronPhononSystem",
    "GeneralizedHubbardHolstein",
    "GivensGate",
    "JaxMPSBackend",
    "JaxMPSConfig",
    "LocalSite",
    "MPO",
    "MPS",
    "NGSMPSState",
    "NaturalGradientPhononResult",
    "QuimbMPSBackend",
    "QuimbMPSConfig",
    "SpinSite",
    "SpinfulFermionSite",
    "SpinlessFermionSite",
    "apply_givens_circuit_to_mps",
    "build_effective_hubbard_jax_mpo",
    "build_effective_hubbard_mpo",
    "build_mpo",
    "cooper_channel_bonds",
    "correlation_matrix_to_givens_circuit",
    "dmrg2",
    "dressed_cooper_pair_correlations",
    "dressed_one_rdm",
    "dressed_pair_correlations",
    "effective_V_nn",
    "exact_ket_to_jax_mps",
    "exact_ket_to_mps",
    "mps_density_density_time_derivative",
    "mps_expect_mpo",
    "mps_moments",
    "mps_pair_correlations",
    "mps_spin_correlations",
    "mps_to_exact_ket",
    "natural_gradient_phonon_step",
    "normalize_site_order",
    "optimal_squeezing_gamma_pp",
    "optimize_phonons_natural_gradient",
    "phonon_softening_matrix",
    "pullback_effective_hamiltonian",
    "slater_to_mps",
    "snake_order_2d",
    "solve_ngsmps_ground",
    "solve_spinless_holstein_ngsmps",
    "spin_slater_to_mps",
    "tdvp2_step",
]
