r"""Optional thin `quimb` tensor-network bridge (`gaussianx[tn]`) and NGSMPS engine.

Delegates MPS/MPO storage, compression, Givens gate splitting, and DMRG2 directly
to `quimb.tensor` while providing:

- `sites`: unified local Hilbert spaces (`SpinfulFermionSite`, `SpinlessFermionSite`,
  `BosonSite`, `SpinSite`) — pure JAX/NumPy,
- `mpo_builder`: general multi-statistics `OperatorSum` $\to$ `quimb` MPO compiler
  and `ExactKet` $\leftrightarrow$ `quimb` MPS converters,
- `tdvp`: symmetric 2-site real- and imaginary-time TDVP directly on `quimb` MPS/MPO,
- `observables`: one transfer-matrix kernel (`MPSTransfer`) for MPS expectation values,
- `quimb_backend`: `QuimbMPSBackend` (`MatterBackend`) and multi-statistics `solve_dmrg2`,
- `gaussian_init`: Fishman–White Gaussian/Slater $\to$ `quimb` MPS Givens bridge,
- `ngsmps`: generalized nonlocal Hubbard–Holstein & spinless Holstein NGSMPS
  (`arXiv:2607.08176`), including natural-gradient $\mathcal{C}^{-1}$ / Riccati-$\Gamma_{pp}$
  phonon flow and dressed 4-point Cooper-pair correlators.

All `quimb` imports are strictly deferred to call sites so `import gaussianx`
and `import gaussianx.tn` never load `quimb` or `cotengra`.
"""

from .clustered_dicke import ClusteredDicke, ClusteredDickeObservables, ClusteredDickeState
from .dicke_ising import (
    make_dicke_ising_dmrg_spin_solver,
    make_spin_boson_seed_mps,
    make_spin_seed_mps,
    solve_dicke_ising_reference_dmrg,
    solve_ising_mixed_field_dmrg,
)
from .gaussian_init import (
    GivensGate,
    apply_givens_circuit_to_mps,
    correlation_matrix_to_givens_circuit,
    slater_to_mps,
    spin_slater_to_mps,
)
from .mpo_builder import (
    build_effective_hubbard_mpo,
    build_mpo,
    exact_ket_to_mps,
    mps_to_exact_ket,
    normalize_site_order,
    product_state_mps,
    random_mps,
    random_sector_mps,
    random_spinless_sector_mps,
    snake_order_2d,
    transpose_mpo_phys,
)
from .ngsmps import (
    ElectronPhononSystem,
    NGSMPSState,
    cooper_channel_bonds,
    dressed_cooper_pair_correlations,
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
    MPSTransfer,
    extract_mpo_arrays,
    extract_mps_arrays,
    mps_density_density_time_derivative,
    mps_entanglement_entropy,
    mps_expect_local,
    mps_expect_mpo,
    mps_expect_two_site,
    mps_fermion_correlations,
    mps_moments,
    mps_pair_correlations,
    mps_spin_correlations,
)
from .quimb_backend import QuimbMPSBackend, QuimbMPSConfig, solve_dmrg2
from .site_dicke import SiteDicke, SiteDickeObservables, SiteDickeState
from .sites import (
    BosonSite,
    LocalSite,
    SpinSite,
    SpinfulFermionSite,
    SpinlessFermionSite,
)
from .spin_boson import (
    SpinBosonNGSMPSState,
    SpinBosonObservables,
    SpinBosonTDResult,
    evolve_spin_boson_td_ngsmps,
    make_product_spin_boson_state,
    pullback_spin_hamiltonian_mpo,
    solve_spin_boson_ngsmps_ground,
    spin_boson_observables,
    z2_projected_observables,
)
from .tdvp import tdvp2_step

__all__ = [
    "BosonSite",
    "ClusteredDicke",
    "ClusteredDickeObservables",
    "ClusteredDickeState",
    "ElectronPhononSystem",
    "GivensGate",
    "LocalSite",
    "MPSTransfer",
    "NGSMPSState",
    "QuimbMPSBackend",
    "QuimbMPSConfig",
    "SiteDicke",
    "SiteDickeObservables",
    "SiteDickeState",
    "SpinBosonNGSMPSState",
    "SpinBosonObservables",
    "SpinBosonTDResult",
    "SpinSite",
    "SpinfulFermionSite",
    "SpinlessFermionSite",
    "apply_givens_circuit_to_mps",
    "build_effective_hubbard_mpo",
    "build_mpo",
    "cooper_channel_bonds",
    "correlation_matrix_to_givens_circuit",
    "dressed_cooper_pair_correlations",
    "dressed_pair_correlations",
    "effective_V_nn",
    "evolve_spin_boson_td_ngsmps",
    "exact_ket_to_mps",
    "extract_mpo_arrays",
    "extract_mps_arrays",
    "make_dicke_ising_dmrg_spin_solver",
    "make_product_spin_boson_state",
    "make_spin_boson_seed_mps",
    "make_spin_seed_mps",
    "mps_density_density_time_derivative",
    "mps_entanglement_entropy",
    "mps_expect_local",
    "mps_expect_mpo",
    "mps_expect_two_site",
    "mps_fermion_correlations",
    "mps_moments",
    "mps_pair_correlations",
    "mps_spin_correlations",
    "natural_gradient_phonon_step",
    "normalize_site_order",
    "optimal_squeezing_gamma_pp",
    "optimize_phonons_natural_gradient",
    "phonon_softening_matrix",
    "product_state_mps",
    "pullback_effective_hamiltonian",
    "pullback_spin_hamiltonian_mpo",
    "random_mps",
    "random_sector_mps",
    "random_spinless_sector_mps",
    "slater_to_mps",
    "snake_order_2d",
    "solve_dicke_ising_reference_dmrg",
    "solve_dmrg2",
    "solve_ising_mixed_field_dmrg",
    "solve_ngsmps_ground",
    "solve_spin_boson_ngsmps_ground",
    "solve_spinless_holstein_ngsmps",
    "spin_boson_observables",
    "spin_slater_to_mps",
    "tdvp2_step",
    "transpose_mpo_phys",
    "z2_projected_observables",
]
