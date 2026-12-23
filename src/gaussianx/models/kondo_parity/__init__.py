r"""Parity-decoupled quantum impurity models: Kondo, two-impurity Kondo, SC-Kondo, and Anderson.

Reusable JAX-native Hamiltonians, lattice builders, exact observables, BCS/Fermi-sea
parity seeds, and TDVP ground-state / quench drivers built on gaussianx's root-free
`SpinParityDecoupling`, `TwoSpinParityDecoupling`, and `AndersonParity` transformations:

- `ParityKondoHamiltonian`: `mode="spin_up"` (`1801.05825` / `1802.03861`) and
  `mode="global_sc"` (`2501.05562` Kondo impurity in an attractive Hubbard SC bath).
- `TwoImpurityKondoHamiltonian`: two spin-$1/2$ Kondo impurities in a normal or
  attractive-Hubbard SC bath decoupled via global $\mathrm{SU}(2)$ $\pi$-rotations.
- `AndersonParityHamiltonian`: pure Anderson impurity model (`1904.00932`) with
  exact $\mathrm{SU}(2)$-symmetric spin correlations and Appendix C spectral function.
- **Lattice builders:** `folded_kondo_chain`, `sc_kondo_lattice`, `sc_kondo_chain`, `sc_kondo_two_leads`,
  `sc_kondo_square_2d`, `two_lead_kondo_chain`, and `anderson_chain`.
- **Solvers, seeds & analysis:** `kondo_singlet_seed`, `kondo_fermi_sea_seed`,
  `two_lead_fermi_sea_seed`, `two_lead_singlet_seed`, `two_impurity_kondo_seed`, `bcs_gap_profile`,
  `bcs_parity_seeds`, `anderson_seed`,
  `solve_parity_ground`, `bethe_ansatz_magnetization`
  (`1802.03861` Eq. 48), `yosida_anisotropic_energy_and_m`, `yosida_spin_correlation_z`,
  `extract_kondo_length`, `kondo_cloud_radius`, `harmonic_dc_ac`, and `differential_conductance`.

**Mode-ordering conventions** (matching gaussianx `SpinParityDecoupling`):

- Kondo / SC-Kondo ($n_{\mathrm{modes}} = 2L$): $(\downarrow_0 \dots \downarrow_{L-1},\, \uparrow_0 \dots \uparrow_{L-1})$.
- Anderson ($n_{\mathrm{modes}} = 1 + 2L$): $(f,\, \downarrow_0 \dots \downarrow_{L-1},\, \uparrow_0 \dots \uparrow_{L-1})$.
- Nambu covariance $\Gamma_f = \langle C C^\dagger \rangle$ with $C = (c, c^\dagger)^{\mathsf{T}}$,
  so $\rho_{ab} = \langle c_a^\dagger c_b \rangle = (\Gamma_f)_{n+a,\,n+b}$ and
  $F_{ab} = \langle c_a c_b \rangle = (\Gamma_f)_{a,\,n+b}$.
"""

from ._common import LeadProfiles, SpinCorrelations
from .analytics import (
    bethe_ansatz_magnetization,
    differential_conductance,
    extract_kondo_length,
    harmonic_dc_ac,
    kondo_cloud_radius,
    yosida_anisotropic_energy_and_m,
    yosida_spin_correlation_z,
)
from .anderson import AndersonParityHamiltonian, anderson_chain
from .d4 import (
    D4BlockFermionState,
    D4SCKondoHamiltonian,
    D4SquareGeometry,
    build_d4_square_geometry,
    d4_bcs_parity_seeds,
    d4_sc_bulk_gap,
    sc_kondo_square_2d_d4,
    solve_d4_ground,
)
from .kondo import (
    ParityKondoHamiltonian,
    TwoImpurityKondoHamiltonian,
    folded_kondo_chain,
    junction_current,
    lead_profiles,
    sc_kondo_chain,
    sc_kondo_lattice,
    sc_kondo_square_2d,
    sc_kondo_two_leads,
    two_lead_kondo_chain,
    unfold_spin_correlations,
)
from .seeds import (
    anderson_seed,
    bcs_gap_profile,
    bcs_parity_seeds,
    kondo_fermi_sea_seed,
    kondo_singlet_seed,
    two_impurity_kondo_seed,
    two_lead_fermi_sea_seed,
    two_lead_singlet_seed,
)
from .solvers import project_pure_fermion, solve_parity_ground

__all__ = [
    "AndersonParityHamiltonian",
    "D4BlockFermionState",
    "D4SCKondoHamiltonian",
    "D4SquareGeometry",
    "LeadProfiles",
    "ParityKondoHamiltonian",
    "SpinCorrelations",
    "TwoImpurityKondoHamiltonian",
    "anderson_chain",
    "anderson_seed",
    "bcs_gap_profile",
    "bcs_parity_seeds",
    "bethe_ansatz_magnetization",
    "build_d4_square_geometry",
    "d4_bcs_parity_seeds",
    "d4_sc_bulk_gap",
    "differential_conductance",
    "extract_kondo_length",
    "folded_kondo_chain",
    "harmonic_dc_ac",
    "junction_current",
    "kondo_cloud_radius",
    "kondo_fermi_sea_seed",
    "kondo_singlet_seed",
    "lead_profiles",
    "project_pure_fermion",
    "sc_kondo_chain",
    "sc_kondo_lattice",
    "sc_kondo_square_2d",
    "sc_kondo_square_2d_d4",
    "sc_kondo_two_leads",
    "solve_d4_ground",
    "solve_parity_ground",
    "two_impurity_kondo_seed",
    "two_lead_fermi_sea_seed",
    "two_lead_kondo_chain",
    "two_lead_singlet_seed",
    "unfold_spin_correlations",
    "yosida_anisotropic_energy_and_m",
    "yosida_spin_correlation_z",
]
