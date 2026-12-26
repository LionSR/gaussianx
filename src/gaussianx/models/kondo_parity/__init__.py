r"""Quantum impurities decoupled from their bath by a parity: Kondo, two-impurity Kondo and Anderson models.

The Hamiltonians below have passed through `SpinParityDecoupling`, `TwoSpinParityDecoupling` or
`AndersonParity` and give the energy and the observables of a Gaussian state of the electrons.
`minimizers.minimize` relaxes such a state to a ground state, and `driver.RealTime` evolves it:

- `ParityKondoHamiltonian`: `mode="spin_up"` (`1801.05825` / `1802.03861`) and
  `mode="global_sc"` (`2501.05562` Kondo impurity in an attractive Hubbard SC bath).
- `TwoImpurityKondoHamiltonian`: two spin-$1/2$ Kondo impurities in a normal or
  attractive-Hubbard SC bath decoupled via global $\mathrm{SU}(2)$ $\pi$-rotations.
- `AndersonParityHamiltonian`: Anderson impurity with one or several leads (`1904.00932`), with the
  currents, spin correlations and spectral function. `SpinNumberPenalty` holds the electron numbers of
  both spins during a time evolution.
- **Lattice builders:** `folded_kondo_chain`, `sc_kondo_lattice`, `sc_kondo_chain`, `sc_kondo_square_2d`,
  `sc_kondo_square_2d_d4`, `two_lead_kondo_chain`, `anderson_chain`, and `anderson_two_leads`.
- **Initial states:** `kondo_singlet_seed`, `kondo_fermi_sea_seed`, `two_lead_fermi_sea_seed`,
  `two_lead_singlet_seed`, `two_impurity_kondo_seed`, `bcs_parity_seeds`, `d4_bcs_parity_seeds`,
  and `anderson_seed`.
- **Analysis:** `bethe_ansatz_magnetization` (`1802.03861` Eq. 48), `yosida_anisotropic_energy_and_m`,
  `yosida_spin_correlation_z`, `extract_kondo_length`, `kondo_cloud_radius`, `harmonic_dc_ac`, and
  `differential_conductance`.

**Mode-ordering conventions** (matching gaussianx `SpinParityDecoupling`):

- Kondo / SC-Kondo ($n_{\mathrm{modes}} = 2L$): $(\downarrow_0 \dots \downarrow_{L-1},\, \uparrow_0 \dots \uparrow_{L-1})$.
- Anderson ($n_{\mathrm{modes}} = 1 + 2L$): $(f,\, \downarrow_0 \dots \downarrow_{L-1},\, \uparrow_0 \dots \uparrow_{L-1})$.
- Nambu covariance $\Gamma_f = \langle C C^\dagger \rangle$ with $C = (c, c^\dagger)^{\mathsf{T}}$,
  so $\rho_{ab} = \langle c_a^\dagger c_b \rangle = (\Gamma_f)_{n+a,\,n+b}$ and
  $F_{ab} = \langle c_a c_b \rangle = (\Gamma_f)_{a,\,n+b}$.
"""

from ._common import SpinCorrelations
from .analytics import (
    bethe_ansatz_magnetization,
    differential_conductance,
    extract_kondo_length,
    harmonic_dc_ac,
    kondo_cloud_radius,
    yosida_anisotropic_energy_and_m,
    yosida_spin_correlation_z,
)
from .anderson import (
    AndersonObservables,
    AndersonParityHamiltonian,
    SpinNumberPenalty,
    anderson_chain,
    anderson_two_leads,
)
from .d4 import (
    D4BlockFermionState,
    D4SCKondoHamiltonian,
    D4SquareGeometry,
    build_d4_square_geometry,
    d4_bcs_parity_seeds,
    d4_sc_bulk_gap,
    sc_kondo_square_2d_d4,
)
from .kondo import (
    ParityKondoHamiltonian,
    TwoImpurityKondoHamiltonian,
    folded_kondo_chain,
    sc_kondo_chain,
    sc_kondo_lattice,
    sc_kondo_square_2d,
    two_lead_kondo_chain,
    unfold_spin_correlations,
)
from .seeds import (
    anderson_seed,
    bcs_parity_seeds,
    kondo_fermi_sea_seed,
    kondo_singlet_seed,
    two_impurity_kondo_seed,
    two_lead_fermi_sea_seed,
    two_lead_singlet_seed,
)

__all__ = [
    "AndersonObservables",
    "AndersonParityHamiltonian",
    "D4BlockFermionState",
    "D4SCKondoHamiltonian",
    "D4SquareGeometry",
    "ParityKondoHamiltonian",
    "SpinCorrelations",
    "SpinNumberPenalty",
    "TwoImpurityKondoHamiltonian",
    "anderson_chain",
    "anderson_seed",
    "anderson_two_leads",
    "bcs_parity_seeds",
    "bethe_ansatz_magnetization",
    "build_d4_square_geometry",
    "d4_bcs_parity_seeds",
    "d4_sc_bulk_gap",
    "differential_conductance",
    "extract_kondo_length",
    "folded_kondo_chain",
    "harmonic_dc_ac",
    "kondo_cloud_radius",
    "kondo_fermi_sea_seed",
    "kondo_singlet_seed",
    "sc_kondo_chain",
    "sc_kondo_lattice",
    "sc_kondo_square_2d",
    "sc_kondo_square_2d_d4",
    "two_impurity_kondo_seed",
    "two_lead_fermi_sea_seed",
    "two_lead_kondo_chain",
    "two_lead_singlet_seed",
    "unfold_spin_correlations",
    "yosida_anisotropic_energy_and_m",
    "yosida_spin_correlation_z",
]
