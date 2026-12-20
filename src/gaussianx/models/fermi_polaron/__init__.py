r"""1D and 2D Lee–Low–Pines (LLP) Fermi polaron models, solvers, RPA, and spectroscopy.

Reusable pure-JAX/NumPy implementation of the non-Gaussian variational formalism
for a mobile impurity in a spinless Fermi sea:

- **1D LLP Fermi polaron** (Dolgirev et al., [`arXiv:2008.02416`](https://arxiv.org/abs/2008.02416)):
  `FermiPolaron1D`, `solve_1d_polaron`, `rpa_collective_modes_1d`,
  `evolve_1d_ramsey`, `pair_correlator_1d`, `momentum_distribution_1d`,
  and exact McGuire (1965, 1966) Bethe ansatz dispersion benchmarks.
- **2D LLP Fermi polaron in angular-momentum radial channels** (Qu et al.,
  [`arXiv:2209.10998`](https://arxiv.org/abs/2209.10998), Eqs. 18–24, 31–34):
  `FermiPolaron2DRadial`, `coupling_2d_radial`, `solve_2d_radial`,
  `molecular_wavefunction_radial`, `residue_radial`, and `evolve_2d_radial_ramsey`.
- **2D LLP Fermi polaron on a Cartesian periodic box** at arbitrary total momentum
  $\mathbf{K}_0$ (`arXiv:2209.10998`, Eqs. 4–14): `FermiPolaron2DCartesian`,
  `coupling_2d_cartesian`, and `solve_2d_cartesian`.
- **3D heavy-impurity Fermi polaron via exact FDA** (Schmidt et al.,
  [`arXiv:1702.08587`](https://arxiv.org/abs/1702.08587)): `heavy_fda` submodule
  providing the two-channel Anderson–Fano model, exact finite-$T$ Ramsey/spin-echo
  overlaps, RF absorption spectra, Fumi's theorem, Toeplitz determinant rates,
  bosonization branch functions, and Braaten–Tan OPE high-frequency tails.

Conventions follow `NOTATION.md`: $\Gamma_{kk'} = \langle c_k^\dagger c_{k'} \rangle$
is the lower-right normal block of `FermionGaussian.Gamma_f`, and pure Slater states
with orthonormal orbital columns $X \in \mathbb{C}^{N_{\mathrm{modes}} \times N_{\mathrm{occ}}}$
satisfy $\Gamma = X^* X^{\mathsf{T}}$.
"""

from . import heavy_fda
from ._common import broadened_dos, ramsey_spectrum, residue
from .cartesian_2d import (
    FermiPolaron2DCartesian,
    Polaron2DCartesianSolution,
    coupling_2d_cartesian,
    solve_2d_cartesian,
)
from .polaron_1d import (
    FermiPolaron1D,
    Polaron1DSolution,
    Ramsey1DResult,
    evolve_1d_ramsey,
    find_zero_velocity_momentum,
    mcguire_1d_dispersion,
    mcguire_1d_ground_energy,
    momentum_distribution_1d,
    pair_correlator_1d,
    plasmon_1d_dispersion,
    rpa_collective_modes_1d,
    solve_1d_polaron,
)
from .radial_2d import (
    FermiPolaron2DRadial,
    Polaron2DRadialSolution,
    Ramsey2DRadialResult,
    coupling_2d_radial,
    evolve_2d_radial_ramsey,
    molecular_wavefunction_radial,
    residue_radial,
    rpa_2d_radial_L0,
    rpa_collective_modes_2d_radial,
    solve_2d_radial,
)

__all__ = [
    "FermiPolaron1D",
    "FermiPolaron2DCartesian",
    "FermiPolaron2DRadial",
    "Polaron1DSolution",
    "Polaron2DCartesianSolution",
    "Polaron2DRadialSolution",
    "Ramsey1DResult",
    "Ramsey2DRadialResult",
    "broadened_dos",
    "coupling_2d_cartesian",
    "coupling_2d_radial",
    "evolve_1d_ramsey",
    "evolve_2d_radial_ramsey",
    "find_zero_velocity_momentum",
    "heavy_fda",
    "mcguire_1d_dispersion",
    "mcguire_1d_ground_energy",
    "molecular_wavefunction_radial",
    "momentum_distribution_1d",
    "pair_correlator_1d",
    "plasmon_1d_dispersion",
    "ramsey_spectrum",
    "residue",
    "residue_radial",
    "rpa_2d_radial_L0",
    "rpa_collective_modes_1d",
    "rpa_collective_modes_2d_radial",
    "solve_1d_polaron",
    "solve_2d_cartesian",
    "solve_2d_radial",
]
