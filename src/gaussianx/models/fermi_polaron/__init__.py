r"""Fermi polarons: a mobile impurity in the Lee–Low–Pines (LLP) frame, and a static one in the functional determinant approach.

- **1D LLP Fermi polaron** on a ring (Dolgirev et al., [`arXiv:2008.02416`](https://arxiv.org/abs/2008.02416)):
  `FermiPolaron1D` with `pair_correlator_1d`, `momentum_distribution_1d`, `find_zero_velocity_momentum`
  and the exact McGuire (1965, 1966) Bethe ansatz dispersion.
- **2D LLP Fermi polaron in angular-momentum radial channels** (Qu et al.,
  [`arXiv:2209.10998`](https://arxiv.org/abs/2209.10998), Eqs. 18–24, 31–34): `FermiPolaron2DRadial` with
  its states `RadialSlater`, `molecular_wavefunction_radial` and `density_profile_radial`.
- **2D LLP Fermi polaron on a Cartesian periodic box** at arbitrary total momentum
  $\mathbf{K}_0$ (`arXiv:2209.10998`, Eqs. 4–14): `FermiPolaron2DCartesian`.
- **3D heavy-impurity Fermi polaron via exact FDA** (Schmidt et al.,
  [`arXiv:1702.08587`](https://arxiv.org/abs/1702.08587)): `heavy_fda` submodule
  providing the two-channel Anderson–Fano model, exact finite-$T$ Ramsey/spin-echo
  overlaps, Fumi's theorem, Toeplitz determinant rates, bosonization branch functions,
  and Braaten–Tan OPE high-frequency tails. `observable.spectra.absorption` gives the
  RF spectra of the overlaps.

`ground_state`, `follow_ground_state`, `collective_modes`, `evolve_ramsey` and `residue` serve all LLP models.
Their states are Slater determinants of orthonormal orbital columns $X$ with
$\langle c_k^\dagger c_{k'} \rangle = (X X^\dagger)_{k'k}$.
The ring and the Cartesian box are cases of `ContactPolaron`, which takes any grid of momenta.
"""

from . import heavy_fda
from ._common import (
    MeanField,
    Ramsey,
    collective_modes,
    evolve_ramsey,
    follow_ground_state,
    ground_state,
    residue,
)
from ._contact import ContactPolaron
from .cartesian_2d import FermiPolaron2DCartesian
from .polaron_1d import (
    FermiPolaron1D,
    find_zero_velocity_momentum,
    mcguire_1d_dispersion,
    mcguire_1d_ground_energy,
    momentum_distribution_1d,
    pair_correlator_1d,
    plasmon_1d_dispersion,
)
from .radial_2d import (
    FermiPolaron2DRadial,
    RadialSlater,
    density_profile_radial,
    molecular_wavefunction_radial,
)

# Names under which the benchmark record cites the shared functions.
solve_1d_polaron = ground_state
rpa_collective_modes_1d = collective_modes
evolve_1d_ramsey = evolve_2d_radial_ramsey = evolve_ramsey

__all__ = [
    "ContactPolaron",
    "FermiPolaron1D",
    "FermiPolaron2DCartesian",
    "FermiPolaron2DRadial",
    "MeanField",
    "RadialSlater",
    "Ramsey",
    "collective_modes",
    "density_profile_radial",
    "evolve_ramsey",
    "find_zero_velocity_momentum",
    "follow_ground_state",
    "ground_state",
    "heavy_fda",
    "mcguire_1d_dispersion",
    "mcguire_1d_ground_energy",
    "molecular_wavefunction_radial",
    "momentum_distribution_1d",
    "pair_correlator_1d",
    "plasmon_1d_dispersion",
    "residue",
]
