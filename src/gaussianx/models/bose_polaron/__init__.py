r"""Bose polarons: an impurity in a Bose gas, its bound states with several bosons, and the transition between both.

- `spherical`: contact attraction in a condensate of Bogoliubov excitations. `SphericalBosePolaron` and
  `solve_bose_polaron`, clusters of a fixed mean number of bosons in vacuum, and Efimov trimers (`2108.03175`).
- `beyond_bogoliubov`: finite-range attraction and repulsion. `BeyondBogoliubovBosePolaron` with coherent states,
  Gaussian states and superpositions of up to two excited bosons (`2306.09075`).
- `landau`: `LandauBosePolaron`, the energy as an explicit function of one order parameter (`2306.09075` Sec. 6).
- `branches`: the polaron and the cluster as the stable pieces of the curve that the method `stationary_states` of
  these three models returns, with the breakdown of the polaron and the first-order transition.
- `quench_dynamics`: `BosePolaronQuenchModel`, coherent states and single excitations after a quench of the
  interaction, and bound states of Bogoliubov excitations (`1604.06469`).

References:

- Christianen, Cirac and Schmidt, *From Efimov physics to the Bose polaron using Gaussian states*,
  *Phys. Rev. A* **105**, 053302 (2022), [`arXiv:2108.03175`](https://arxiv.org/abs/2108.03175).
- Christianen, Cirac and Schmidt, *Phase diagram for strong-coupling Bose polarons*,
  *SciPost Phys.* **16**, 067 (2024), [`arXiv:2306.09075`](https://arxiv.org/abs/2306.09075).
- Shchadilova, Schmidt, Grusdt and Demler, *Quantum dynamics of ultracold Bose polarons*,
  *Phys. Rev. Lett.* **117**, 113002 (2016), [`arXiv:1604.06469`](https://arxiv.org/abs/1604.06469).

Use `with jax.enable_x64():`, since the energies of the bosons span many decades.
"""

from . import beyond_bogoliubov, branches, landau, quench_dynamics, spherical
from ._numerov import gaussian_scattering_length
from .beyond_bogoliubov import (
    BeyondBogoliubovBosePolaron,
    gaussian_attraction_mug,
)
from .branches import (
    Branch,
    first_order_point,
    smallest_slope,
    stable_branches,
)
from .landau import (
    LandauBosePolaron,
    gaussian_repulsion_mU,
)
from .quench_dynamics import (
    BosePolaronQuenchModel,
    QuenchTrajectory,
    chevy_hamiltonian,
    chevy_levels,
    chevy_quench,
    coherent_quench,
)
from .spherical import (
    SphericalBosePolaron,
    SphericalMomentumGrid,
    efimov_trimer_energy,
    efimov_trimer_threshold,
    solve_bose_polaron,
    solve_vacuum_cluster,
    vacuum_cluster_critical_a,
)

__all__ = [
    "BeyondBogoliubovBosePolaron",
    "BosePolaronQuenchModel",
    "Branch",
    "LandauBosePolaron",
    "QuenchTrajectory",
    "SphericalBosePolaron",
    "SphericalMomentumGrid",
    "beyond_bogoliubov",
    "branches",
    "chevy_hamiltonian",
    "chevy_levels",
    "chevy_quench",
    "coherent_quench",
    "efimov_trimer_energy",
    "efimov_trimer_threshold",
    "first_order_point",
    "gaussian_attraction_mug",
    "gaussian_repulsion_mU",
    "gaussian_scattering_length",
    "landau",
    "quench_dynamics",
    "smallest_slope",
    "solve_bose_polaron",
    "solve_vacuum_cluster",
    "spherical",
    "stable_branches",
    "vacuum_cluster_critical_a",
]
