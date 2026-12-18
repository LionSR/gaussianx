r"""Continuum Lee–Low–Pines Bose polaron, Efimov clusters, and beyond-Bogoliubov phase diagrams.

Implements reusable spherical-wave Gaussian-state solvers, finite-range beyond-Bogoliubov
models (`CS` / `GS` / `0–1–2 DE`), zero-density tangent-space verification
($T_0\mathcal{M}_{\mathrm{GS}} = \mathcal{H}_1 \oplus \mathcal{H}_2$), and analytical
Landau models for:

- Christianen, Cirac & Schmidt, *From Efimov physics to the Bose polaron using Gaussian states*,
  *Phys. Rev. A* **105**, 053302 (2022), [`arXiv:2108.03175`](https://arxiv.org/abs/2108.03175).
- Christianen, Cirac & Schmidt, *Phase diagram for strong-coupling Bose polarons*,
  *SciPost Phys.* **16**, 067 (2024), [`arXiv:2306.09075`](https://arxiv.org/abs/2306.09075).

Submodules:

- `spherical`: `SphericalMomentumGrid`, `SphericalBosePolaron`, Efimov trimers, vacuum clusters,
  and LLP polaron solvers (`2108.03175`).
- `landau`: `gaussian_repulsion_mU` and the analytical `LandauBosePolaron` model (`2306.09075` Sec. 6).
- `beyond_bogoliubov`: finite-range `BeyondBogoliubovBosePolaron` (`CS` / `GS` / `DE`) and
  zero-density tangent-space equivalence (`2306.09075`).
- `quench_dynamics`: `BosePolaronQuenchModel`, coherent-state and single-excitation interaction
  quenches and bound states of Bogoliubov excitations (`1604.06469`).

Use `with jax.enable_x64():` for continuum radial quadratures and high-precision thresholds.
"""

from . import beyond_bogoliubov, landau, quench_dynamics, spherical
from .beyond_bogoliubov import (
    BeyondBogoliubovBosePolaron,
    _cluster_spectral_weights,
    _inv_a_over_Lg_numerov,
    _scaled_mod_sph_bessel,
    _wigner3j_000_sq,
    gaussian_attraction_mug,
    solve_beyond_bogoliubov_coherent,
    solve_beyond_bogoliubov_de,
    solve_beyond_bogoliubov_gaussian,
    spherical_bessel_j,
    spherical_bessel_transform_alias_free,
    verify_zero_density_tangent_equivalence,
)
from .landau import (
    LandauBosePolaron,
    _aB_over_LU_numerov,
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
    _batched_harmonic_xi_svd,
    _faddeev_G00,
    _rescale_xi_to_N,
    efimov_trimer_energy,
    efimov_trimer_threshold,
    find_polaron_instability_a,
    solve_bose_polaron,
    solve_vacuum_cluster,
    vacuum_cluster_critical_a,
)

__all__ = [
    "BeyondBogoliubovBosePolaron",
    "BosePolaronQuenchModel",
    "LandauBosePolaron",
    "QuenchTrajectory",
    "SphericalBosePolaron",
    "SphericalMomentumGrid",
    "beyond_bogoliubov",
    "chevy_hamiltonian",
    "chevy_levels",
    "chevy_quench",
    "coherent_quench",
    "efimov_trimer_energy",
    "efimov_trimer_threshold",
    "find_polaron_instability_a",
    "gaussian_attraction_mug",
    "gaussian_repulsion_mU",
    "landau",
    "quench_dynamics",
    "solve_beyond_bogoliubov_coherent",
    "solve_beyond_bogoliubov_de",
    "solve_beyond_bogoliubov_gaussian",
    "solve_bose_polaron",
    "solve_vacuum_cluster",
    "spherical",
    "spherical_bessel_j",
    "spherical_bessel_transform_alias_free",
    "vacuum_cluster_critical_a",
    "verify_zero_density_tangent_equivalence",
]
