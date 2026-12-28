r"""Energies of the `Hubbard` model in Slater states dressed by a rotation that depends on the occupations.

- `sampling`: local energies on occupation samples for both layers, and, for `SpinControlledRotation`, energies in which
  the average over the up spins is exact.
- `prelayer`: exact energies, one-body density matrices, density covariances and the total spin
  $\langle S^2 \rangle$ for `SpinSymmetricControlLayer`, where every hop meets few controls.

The reference is a pure `SpinSlater` or a thermal `CanonicalSpinSlater`.
"""

from .prelayer import (
    PrelayerHubbardBreakdown,
    prelayer_density_correlations,
    prelayer_hubbard_expectation,
    prelayer_one_body_density,
    total_spin_squared,
)
from .sampling import (
    SpinControlledChartSelection,
    atomic_mott_reference,
    down_marginal_densities,
    down_marginal_energy,
    enumerated_energy,
    exact_density_correlations_down,
    hamiltonian_action,
    local_energy,
    select_spin_controlled_chart,
)
