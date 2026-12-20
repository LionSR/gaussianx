r"""Optional external exact-diagonalization bridges (`gaussianx[ed]` / `gaussianx[quspin]`).

`gaussianx.fock` provides Fock-space verification, time evolution, partial
traces and entanglement entropies. It uses dense JAX diagonalization for small
spaces and `geometry.krylov.eigsh` (SciPy or CuPy) for larger ground-state problems.

Import `gaussianx.ed` explicitly to use external solvers and resolve spatial and
spin symmetries. The availability probes `has_netket` and `has_quspin` work
without importing either external package.

- Install `gaussianx[ed]` for `to_netket_operator`, `netket_lanczos_ground_state`
  and `NetKetEDBackend`.
- Install `gaussianx[quspin]` for `to_quspin_hamiltonian`, `quspin_ground_state`
  and `QuSpinEDBackend`. This extra includes NetKet, which `plan` uses to
  decompose the effective Hubbard Hamiltonian into symmetry sectors.

On the half-filled four-site ring the equilibrium phonon dressing preserves
translations, inversion and spin exchange. The same sectors apply at each
step of the minimization.

```python
import jax
from gaussianx.ed import QuSpinEDBackend, plan
from gaussianx.lattice import PeriodicLattice
from gaussianx.models.ngsed import solve_ngsed_ground
from gaussianx.vqs import EffectiveHubbardHamiltonian

with jax.enable_x64():
    lattice = PeriodicLattice.chain(4)
    H = EffectiveHubbardHamiltonian.from_hopping(lattice.hopping_matrix(), U=4.0)
    sectors = plan(H, lattice=lattice, n_particles=(2, 2))
    backend = QuSpinEDBackend(lattice.n_sites, 2, 2, sectors=sectors)
    state = solve_ngsed_ground(
        lattice, 2, 2, U=4.0, omega=2.0, g=1.0, backend=backend
    ).checked().value
```
"""

from __future__ import annotations

import importlib.util

from .netket_bridge import (
    NetKetEDBackend,
    NetKetEDConfig,
    NetKetOperatorIR,
    build_netket_hilbert,
    netket_lanczos_ground_state,
    operator_sum_to_netket_terms,
    to_netket_operator,
)
from .quspin_bridge import (
    QuSpinEDBackend,
    QuSpinEDConfig,
    QuSpinOperatorSpec,
    SectorEnergy,
    SectorState,
    basis_occupations,
    build_quspin_basis,
    operator_sum_to_quspin_spec,
    operator_sum_to_quspin_static,
    quspin_eta_squared,
    quspin_ground_state,
    to_quspin_hamiltonian,
)
from .sectors import SymmetrySector
from .store import (
    ExactResult,
    Ground,
    Heisenberg,
    Hubbard,
    SpinlessTV,
    Lattice,
    Lowest,
    Problem,
    Sector,
    Spectrum,
    Thermal,
    exact,
    import_result,
    solve_problem,
)
from .symmetry import plan


def has_netket() -> bool:
    """Return `True` if optional dependency `netket` is discoverable without importing it."""
    return importlib.util.find_spec("netket") is not None


def has_quspin() -> bool:
    """Return `True` if optional dependency `quspin` is discoverable without importing it."""
    return importlib.util.find_spec("quspin") is not None


__all__ = [
    "ExactResult",
    "Ground",
    "Heisenberg",
    "Hubbard",
    "SpinlessTV",
    "Lattice",
    "Lowest",
    "NetKetEDBackend",
    "NetKetEDConfig",
    "NetKetOperatorIR",
    "Problem",
    "QuSpinEDBackend",
    "QuSpinEDConfig",
    "QuSpinOperatorSpec",
    "Sector",
    "SectorEnergy",
    "SectorState",
    "Spectrum",
    "SymmetrySector",
    "Thermal",
    "basis_occupations",
    "build_netket_hilbert",
    "build_quspin_basis",
    "exact",
    "has_netket",
    "has_quspin",
    "import_result",
    "netket_lanczos_ground_state",
    "operator_sum_to_netket_terms",
    "operator_sum_to_quspin_spec",
    "operator_sum_to_quspin_static",
    "plan",
    "quspin_eta_squared",
    "quspin_ground_state",
    "solve_problem",
    "to_netket_operator",
    "to_quspin_hamiltonian",
]
