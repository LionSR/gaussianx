r"""Optional external exact-diagonalization bridges (`gaussianx[ed]` / `gaussianx[quspin]`).

Choosing between `gaussianx.fock` and `gaussianx.ed`:

- **`gaussianx.fock`** (core, pure JAX + NumPy, zero optional dependencies): use for
  small-$N$ exact Fock-space verification, dense or matrix-free JAX Krylov ground states
  and time evolution, exact lifting of every `VariationalState` and `Transformation`,
  fermionic partial traces, and entanglement entropies.
- **`gaussianx.ed`** (optional leaf adapter, explicit import only): use when large
  Hilbert spaces or spatial/spin symmetry sectors (`kblock`, `pblock`, `zblock`) require
  external sparse Lanczos / ED engines:
  - **NetKet** (`uv pip install -e '.[ed]'`): `operator_sum_to_netket_terms`,
    `to_netket_operator`, `netket_lanczos_ground_state`, and `NetKetEDBackend`
    (`MatterBackend` protocol).
  - **QuSpin** (`uv pip install -e '.[quspin]'`): `operator_sum_to_quspin_static`,
    `to_quspin_hamiltonian`, `quspin_ground_state`, and `QuSpinEDBackend`
    (`MatterBackend` protocol), which solves the symmetry sectors listed by
    `lattice_sectors` or the coupling-dependent `plan`, which also requires NetKet.

    ```python
    sectors = lattice_sectors(lattice, n_dn, n_up)
    backend = QuSpinEDBackend(lattice.n_sites, n_dn, n_up, sectors=sectors)
    state, history = solve_ngsed_ground(
        lattice, n_up, n_dn, U, omega, g, backend=backend, return_history=True
    )
    ```

Not imported by core `import gaussianx`; all `netket` and `quspin` imports are strictly
deferred to call sites, so the pure-Python IR builders and availability probes
(`has_netket`, `has_quspin`) work with zero optional dependencies installed.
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
    build_quspin_basis,
    operator_sum_to_quspin_spec,
    operator_sum_to_quspin_static,
    quspin_ground_state,
    to_quspin_hamiltonian,
)
from .sectors import SymmetrySector, lattice_sectors
from .symmetry import plan


def has_netket() -> bool:
    """Return `True` if optional dependency `netket` is discoverable without importing it."""
    return importlib.util.find_spec("netket") is not None


def has_quspin() -> bool:
    """Return `True` if optional dependency `quspin` is discoverable without importing it."""
    return importlib.util.find_spec("quspin") is not None


__all__ = [
    "NetKetEDBackend",
    "NetKetEDConfig",
    "NetKetOperatorIR",
    "QuSpinEDBackend",
    "QuSpinEDConfig",
    "QuSpinOperatorSpec",
    "SectorEnergy",
    "SectorState",
    "SymmetrySector",
    "build_netket_hilbert",
    "build_quspin_basis",
    "has_netket",
    "has_quspin",
    "lattice_sectors",
    "netket_lanczos_ground_state",
    "operator_sum_to_netket_terms",
    "operator_sum_to_quspin_spec",
    "operator_sum_to_quspin_static",
    "plan",
    "quspin_ground_state",
    "to_netket_operator",
    "to_quspin_hamiltonian",
]
