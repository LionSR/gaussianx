r"""Unified Layer-3 exact Fock-space and exact diagonalization package (`gaussianx.fock`).

Provides canonical `NOTATION.md`-compliant Hilbert spaces (`FermionFock`, `BosonFock`,
`SpinFock`, `ProductSpace`, `SymmetrySector`), dense and matrix-free operator compilation (`compile_operator`,
`to_dense`, `FockOperator`), exact lifting of every `VariationalState` and `Transformation`
(`state_vector`, `density_matrix`, `to_fock`, `apply_transformation`), and dense/Krylov
solvers and entanglement utilities (`eigh`, `ground_state`, `evolve`,
`spectral_weights`, `expm_step`, `expm_herm`,
`expect`, `variance`, `fidelity`, `partial_trace`, `vn_entropy`, `renyi2_entropy`), and
sparse number-conserving boson bilinears in one sector of fixed boson number
(`boson_raising_tables`, `boson_sector_matvec`).

Pure JAX + NumPy only (zero optional dependencies).
"""

from .compile import FockOperator, compile_operator, to_dense
from .lift import (
    apply_orbital_lift, apply_transformation, density_matrix, normal_sector_density,
    occupation_probabilities, orbital_lift, state_vector, to_fock,
)
from .number_sector import (
    BosonRaisingTables,
    boson_raising_tables,
    boson_sector_matvec,
)
from .solve import (
    eigh,
    evolve,
    expect,
    expm_herm,
    expm_step,
    fidelity,
    ground_state,
    partial_trace,
    renyi2_entropy,
    renyi2_weights,
    spectral_weights,
    variance,
    vn_entropy,
)
from .spaces import BosonFock, FermionFock, FockSpace, ProductSpace, SpinFock, SymmetrySector

__all__ = [
    "BosonFock",
    "BosonRaisingTables",
    "FermionFock",
    "FockOperator",
    "FockSpace",
    "ProductSpace",
    "SpinFock",
    "SymmetrySector",
    "apply_orbital_lift",
    "apply_transformation",
    "boson_raising_tables",
    "boson_sector_matvec",
    "compile_operator",
    "density_matrix",
    "normal_sector_density",
    "occupation_probabilities",
    "orbital_lift",
    "eigh",
    "evolve",
    "expect",
    "expm_herm",
    "expm_step",
    "fidelity",
    "ground_state",
    "partial_trace",
    "renyi2_entropy",
    "renyi2_weights",
    "spectral_weights",
    "state_vector",
    "to_dense",
    "to_fock",
    "variance",
    "vn_entropy",
]
