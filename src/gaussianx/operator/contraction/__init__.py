r"""Preparation, pullback composition, partial contraction, and bi-Gaussian transition evaluation.

Separates algebraic preparation (verifying transformation closure, choosing
direct fast paths vs composed pullbacks and reporting complexity diagnostics)
from compiled numerical execution on JAX arrays, and provides division-free
transition matrix elements $\langle a | \hat{O} | b \rangle$ for `GaussianSum`,
`GaussianMixture`, and `SymmetryProjectedState`.
"""

from __future__ import annotations

from .correlations import spin_spin_correlations
from .matrices import (
    hamiltonian_matrix,
    projected_hamiltonian_matrix,
    projected_row_matrix_elements,
    row_matrix_elements,
    spin_projected_fock_rows,
    spin_projected_matrices,
)
from .pullback import _evaluate_pulled, evaluate, unwrap_transformations
from .variance import (
    _extract_slater_canonical,
    _overlap_h_h2_pair,
    _slater_htilde2_fast,
    _slater_htilde2_singular,
    energy_variance,
    hamiltonian_squared_matrix,
    projected_energy_variance,
    slater_tv_variance,
)
from .words import _overlap_and_matrix_element, matrix_element

__all__ = [
    "energy_variance",
    "evaluate",
    "hamiltonian_matrix",
    "hamiltonian_squared_matrix",
    "matrix_element",
    "projected_energy_variance",
    "projected_hamiltonian_matrix",
    "projected_row_matrix_elements",
    "row_matrix_elements",
    "slater_tv_variance",
    "spin_projected_fock_rows",
    "spin_projected_matrices",
    "spin_spin_correlations",
    "unwrap_transformations",
]
