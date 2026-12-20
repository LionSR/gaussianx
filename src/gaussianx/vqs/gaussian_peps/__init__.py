r"""Deterministic Gaussian Fermionic PEPS (GfPEPS) variational states in pure JAX.

Implements translation-invariant pure and mixed Gaussian Fermionic Projected
Entangled Pair States on 1D chains and 2D square lattices following:

- C. V. Kraus, N. Schuch, F. Verstraete, and J. I. Cirac,
  *Fermionic Projected Entangled Pair States*, Phys. Rev. A **81**, 052338 (2010),
  ``arXiv:0904.4667``.
- T. B. Wahl, H.-H. Tu, N. Schuch, and J. I. Cirac,
  *Projected Entangled-Pair States Can Describe Chiral Topological States*,
  Phys. Rev. Lett. **111**, 236805 (2013), ``arXiv:1308.0316``.
- T. B. Wahl, S. T. Haßler, H.-H. Tu, J. I. Cirac, and N. Schuch,
  *Symmetries and boundary theories for chiral Projected Entangled Pair States*,
  Phys. Rev. B **90**, 115133 (2014), ``arXiv:1405.0447``.

Conventions
-----------
The on-site fiducial covariance matrix $M = -M^{\mathsf{T}} \in \mathbb{R}^{(2f + 2d\chi)\times(2f + 2d\chi)}$
uses the standard Kraus–Wahl–Bravyi Majorana basis

$$
c_{\mathbf{r}, 2j-1} = a_{\mathbf{r}, j}^\dagger + a_{\mathbf{r}, j},
\qquad
c_{\mathbf{r}, 2j} = -i(a_{\mathbf{r}, j}^\dagger - a_{\mathbf{r}, j}),
\qquad
\Gamma_{st} = \frac{i}{2}\mathrm{tr}(\rho [c_s, c_t]),
$$

with physical Majorana modes $(c_{\mathbf{r},1}, \dots, c_{\mathbf{r},2f})$
followed by virtual Majorana modes ordered as $(L, R)$ in 1D ($d = 1$) or
$(L, R, U, D)$ in 2D ($d = 2$), each block of size $\chi$.
Because `NOTATION.md` defines $a_2 = i(c^\dagger - c) = -c_2$ in blocked order
$(a_1, a_2)$, :meth:`GaussianFPEPS.to_fermion_gaussian` performs the exact sign
flip and interleaved-to-blocked permutation at the conversion boundary so
real-space states match :class:`~gaussianx.vqs.FermionGaussian` and
:class:`~gaussianx.fock.FermionFock` verbatim.
"""

from .bloch import (
    bdg_to_majorana_hamiltonian_k,
    dirac_to_majorana_hamiltonian_k,
    fhs_chern_number,
    virtual_bond_covariance_k,
)
from .boundary import (
    boundary_column_cm,
    boundary_hamiltonian_spectrum,
    concat_boundary_columns,
    symmetrized_boundary_cm,
)
from .fiducial import (
    canonical_majorana_vacuum,
    fiducial_cm_from_generator,
    fiducial_cm_from_orthogonal,
    quaternion_to_complex_matrix,
)
from .state import GaussianFPEPS

__all__ = [
    "GaussianFPEPS",
    "bdg_to_majorana_hamiltonian_k",
    "boundary_column_cm",
    "boundary_hamiltonian_spectrum",
    "canonical_majorana_vacuum",
    "concat_boundary_columns",
    "dirac_to_majorana_hamiltonian_k",
    "fhs_chern_number",
    "fiducial_cm_from_generator",
    "fiducial_cm_from_orthogonal",
    "quaternion_to_complex_matrix",
    "symmetrized_boundary_cm",
    "virtual_bond_covariance_k",
]
