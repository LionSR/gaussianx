r"""Linear combinations, mixtures, and symmetry-projected superpositions of Gaussian states.

Layer-1 variational state containers unifying bosonic (`BosonKet`) and fermionic
(`SlaterKet`, `SpinSlater`, `HFBKet`) pure Gaussian branches across:

- **`GaussianSum`**: linear combination $|\Psi\rangle = \sum_{a=1}^M c_a |\psi_a\rangle$
  with chunked/vectorized Hermitian Gram matrix $S_{ab} = \langle a | b \rangle$ and
  $O(M)$ incremental row overlaps.
- **`GaussianMixture`**: convex density matrix $\rho = \sum_{a=1}^M p_a |\psi_a\rangle\langle\psi_a|$
  with exact von Neumann entropy $-\mathrm{Tr}(G \log G)$ ($G_{ab} = \sqrt{p_a p_b} S_{ab}$)
  and exact Rényi-2 entropy $-\log \sum_{a,b} p_a p_b |S_{ab}|^2$.
- **`SymmetryProjectedState`**: $O(Q)$ symmetry-projected pure state
  $\hat{P}_G |\psi\rangle = \sum_{q=1}^Q w_q \chi_q^* \hat{U}(g_q) |\psi\rangle$ with reusable
  $U(1)$ particle-number, $Z_2$ parity, and `PeriodicLattice` translation projectors.

Strictly Layer-1 (no top-level imports from `operator`, `driver`, `observable`, or `models`).
"""

from .branches import (
    _coherent_eye_like,
    _extract_boson_moments,
    _normalize_boson_ket,
    _pairwise_batched,
    _pairwise_map,
)
from .kets import HFBKet, SlaterKet, branch_overlap
from .mixture import GaussianMixture
from .projection import (
    SymmetryProjectedState,
    SymmetryProjector,
    _apply_symmetry_perms,
    _normalize_symmetry_weights,
    project_parity,
    project_su2_spin,
    project_symmetry,
    project_translation,
    project_u1_number,
)
from .siegel import _pure_boson_cov_from_xk
from .superposition import GaussianSum, _boson_gaussian_sum_qgt_and_chart, gaussian_sum_tdvp_rhs

__all__ = [
    "GaussianMixture",
    "GaussianSum",
    "HFBKet",
    "SlaterKet",
    "SymmetryProjectedState",
    "SymmetryProjector",
    "branch_overlap",
    "gaussian_sum_tdvp_rhs",
    "project_parity",
    "project_su2_spin",
    "project_symmetry",
    "project_translation",
    "project_u1_number",
]
