r"""Independent upper bounds for the Majorana-chain impurity of Bravyi & Gosset (`arXiv:1609.00735`, Sec. 5.4).

Corollary 1 of the paper states that a ground state is close to $U\lvert\phi \otimes 0^{n-k}\rangle$ for a
Gaussian unitary $U$ and a state $\phi$ of $k$ modes. This script restricts
$H = i\sum_{j=1}^{2n} c_j c_{j+1} + U a_1^\dagger a_1 a_2^\dagger a_2$ to such states and diagonalizes it exactly:

1. a self-consistent mean-field (Hartree–Fock–Bogoliubov) covariance fixes the quasiparticle vacuum;
2. the four impurity Majoranas and a block-Krylov chain of the mean-field Hamiltonian span $M$ active modes;
3. QuSpin gives the lowest energy of each parity with all other quasiparticle modes empty.

Each energy is a variational upper bound on the ground energy. The calculation uses NumPy and QuSpin only, so
it shares no code with `GaussianSum` or `minimize_gaussian_sum`. With $M = n$ it is exact diagonalization.

```sh
python benchmarks/bravyi_gosset/check_compressed_bath.py
```
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from quspin.basis import spinless_fermion_basis_general
from quspin.operators import hamiltonian

from gaussianx.experiment import Config, run_cli, write_rows

HERE = Path(__file__).resolve().parent
PAIR = np.array([[0.0, 1.0], [-1.0, 0.0]])


class CompressedBathConfig(Config):
    """Sizes, couplings and active-space sizes of the compressed-bath check."""

    sizes: tuple[int, ...] = (8, 12, 16, 20, 24, 28, 32, 36, 40)
    couplings: tuple[float, ...] = (1.0, 8.0, 64.0)
    active_modes: tuple[int, ...] = (4, 8, 12, 16)
    output: str = str(HERE / "compressed_bath_bounds.csv")


def chain_matrix(n: int) -> np.ndarray:
    r"""Antisymmetric $A$ with $H_0 = \tfrac{i}{2}\sum_{pq} A_{pq} c_p c_q = i\sum_j c_j c_{j+1}$ on a ring."""
    A = np.zeros((2 * n, 2 * n))
    idx = np.arange(2 * n)
    A[idx, (idx + 1) % (2 * n)] = 1.0
    return A - A.T


def impurity_mean_field(G: np.ndarray, U: float) -> np.ndarray:
    r"""Quadratic form of $U n_1 n_2 = \tfrac{U}{4}(1 + i c_1 c_2 + i c_3 c_4 - c_1 c_2 c_3 c_4)$ at covariance $G$."""
    A = np.zeros_like(G)
    upper = {
        (0, 1): 1.0 - G[2, 3],
        (2, 3): 1.0 - G[0, 1],
        (0, 2): G[1, 3],
        (1, 3): G[0, 2],
        (0, 3): -G[1, 2],
        (1, 2): -G[0, 3],
    }
    for (p, q), value in upper.items():
        A[p, q] = 0.25 * U * value
    return A - A.T


def ground_covariance(A: np.ndarray) -> np.ndarray:
    r"""Covariance $\Gamma_{pq} = -i\langle c_p c_q\rangle$ ($p \ne q$) of the ground state of $\tfrac{i}{2}\sum A_{pq} c_p c_q$."""
    evals, V = np.linalg.eigh(1j * A)
    return ((V * np.sign(evals)) @ V.conj().T * -1j).real


def mean_field_covariance(A0: np.ndarray, U: float, tol: float = 1e-12, max_iter: int = 5000) -> np.ndarray:
    """Self-consistent covariance. At U = 64 the iteration oscillates unless the damping is strong."""
    G = ground_covariance(A0)
    for _ in range(max_iter):
        G_new = ground_covariance(A0 + impurity_mean_field(G, U))
        # the mean field depends on the impurity block only
        if np.max(np.abs(G_new - G)[:4, :4]) < tol:
            return G_new
        G = 0.9 * G + 0.1 * G_new
    raise RuntimeError(f"mean field not converged in {max_iter} iterations")


def active_frame(G: np.ndarray, A_mf: np.ndarray, n_active: int) -> np.ndarray:
    r"""Rows $d = R c$ with $R G R^\top = \bigoplus \begin{pmatrix} 0 & 1 \\ -1 & 0 \end{pmatrix}$.

    The quasiparticles $b_j = (d_{2j-1} + i d_{2j})/2$ annihilate the state with covariance $G$. The first
    `n_active` of them span the four impurity Majoranas and a block-Krylov chain of the mean-field Hamiltonian.
    Each step keeps only the directions that are new; if none is left, the lowest remaining modes follow.
    """
    n = G.shape[0] // 2
    evals, V = np.linalg.eigh(1j * G)
    v = V[:, n:]  # i G v = v; rows y = sqrt(2) Im v and x = sqrt(2) Re v pair as (y, x)
    R = np.empty_like(G)
    R[0::2] = np.sqrt(2.0) * v.imag.T
    R[1::2] = np.sqrt(2.0) * v.real.T
    Ad = R @ A_mf @ R.T
    A11, A12, A22 = Ad[0::2, 0::2], Ad[0::2, 1::2], Ad[1::2, 1::2]
    h = 1j * (A11 + A22) + A12 + A12.T  # normal part: sum_jk h_jk b_j^dag b_k
    block = R[0::2, :4] + 1j * R[1::2, :4]  # conj(v_p) with c_p = sum_j (v_pj b_j + h.c.)
    Q = np.empty((n, 0))
    while Q.shape[1] < n_active and block.size:
        for _ in range(2):
            block = block - Q @ (Q.conj().T @ block)
        directions, weights, _ = np.linalg.svd(block, full_matrices=False)
        new = directions[:, weights > 1e-8]
        Q = np.concatenate([Q, new], axis=1)
        block = h @ new
    rest = np.linalg.svd(Q)[0][:, Q.shape[1] :]
    Q = np.concatenate([Q, rest @ np.linalg.eigh(rest.conj().T @ h @ rest)[1]], axis=1)
    Qc = Q.conj()
    rotated = np.empty_like(R)
    rotated[0::2] = Qc.real.T @ R[0::2] - Qc.imag.T @ R[1::2]
    rotated[1::2] = Qc.imag.T @ R[0::2] + Qc.real.T @ R[1::2]
    return rotated


def quspin_terms(coefficients: dict[tuple[int, ...], complex]) -> list:
    """QuSpin list of Majorana products; its operators `x` and `y` are the two Majoranas of a mode."""
    terms = defaultdict(list)
    for majoranas, value in coefficients.items():
        terms["".join("xy"[q % 2] for q in majoranas)].append([value, *(q // 2 for q in majoranas)])
    return [[name, list(couplings)] for name, couplings in terms.items()]


def compressed_energies(n: int, U: float, n_active: int) -> tuple[float, float, float]:
    """Lowest energy in each global parity sector `(even, odd)` and the impurity weight outside the active modes."""
    A0 = chain_matrix(n)
    G = mean_field_covariance(A0, U)
    m = min(n_active, n)
    R = active_frame(G, A0 + impurity_mean_field(G, U), m)
    if not np.allclose(R @ R.T, np.eye(2 * n), atol=1e-10) or not np.allclose(
        R @ G @ R.T, np.kron(np.eye(n), PAIR), atol=1e-8
    ):
        raise RuntimeError("active rotation changed the vacuum")
    leak = float(np.sum(R[2 * m :, :4] ** 2))

    # The first four quasiparticles span the impurity, so its Majoranas act on eight active Majoranas only.
    support = min(8, 2 * m)
    if np.max(np.abs(R[support:, :4])) > 1e-9:
        raise RuntimeError("impurity Majoranas leave the first four active modes")
    # U n_1 n_2 = (U/4)(1 + i c_1 c_2 + i c_3 c_4 - c_1 c_2 c_3 c_4). The rows of R are orthonormal,
    # so the quartic product has minors of R as coefficients and no contractions.
    quadratic = A0.copy()
    quadratic[[0, 2], [1, 3]] += 0.25 * U
    quadratic[[1, 3], [0, 2]] -= 0.25 * U
    A = R @ quadratic @ R.T
    terms = quspin_terms(
        {(p, q): 1j * A[p, q] for p, q in combinations(range(2 * m), 2)}
        | {qs: -0.25 * U * np.linalg.det(R[list(qs), :4]) for qs in combinations(range(support), 4)}
    )
    shift = 0.25 * U - float(np.sum(A[np.arange(2 * m, 2 * n, 2), np.arange(2 * m + 1, 2 * n, 2)]))

    lowest = []
    for parity in (0, 1):
        basis = spinless_fermion_basis_general(m, Nf=list(range(parity, m + 1, 2)))
        # QuSpin's check of Hermiticity does not reorder Majoranas. The terms conserve parity, not the particle number.
        no_checks = dict(check_herm=False, check_pcon=False, check_symm=False)
        H = hamiltonian(terms, [], basis=basis, dtype=np.complex128, **no_checks)
        if basis.Ns <= 512:
            value = H.eigvalsh()[0]
        else:
            value = H.eigsh(k=1, which="SA", tol=1e-12, return_eigenvectors=False)[0]
        lowest.append(float(value) + shift)
    if np.linalg.det(R) < 0:
        lowest.reverse()
    return lowest[0], lowest[1], leak


def main(cfg: CompressedBathConfig) -> None:
    rows = []
    for n in cfg.sizes:
        for U in cfg.couplings:
            for m in sorted({min(m, n) for m in cfg.active_modes}):
                even, odd, leak = compressed_energies(n, U, m)
                rows.append((n, U, m, even, odd, leak))
                print(f"n={n:2d} U={U:5.1f} M={m:2d}  E_even={even:.9f}  E_odd={odd:.9f}  leak={leak:.1e}", flush=True)
    write_rows(
        Path(cfg.output),
        [[n, f"{U:.1f}", m, f"{even:.9f}", f"{odd:.9f}", f"{leak:.1e}"] for n, U, m, even, odd, leak in rows],
        ["n", "U", "active_modes", "E_even", "E_odd", "impurity_weight_outside"],
    )


if __name__ == "__main__":
    run_cli(CompressedBathConfig, main, prog="check_compressed_bath.py")
