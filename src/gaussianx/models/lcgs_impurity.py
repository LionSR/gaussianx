r"""Impurity models and seeds for sums of spinful Slater determinants (`2105.01088`).

Single-impurity Anderson chain and symmetric two-channel Kondo ring in the site
basis used with `GaussianSum` over `SpinSlater` branches, together with the
symmetry-broken initial states and the localized orbital rotations that grow the
rank.
"""

import math

import jax.numpy as jnp
import numpy as np
from jax import Array

from ..operator import fermion_quadratic_word, fermion_spin_exchange_word
from ..vqs import GaussianSum, SpinSlater


def siam_chain(
    L_uni: int,
    U: float,
    u_over_gamma: float,
    t: float = 1.0,
    L_wilson: int = 0,
    lam: float = 1.2,
) -> tuple[np.ndarray, np.ndarray, float]:
    r"""Particle-hole symmetric single-impurity Anderson chain (`2105.01088` Eqs. 15–16).

    Site `0` is the impurity with on-site energy $-U/2$ and repulsion $U$; it couples
    to a uniform bath chain of hopping $t$ through $t' = \sqrt{\Gamma t}$ with
    $\Gamma = U /$ `u_over_gamma`. An optional Wilson tail of `L_wilson` sites with
    hoppings $t \Lambda^{-n}$ extends the chain.

    Returns `(t_mat, U_vec, t_prime)` for `operator.Hubbard(t_mat, U_vec)`.
    """
    L_tot = L_uni + L_wilson
    t_prime = math.sqrt(U / u_over_gamma * t)
    t_mat = np.zeros((L_tot, L_tot), dtype=np.float64)
    t_mat[0, 0] = -0.5 * U
    t_mat[0, 1] = t_mat[1, 0] = -t_prime
    for r in range(2, L_uni):
        t_mat[r - 1, r] = t_mat[r, r - 1] = -t
    for n in range(1, L_wilson + 1):
        r = L_uni - 1 + n
        t_mat[r - 1, r] = t_mat[r, r - 1] = -t * lam ** (-n)
    U_vec = np.zeros((L_tot,), dtype=np.float64)
    U_vec[0] = U
    return t_mat, U_vec, t_prime


def two_channel_kondo_hopping(L: int, t: float = 0.5) -> np.ndarray:
    r"""Hopping matrix of the symmetric two-channel Kondo ring on $2L$ sites (`2105.01088` Eqs. 20–22).

    Site `0` is the impurity orbital (no hopping); channel 1 occupies sites
    `1 .. L-1`, channel 2 sites `L .. 2L-2`, and both channels end on the shared
    site `2L-1`.
    """
    n_sites = 2 * L
    t_mat = np.zeros((n_sites, n_sites), dtype=np.float64)
    for r in range(1, L - 1):
        t_mat[r, r + 1] = t_mat[r + 1, r] = -t
        t_mat[L + r - 1, L + r] = t_mat[L + r, L + r - 1] = -t
    b_site = n_sites - 1
    t_mat[L - 1, b_site] = t_mat[b_site, L - 1] = -t
    t_mat[2 * L - 2, b_site] = t_mat[b_site, 2 * L - 2] = -t
    return t_mat


def two_channel_kondo_exchange(L: int, J: float | Array) -> Array:
    r"""Exchange matrix $J_{ij}$ coupling the impurity site `0` to the first site of each channel (`1` and `L`)."""
    J = jnp.asarray(J)
    return (
        jnp.zeros((2 * L, 2 * L), dtype=J.dtype)
        .at[0, 1].set(J).at[1, 0].set(J)
        .at[0, L].set(J).at[L, 0].set(J)
    )  # fmt: skip


def two_channel_kondo(t_mat: Array, J: float | Array):
    r"""Two-channel Kondo Hamiltonian $\sum_{ij\sigma} t_{ij} c^\dagger_{i\sigma} c_{j\sigma} + J\,\mathbf{S}_0 \cdot (\mathbf{S}_1 + \mathbf{S}_L)$.

    `t_mat` comes from `two_channel_kondo_hopping`; `J` may be a traced scalar.
    """
    t_mat = jnp.asarray(t_mat)
    L = t_mat.shape[0] // 2
    J_mat = two_channel_kondo_exchange(L, jnp.asarray(J, dtype=t_mat.dtype))
    return fermion_quadratic_word(t_mat) + fermion_spin_exchange_word(J_mat, sites=(0, 1, L))


def cayley_rotation(n: int, rng: np.random.Generator, scale: float) -> np.ndarray:
    r"""Random $\mathrm{SO}(n)$ Cayley rotation $Q = (I - A/2)^{-1}(I + A/2)$ with $\lVert A \rVert_F$ = `scale`."""
    if n <= 1:
        return np.eye(n, dtype=np.float64)
    G = rng.normal(size=(n, n))
    A = G - G.T
    norm_a = float(np.linalg.norm(A))
    if norm_a > 0.0:
        A = (scale / norm_a) * A
    return np.linalg.solve(np.eye(n) - 0.5 * A, np.eye(n) + 0.5 * A)


def rotated_branch(
    parent: SpinSlater, rng: np.random.Generator, *, scale: float = 0.35, win: int = 16
) -> SpinSlater:
    r"""Copy of `parent` with independent Cayley rotations of both spin orbitals on the first `win` sites."""
    down = np.asarray(parent.down).copy()
    up = np.asarray(parent.up).copy()
    w = min(down.shape[-2], win)
    Qd = cayley_rotation(w, rng, scale)
    Qu = cayley_rotation(w, rng, scale)
    down[:w, :] = Qd @ down[:w, :]
    up[:w, :] = Qu @ up[:w, :]
    return SpinSlater(down=jnp.asarray(down), up=jnp.asarray(up))


def siam_seed(t_mat: np.ndarray) -> GaussianSum:
    r"""Rank-1 half-filled seed for the Anderson chain with opposite impurity fields $\mp 0.45$ on the two spins."""
    K = t_mat.shape[0] // 2
    hd = t_mat.copy()
    hu = t_mat.copy()
    hd[0, 0] -= 0.45
    hu[0, 0] += 0.45
    Ud0 = np.linalg.eigh(hd)[1][:, :K]
    Uu0 = np.linalg.eigh(hu)[1][:, :K]
    return GaussianSum.from_branches(
        jnp.array([1.0], dtype=jnp.float64),
        [SpinSlater(down=jnp.asarray(Ud0), up=jnp.asarray(Uu0))],
    )


def siam_expand(state: GaussianSum, R: int, seed: int = 7) -> GaussianSum:
    r"""Grow a superposition of `SpinSlater` branches to rank `R` with equal coefficients.

    A single branch is first paired with its spin flip. Further branches rotate the first
    one near the impurity (`rotated_branch`) and again come in spin-flipped pairs.
    """
    branches = [state.branch(i) for i in range(state.n_branches)]
    if len(branches) == 1 and R >= 2:
        branches.append(SpinSlater(down=branches[0].up, up=branches[0].down))
    rng = np.random.default_rng(seed)
    while len(branches) < R:
        new = rotated_branch(branches[0], rng)
        branches += [new, SpinSlater(down=new.up, up=new.down)]
    return GaussianSum.from_branches(jnp.ones((R,), dtype=jnp.float64), branches[:R])


def two_channel_kondo_seed(t_mat: np.ndarray, R: int, seed: int = 7) -> GaussianSum:
    r"""Rank-`R` seed for the two-channel Kondo ring with impurity occupation exactly one in every branch.

    The first branch puts a spin-down electron on the impurity and fills the bath
    Fermi sea; branches come in spin-flipped pairs, and later pairs rotate the bath
    orbitals by random Cayley rotations of Frobenius scale 0.85.
    """
    n_sites = t_mat.shape[0]
    L = n_sites // 2
    _, v_bath = np.linalg.eigh(t_mat[1:, 1:])
    Ud0 = np.zeros((n_sites, L), dtype=np.float64)
    Ud0[0, 0] = 1.0
    Ud0[1:, 1:] = v_bath[:, : L - 1]
    Uu0 = np.zeros((n_sites, L), dtype=np.float64)
    Uu0[1:, :] = v_bath[:, :L]
    rng = np.random.default_rng(seed)
    branches: list[SpinSlater] = []
    for k in range((R + 1) // 2):
        Ud, Uu = Ud0.copy(), Uu0.copy()
        if k > 0:
            Qd = cayley_rotation(n_sites - 1, rng, 0.85)
            Qu = cayley_rotation(n_sites - 1, rng, 0.85)
            Ud[1:, 1:] = Qd @ Ud0[1:, 1:]
            Uu[1:, :] = Qu @ Uu0[1:, :]
        branches.append(SpinSlater(down=jnp.asarray(Ud), up=jnp.asarray(Uu)))
        if len(branches) < R:
            branches.append(SpinSlater(down=jnp.asarray(Uu), up=jnp.asarray(Ud)))
    return GaussianSum.from_branches(jnp.ones((R,), dtype=jnp.float64), branches)
