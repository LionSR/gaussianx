"""Non-Gaussian changes of frame. No many-body transformation matrix is formed."""

from jax import Array


def lang_firsov(K_x: Array, B_x: Array, lam: Array) -> tuple[Array, Array]:
    """Return (G, V) after conjugation by U_S = exp(i pᵀ λ n).

    In U_S† H U_S, x becomes x − 2λ n. For a potential xᵀ K_x x/4 + xᵀ B_x n
    this gives a residual xᵀ G n and an induced nᵀ V n/2. K_x is real symmetric;
    B_x and lam are real, with phonon rows and matter columns. Hopping must
    be dressed separately. Leading batch axes broadcast.
    """
    G = B_x - K_x @ lam
    V = -2 * (lam.mT @ G + B_x.mT @ lam)
    return G, V
