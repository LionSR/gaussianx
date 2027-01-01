r"""Exclude pairing at the four positive readings in Fig. 18 of arXiv:1005.5284.

For each reading, allow every potential within 0.1 of -u/2 on the open
10 by 10 square. This implements the corner argument in
`proofs_1005_5284.md`. The numerical eigensolver only proposes a matrix majorant.
Integer arithmetic checks its validity and all strict inequalities.
"""

from fractions import Fraction
from pathlib import Path

import jax
import numpy as np
from flint import fmpz_mat

from gaussianx.experiment import read_rows, write_rows
from gaussianx.lattice import rectangular_hopping

OUT = Path(__file__).parent
SCALE = 40
SHIFT = 4  # one tenth in units of 1/40


def identity(n):
    return np.eye(n, dtype=int).astype(object)


def positive(matrix):
    """A symmetric integer matrix is positive definite iff det(x I + M)
    has strictly positive coefficients. Its roots are real.
    """
    assert np.array_equal(matrix, matrix.T)
    return all(c > 0 for c in fmpz_mat((-matrix).tolist()).charpoly().coeffs())


def square():
    x, y = np.indices((10, 10)).reshape(2, -1)
    with jax.enable_x64():
        t = np.asarray(rectangular_hopping((10, 10), pbc=False))
    np.testing.assert_array_equal(-t, abs(x[:, None] - x) + abs(y[:, None] - y) == 1)
    twice_r2 = ((2 * x - 9) ** 2 + (2 * y - 9) ** 2) // 2
    return t.astype(int).astype(object), x + y, twice_r2.astype(object)


def positive_trace_bound(matrix):
    """Return a certified upper bound on the trace of the positive part."""
    eig, vec = np.linalg.eigh(np.asarray(matrix, dtype=float))
    trial = (vec * np.maximum(eig, 0)) @ vec.T
    majorant = np.rint((trial + trial.T) / 2).astype(int).astype(object)
    majorant += len(matrix) * identity(len(matrix))
    assert positive(majorant) and positive(majorant - matrix)
    return int(np.trace(majorant))


def four(h, layer, shift):
    """Contradict an empty spin direction in the six-site corner at u=4.

    h includes the nominal potential, scaled by 40. The coefficient
    arrays f, g and J below are in thousandths. Within each shell the first
    coordinate increases. A semidefinite optimization supplied
    the trial coefficients. No accuracy assumption on it is used.
    """
    m = SCALE
    n = 1000
    eye = identity(len(h))
    h = h + shift * eye
    radius = np.sum(abs(h), axis=1) - abs(h.diagonal())
    assert min(h.diagonal() - radius) >= -61 * m // 10
    assert max(h.diagonal() + radius + 4 * m) <= 86 * m // 10
    # In lexicographic site order the lengths of the rows are 5,4,3,2,1.
    keep = layer <= 4
    h = h[keep][:, keep]
    levels = layer[keep]
    eye = identity(len(h))
    f = np.array(
        [223, 329, 259, 174, 0, 329, 512, 373, 0, 259, 373, 0, 174, 0, 0], dtype=object
    )
    g = np.array(
        [2, 1, 9, -13, 28, 1, 12, -30, 93, 9, -30, 130, -13, 93, 28], dtype=object
    )
    assert not np.any(f[levels > 3])
    assert f[levels == 3] @ np.array([1, -1, 1, -1]) == 0
    # J is ordered first by membership in A_3, then lexicographically.
    block = np.array(
        [
            [185, -35, 76, -35, -290, 76, 0, -2, -2, 0],
            [138, 270, 62, -99, -292, 29, 0, -130, 65, 0],
            [-9, 20, 242, -44, -171, 70, 0, -151, 90, 0],
            [138, -99, 29, 270, -292, 62, 0, 65, -130, 0],
            [30, 113, -158, 113, 378, -158, 0, -96, -96, 0],
            [-9, -44, 70, 20, -171, 242, 0, 90, -151, 0],
        ],
        dtype=object,
    )
    j = np.diag(np.array([0] * 6 + [1, 98, 98, 1], dtype=object))
    j[:6] = block
    assert positive(j + j.T)
    order = np.r_[np.flatnonzero(levels < 3), np.flatnonzero(levels == 3)]
    embed = eye[:, order]
    j = embed @ j @ embed.T
    # a + tr(M X), scaled by 2 * 147 * m * n^2.
    a = 2 * (
        147 * (f @ h @ (f + 2 * g)) + 86 * (g @ (h + (4 * m + 61 * m // 10) * eye) @ g)
    )
    matrix = 147 * (8 * m * np.diag(f * (f + 2 * g)) - n * (j.T @ h + h @ j))
    return Fraction(a + positive_trace_bound(matrix), 2 * 147 * m * n**2)


def ferromagnet(t, h):
    """Compare a fully polarized state with a staggered determinant."""
    cost = sum(
        Fraction(deg * SCALE, -4 * (diag + SHIFT))
        for deg, diag in zip(abs(t).sum(axis=1), h.diagonal(), strict=True)
    )
    assert max(h.diagonal()) + SHIFT < 0 and cost < 31
    t2 = t @ t
    gain = Fraction(np.trace(t2), 10) - Fraction(np.trace(t2 @ t2), 1000)
    assert gain == Fraction("33.056")
    return gain - cost


def verify(u, trap, r):
    """Check all four corners by reflection of the square."""
    t, layer, twice_r2 = square()
    m = SCALE
    factor = m * trap / 2
    assert factor.denominator == 1
    h = m * t + np.diag(int(factor) * twice_r2 - (m * u // 2))
    # No scalar zero on the smaller triangles, including either endpoint.
    for j in range(1, r):
        keep = layer < j
        a = h[keep][:, keep]
        eye = identity(len(a))
        for p in (0, 1):
            b = a + p * m * u * eye
            assert positive(b @ b - SHIFT**2 * eye)
    # A balanced determinant on two central sites beats the vacuum.
    assert 2 * (-Fraction(u, 2) + Fraction(1, 10) + trap / 2) < 0
    # A filled spin has nonpositive energy expectation on every orbital.
    f = (
        (layer == 0).astype(int).astype(object)
        if u != 10
        else (2 * (layer == 0).astype(int) - (layer == 1).astype(int)).astype(object)
    )
    assert not np.any(f[layer >= r])
    full = Fraction(f @ h @ f - SHIFT * (f @ f), m)
    assert full > 0
    if u in (1, 3):
        # Extend the test by one diagonal, orthogonal to the alternating line.
        f = (2 * (layer <= r)).astype(object)
        if u == 3:
            end = np.flatnonzero(layer == r)
            f[end[[0, -1]]] = 1
        assert f[layer == r] @ ((-1) ** np.arange(r + 1)) == 0
        empty = -Fraction(f @ h @ f + (m * u + SHIFT) * (f @ f), m)
    elif u == 4:
        empty = -max(four(h, layer, s) for s in (-SHIFT, SHIFT))
    else:
        assert u == 10 and r == 6
        empty = ferromagnet(t, h)
    assert empty > 0
    return full, empty


def main():
    source = read_rows(OUT / "published_1005_5284_equilibrium.csv")
    cases = {(1, "0.05"): 3, (3, "0.05"): 4, (4, "0.1"): 3, (10, "0.1"): 6}
    rows = []
    for (u, trap), r in cases.items():
        (reading,) = [
            row
            for row in source
            if row["figure"] == "18"
            and Fraction(row["u"]) == u
            and Fraction(row["V_t"]) == Fraction(trap)
        ]
        lower = Fraction(reading["published"]) - Fraction(reading["dy"])
        assert lower > 0
        filled, empty = verify(u, Fraction(trap), r)
        rows.append(
            dict(
                u=u,
                V_t=trap,
                mu_low=-u / 2 - 0.1,
                mu_high=-u / 2 + 0.1,
                r=r,
                filled_margin_lower=(filled * 10**6 // 1) / 10**6,
                empty_margin_lower=(empty * 10**6 // 1) / 10**6,
                published_lower=float(lower),
                pairing_upper=0,
            )
        )
    write_rows(OUT / "1005_5284_open_square.csv", rows)


if __name__ == "__main__":
    main()
