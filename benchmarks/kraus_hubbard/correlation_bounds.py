r"""Can all three panels of Fig. 2 of 1305.4577v2 be origin averages?

For a line of ten sites write Q and M for the sum and the difference
of the two spin populations. Its mean square charge is determined by
the mean square of M and the sum of ten opposite-spin correlations.
The nine off-site terms are accessible if the points (1,2), ..., (1,10)
label sites relative to the site (1,1). A separate nearest-neighbour
inequality tests the interpretation as displacement vectors.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import numpy as np

from gaussianx.experiment import read_rows, write_rows

if __package__:
    from . import kraus_data as kd
else:
    import kraus_data as kd


OUT = Path(__file__).resolve().parent


def bounds(folder=OUT):
    """Round every reading independently in the direction favouring agreement."""
    lo, hi = {}, {}
    for row in read_rows(folder / "published_1305_4577_fig2.csv"):
        key = (row["observable"], int(row["index"]))
        value, error = Decimal(row["published"]), Decimal(row["reading"])
        lo[key], hi[key] = value - error, value + error
    if len(hi) != 41:
        raise ValueError("Expected 16 spin, 16 momentum and 9 density readings.")

    def line(key):
        # The average is invariant under reversal of the displacement.
        return sum(w * hi[key, i] for i, w in enumerate((1, 2, 2, 2, 2, 1)))

    c = lo["C", 0]
    a = 4 * sum(hi["A", i] for i in range(9))
    rho = Decimal(98) / 100
    for axis, spin in (("second", line("S") / 10), ("first", line("C"))):
        # J = sum of <Q^2> over the ten lines divided by 100.
        # J = spin + a + 2(rho-C0). For integer Q one has
        # Q^2 >= (2k+1)Q - k(k+1). For k=8 use rho >= C0.
        for n, lower in (
            ("any", 17 * c - Decimal("7.2")),
            ("98", 17 * rho + 2 * c - 9),
        ):
            yield dict(
                labels="sites",
                axis=axis,
                particles=n,
                lower=lower,
                upper=spin + a,
                gap=lower - spin - a,
            )

    # Literal displacement (1,10) = (1,0) on the torus. Here compare
    # C(1,0) + 4 A(1,0), bounding the two spin orders separately.
    upper = hi["C", 1] + 4 * hi["A", 8]
    for n, lower in (("any", 4 * c - 3), ("98", 2 * rho + 3 * c - 4)):
        yield dict(
            labels="displacements",
            axis="first",
            particles=n,
            lower=lower,
            upper=upper,
            gap=lower - upper,
        )


def line_tests(c, a, s, rho):
    """Report the line moment and the slack of both inequalities on each axis."""
    np.testing.assert_allclose(2 * a[0, 0] + c[0, 0], rho, atol=1.0e-10, rtol=0.0)
    rows = []
    for (dx, dy), spins, opposite, modes in (
        ((1, 0), c[:, 0], a[:, 0], s[0, :]),
        ((0, 1), c[0, :], a[0, :], s[:, 0]),
    ):
        np.testing.assert_allclose(spins.sum(), modes.mean(), atol=1.0e-10, rtol=0.0)
        j = spins.sum() + 4 * opposite.sum()
        pair = c[dx, dy] + 4 * a[dx, dy]
        rows.append((j, j - (19 * rho - 9), pair - (2 * rho + 3 * c[0, 0] - 4)))
    return np.asarray(rows)


def controls(path):
    """Check both inequalities on the averages over all 100 computed origins."""
    data = kd.load(path)
    c, a, s = (data["origins_" + key].mean(axis=0) for key in ("C", "A", "S"))
    if not (line_tests(c, a, s, 0.98)[:, 1:] >= -1.0e-10).all():
        raise ArithmeticError("An origin average failed a charge inequality.")


def neel_controls():
    """Compare the mean over origins with a single down-spin origin."""
    m = (-1.0) ** np.indices((10, 10)).sum(axis=0)
    # In a Neel product, C is independent of the origin. A is not.
    s = np.fft.fft2(m).real
    mean = line_tests(m, (1 - m) / 4, s, 1.0)
    np.testing.assert_allclose(mean, [[10.0, 0.0, 0.0]] * 2, rtol=0.0, atol=1.0e-12)
    fixed = line_tests(m, np.zeros_like(m), s, 1.0)
    if not (fixed[:, 1:] < 0.0).all():
        raise ArithmeticError("The chosen origin should violate both bounds.")

    # Remove spins of opposite sign in different rows and columns. Now
    # every line has nine or ten particles, so the charge bound is sharp.
    m[0, 0] = m[1, 2] = 0.0
    up, down = (m > 0).astype(float), (m < 0).astype(float)

    def average(x, y):
        return np.fft.ifft2(np.conj(np.fft.fft2(x)) * np.fft.fft2(y)).real / x.size

    c, a = average(m, m), average(up, down)
    result = line_tests(c, a, np.fft.fft2(c).real, 0.98)
    exact = [np.mean((abs(m).sum(axis=i)) ** 2) / 10 for i in (0, 1)]
    np.testing.assert_allclose(result[:, 0], exact, rtol=0.0, atol=1.0e-12)
    np.testing.assert_allclose(result[:, 1], 0.0, rtol=0.0, atol=1.0e-12)


if __name__ == "__main__":
    neel_controls()
    for prefix in ("1305_4577", "1305_4577_fixed"):
        controls(OUT / f"{prefix}_corr6.nc")
    write_rows(OUT / "1305_4577_correlation_bounds.csv", list(bounds()))
