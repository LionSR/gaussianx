r"""Can the three panels of Fig. 2 of `arXiv:1305.4577` be averages over the site x?

No. The published points contradict two inequalities, which hold for the averages $C$, $S$ and $A$ over all 100 sites
in every state. Let $n_x=n_{x\uparrow}+n_{x\downarrow}$, $m_x=n_{x\uparrow}-n_{x\downarrow}$ and $\rho=N/100$, where
$N$ is the mean number of fermions. Since $m_x^2=n_x-2n_{x\uparrow}n_{x\downarrow}$, we have $C(0)\le\rho$ and
$A(0)=[\rho-C(0)]/2$.

**The labels (1,2), ..., (1,10) of panel (c) are sites.** Then the panel shows the nine other sites on the line of the
site (1,1). Let $Q_b$ and $M_b$ be the sums of $n_x$ and of $m_x$ over the ten sites of line $b$. Because
$Q_b^2-M_b^2=4N_{b\uparrow}N_{b\downarrow}$,

$$
\frac1{100}\sum_b\langle Q_b^2\rangle
=\frac1{100}\sum_b\langle M_b^2\rangle+4\sum_{y=1}^9A(0,y)+2[\rho-C(0)],\qquad
\frac1{100}\sum_b\langle M_b^2\rangle=\frac1{10}\sum_{a=0}^9S(2\pi a/10,0).
$$

For an integer $Q$ and an integer $k$ the product $(Q-k)(Q-k-1)$ is not negative. With $k=9$ and $\rho=0.98$ the left
side is at least $19\rho-9=9.62$, while the points allow at most 7.19 on the right. With $k=8$ and $\rho\ge C(0)$ the
sum of the first two terms on the right is at least $17C(0)-7.2$, whatever the number of particles. For lines in the
other direction $\sum_xC(x,0)$ takes the place of the mean of $S$.

**The labels are displacements.** Then the last one is $e=(1,0)$ because of the periodic boundaries. With the average
$G=\langle n_xn_{x+e}\rangle$,

$$
C(e)+4A(e)=G+2[A(e)-A(-e)].
$$

Here $2[A(e)-A(-e)]$ is the average of $m_x(n_{x+e}-1)-(n_x-1)m_{x+e}$. With $\vert n_x-1\vert=1-m_x^2$ its modulus is
at most $2[1-C(0)]$. Expanding $(n_x-1)(n_{x+e}-1)\ge-\frac12[(n_x-1)^2+(n_{x+e}-1)^2]$ gives $G\ge2\rho+C(0)-2$, and
$n_x\ge m_x^2$, where $m_x^2$ is 0 or 1, gives $G\ge2C(0)-1$. The left side is therefore at least $2\rho+3C(0)-4$ and
at least $4C(0)-3$.

The published points enter with all reading errors in favour of agreement. As a check, the averages of the stored
states satisfy both inequalities. In a product state with alternating spins the averages satisfy them with equality,
and the values at a single site with spin down violate them.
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
