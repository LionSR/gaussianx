r"""Rigorous tests for the density in Fig. 12 of arXiv:1005.5284v2.

Use the shifted repulsion at U/t = 6 on the periodic 10 by 10 square.
All energies below are total energies. The potential couples to N - 100.
The proof, including both types of spin order, is in the adjoining README.
No variational solver and no reference ordinates enter the lower bounds.
"""

from __future__ import annotations

from fractions import Fraction
from math import isqrt
from pathlib import Path

import jax
import numpy as np
from flint import arb, ctx

from gaussianx.experiment import read_rows, write_rows
from gaussianx.lattice import rectangular_hopping
from gaussianx.models import hubbard_equilibrium as eq
from gaussianx.vqs import CollinearGeminals

if __package__:
    from . import kraus_data as kd
    from .reproduce_1305_4577 import occupied
    from .population_bounds import lower, upper
else:
    import kraus_data as kd
    from reproduce_1305_4577 import occupied
    from population_bounds import lower, upper

OUT = Path(__file__).resolve().parent
SCALE = 10_000
UNIT = 6 * SCALE**2
SUBDIVISIONS = 8
E0_LOW = Fraction("-209.269530022")
E0_HIGH = Fraction("-209.2695300")
GAP_LOW = "2.48220136876181"
GAP_HIGH = "2.48220136876182"


def half_filling():
    """Enclose the root and check the coefficients in the charge inequalities."""
    e = [-2 * (arb(j) / 5).cos_pi() for j in range(10)]
    levels = [(x + y) * (x + y) for x in e for y in e]

    def weights(r):
        return [(s + r**2).sqrt() for s in levels]

    def equation(r):
        return 3 * sum(1 / w for w in weights(r)) - 100

    lo, hi = arb(GAP_LOW), arb(GAP_HIGH)
    if not equation(lo) > 0 or not equation(hi) < 0:
        raise ArithmeticError("The half-filled gap is not bracketed.")
    b = lo.union(hi)
    w = weights(b)
    e0 = 100 * b**2 / 6 - sum(w)
    if (
        not arb(E0_LOW.numerator) / E0_LOW.denominator
        < e0
        < arb(E0_HIGH.numerator) / E0_HIGH.denominator
    ):
        raise ArithmeticError("The energy lies outside the stated interval.")

    # For r in [0,b], bound a(r)^2 / (4 C(r)) on each subinterval.
    D = 2 * (16 + b**2).sqrt() + b
    c = b / 2 + b**2 / (2 * D)
    if not c > arb("1.500037"):
        raise ArithmeticError("The linear coefficient is too small.")
    for j in range(64):
        a = 1 / (2 * (b + b * j / 64)) + 1 / (2 * D)
        v = weights(b * (j + 1) / 64)
        C = sum(1 / (2 * x * (x + y) ** 2) for x, y in zip(w, v, strict=True))
        if not a**2 / (4 * C) < arb("0.01148"):
            raise ArithmeticError("The bound on the quadratic correction failed.")

    # For arbitrary spin fields, estimate the off-diagonal weights of
    # 9 W^{-1} diag(p) W^{-1} and the four contributions in (3c).
    off = arb("0.035")
    w_max = (16 + b**2).sqrt()
    if not (
        0 < 9 * sum(1 / x**2 for x in w) / 100 - 1 < off
        and (9 + 49 * off) / (2 * D) < arb("0.452")
        and 9 / (2 * D) < arb("0.38")
        and (arb(27).sqrt() + off * w_max * w_max.sqrt()) / D < arb("0.47")
        and off * w_max / (2 * D) < arb("0.007")
        and b / 2 > arb("1.24")
        and arb("0.452") + arb("0.47") ** 2 / (4 * arb("0.49"))
        < arb("1.24") * arb("1.05") / arb("2.29")
    ):
        raise ArithmeticError("The unrestricted plateau estimate failed.")

    # A separate clipped weight gives a limit on the mean doping without
    # any spatial hypothesis. The cutoffs are choices of dual variables.
    for h, cutoff, mass, limit in [
        ("1.5", "1.34547", "2.2152", "12.54"),
        ("2", "1.43375", "1.368", "42"),
    ]:
        c, d = arb(cutoff), arb(limit)
        v = [x.max(2 * c) for x in weights(arb(mass))]
        if not 3 * sum(1 / x for x in v) <= 100:
            raise ArithmeticError("The magnetic coefficient has the wrong sign.")
        base = -sum(x + s / x for x, s in zip(v, levels, strict=True)) / 2
        if not base + (c - arb(h)) * d + 3 * d**2 / 200 > e0:
            raise ArithmeticError("The proposed cutoff is insufficient.")
        if not c - arb(h) + 3 * d / 100 > 0:
            raise ArithmeticError("The lower bound must increase beyond the cutoff.")


def dispersion():
    """Integers within one unit of -2 S cos(2 pi k/10)."""
    phi = (SCALE + isqrt(5 * SCALE**2)) // 2
    half = np.array([2 * SCALE, phi, phi - SCALE, SCALE - phi, -phi], dtype=np.int64)
    return np.concatenate([-half, half])


def roots(n):
    """Integer enclosures checked by squaring, independently of floating point."""
    # The largest nested radicand is bounded by (16+36+36) S^4.
    if n.dtype != np.int64 or np.min(n) < 0 or np.max(n) > 88 * SCALE**4:
        raise ArithmeticError("Invalid radicand.")
    x = np.sqrt(n).astype(np.int64)
    x -= x * x > n
    if not np.all((x * x <= n) & (n < (x + 1) * (x + 1))):
        raise ArithmeticError("Square root not enclosed.")
    return x, x + (x * x != n)


def cone(q, z, r):
    """Lower endpoints of 200 energies in units 1/(2 S) for a conical spiral."""
    t = dispersion()
    band = t[:, None] + t
    e, f = band.ravel(), np.roll(band, q, axis=(0, 1)).ravel()
    low, high = roots((e - f - 2 * z) ** 2 + (2 * r) ** 2)
    return np.concatenate([e + f - high, e + f + low], axis=-1)


def orthogonal(a, b, c):
    """The three orthogonal staggered components give four-site momentum blocks."""
    x, y = (t.ravel() ** 2 for t in np.meshgrid(*[dispersion()[:5]] * 2))
    w = x + y + a * a + b * b + c * c
    lo, hi = roots(x * y + x * a * a + y * b * b)
    _, outer = roots(w + 2 * hi)
    _, inner = roots(w - 2 * lo)
    # Only the lowest 100 levels are needed. Each negative root occurs twice.
    return -2 * np.repeat(np.concatenate([outer, inner], axis=-1), 2, axis=-1)


def integer_bounds(spectrum, fields):
    """Minimize the certified bound at integer absolute dopings 1,...,100."""
    n = np.arange(99, -1, -1)
    occupied_sum = np.cumsum(np.sort(spectrum, axis=1)[:, :99], axis=1)
    bands = np.column_stack(
        [occupied_sum[:, ::-1], np.zeros(len(fields), dtype=np.int64)]
    )
    # Band error from the exact golden ratio is at most 2/S per orbital.
    bands -= 4 * n
    d = 100 - n
    energy = bands * (3 * SCALE) + 100 * (fields**2).sum(axis=1, keepdims=True)
    energy += (3 * d**2 - 400 * d) * (UNIT // 200)
    # The subtraction is in integer units rounded against the lower bound.
    nodal = energy.min(axis=0) - int(E0_HIGH * UNIT)
    loss = Fraction(100 * fields.shape[1], 6 * 4 * SUBDIVISIONS**2)
    assert (loss * UNIT).denominator == 1
    return nodal, int(loss * UNIT)


def rotation_bounds():
    """The square symmetries leave 21 momenta and one three-axis family."""
    axis = np.arange(3 * SUBDIVISIONS + 1, dtype=np.int64) * (SCALE // SUBDIVISIONS)
    assert 88 * SCALE**4 < np.iinfo(np.int64).max
    assert (E0_HIGH * UNIT).denominator == 1
    z, r = np.meshgrid(axis, axis)
    fields = np.stack([z.ravel(), r.ravel()], axis=1)
    for i in range(6):
        for j in range(i + 1):
            spectrum = cone((i, j), *np.hsplit(fields, 2))
            yield "cone", i, j, *integer_bounds(spectrum, fields)
    # Exchange of the square axes interchanges the first two amplitudes.
    a, b, c = np.meshgrid(axis, axis, axis)
    fields = np.stack([t[a >= b] for t in (a, b, c)], axis=1)
    spectrum = orthogonal(*np.hsplit(fields, 3))
    yield "orthogonal", None, None, *integer_bounds(spectrum, fields)


def check_identity(hopping):
    """Check (3b) on noncollinear determinants and with a wrong sublattice sign."""
    L = len(hopping)
    b = float(GAP_LOW)
    I = np.eye(2 * L)
    T = np.kron(np.eye(2), hopping)
    e, U = np.linalg.eigh(T)
    W = (U * np.hypot(e, b)) @ U.T
    inv = (U / np.hypot(e, b)) @ U.T
    ref = L * b**2 / 6 - np.trace(W) / 2
    sign = np.diag((-1.0) ** np.indices((10, 10)).sum(axis=0).ravel())
    axis = np.array([[3, 4j], [-4j, -3]]) / 5
    F = np.kron(axis, sign)
    _, Q = np.linalg.eigh(T - b * F)
    # A local spin rotation at a single site breaks the staggered symmetry.
    tilted = Q.copy()
    tilted[[0, L]] = np.array([[3, 4], [-4, 3]]) @ Q[[0, L]] / 5
    J = np.kron([[0, 1], [-1, 0]], sign)
    wrong = np.kron([[0, 1], [-1, 0]], np.eye(L))
    detected = False
    for basis, count in [(Q, L), (tilted, L - 1), (tilted, L + 1)]:
        occ = basis[:, :count]
        gamma = occ @ occ.conj().T
        X = 2 * gamma - I
        local = gamma * np.tile(np.eye(L), (2, 2))
        density = np.diag(local).real.reshape(2, L).sum(axis=0)
        M = 3 * (2 * local - np.diag(np.tile(density, 2)))
        K = T - M
        charge = 1.5 * np.sum((density - 1) ** 2)
        energy = np.trace(T @ gamma).real + charge - np.trace(M @ M).real / 12
        if basis is Q:
            np.testing.assert_allclose(energy, ref, rtol=0, atol=1e-10)
        for conjugation in (J, wrong):
            R = (X + conjugation @ X.conj() @ conjugation.T) / 2
            B = K + W @ (X - R)
            square = np.trace(W @ R @ R + B.conj().T @ inv @ B).real / 4
            if conjugation is J:
                np.testing.assert_allclose(
                    energy - ref, square + charge, rtol=0, atol=1e-10
                )
            else:
                detected |= abs(energy - ref - square - charge) > 0.1
    if not detected:
        raise ArithmeticError("The square must detect a missing sublattice sign.")


def check_spectra(hopping):
    """Compare two analytic spectra with independent site-space diagonalizations."""
    x, y = np.indices((10, 10)).reshape(2, -1)

    def spectrum(mx, my, mz):
        diagonal = np.diag(mz)
        off = -np.diag(mx + 1j * my)
        h = np.block([[hopping + diagonal, off], [off.conj().T, hopping - diagonal]])
        return np.linalg.eigvalsh(h)[:100]

    phase = (2 * x + 3 * y) * (2 * np.pi / 10)
    z, r = np.int64(SCALE // 2), np.int64(SCALE)
    first = spectrum(np.cos(phase), np.sin(phase), np.full(100, 0.5))
    plus = spectrum((-1.0) ** y * 0.5, (-1.0) ** x, (-1.0) ** (x + y) * 1.5)
    wrong = spectrum((-1.0) ** y * 0.5, (-1.0) ** x, np.full(100, 1.5))
    for exact, estimate in [
        (first, cone((2, 3), z, r)),
        (plus, orthogonal(z, r, 3 * z)),
    ]:
        approx = np.sort(estimate)[:100] / (2 * SCALE) - 2 / SCALE
        if not np.all((approx <= exact + 1e-12) & (exact - approx < 0.001)):
            raise ArithmeticError("The spin spectrum failed its independent check.")
    if np.max(abs(plus - wrong)) < 0.1:
        raise ArithmeticError("The control must detect a missing sublattice sign.")


def wall_trial(folder, hopping):
    """Upper bound from the diagonal wall determinant, independently normalized."""
    trials = kd.load(folder / "1305_4577_determinants.nc")
    (index,) = np.flatnonzero((trials["N"] == 80) & (trials["U"] == 6))
    run = trials["run"][index]
    (row,) = [
        r
        for r in read_rows(folder / "1305_4577_determinant_bounds.csv")
        if r["run"] == run
    ]
    assert row["wall"] == "True" and row["converged"] == "True"
    if np.any(trials["beta"][index]):
        raise ArithmeticError("The trial is not a determinant.")
    state = CollinearGeminals(trials["orbitals"][index], np.zeros(40), occupied(80))
    result = eq.geminal_energy_bounds(hopping, "6", state)
    if not Fraction(result.upper) <= Fraction(row["upper"]):
        raise ArithmeticError("The normalized determinant changed.")
    # Here x = -2. Include -3 N + 150 in the shifted energy and 2 (N - 100).
    diff = Fraction(row["upper"]) - 3 * 80 + 150 - 40 - E0_LOW
    if not diff < Fraction("-0.05722"):
        raise ArithmeticError(
            "The trial must violate the bound for rotating spin order."
        )
    assert 2 + diff / 20 < Fraction("1.997139")
    return run, diff


def distance_lower(cost):
    """Round the necessary root-mean-square spin deviation down."""
    scale = 10**10
    return lower(Fraction(isqrt((cost * scale**2) // 150), scale))


def compare(folder, minimum, wall):
    """Compare the local-density and mean-density interpretations separately."""
    readings = {
        Fraction(r["x"]): abs(Fraction(r["reading"])) + Fraction(r["dx"])
        for r in read_rows(folder / "published_1005_5284_fig12_abscissae.csv")
    }
    rows = []
    for r in read_rows(folder / "published_1005_5284_equilibrium.csv"):
        if r["figure"] != "12":
            continue
        x, n, error = (Fraction(r[k]) for k in ("x", "published", "dy"))
        h = abs(x)
        lo = max(Fraction(), 100 * (abs(n - 1) - error))
        hi = 100 * (abs(n - 1) + error)
        plateau = h <= Fraction("1.5")
        if plateau:
            if readings[x] >= Fraction("1.502218"):
                raise ArithmeticError(
                    "The horizontal interval exceeds the stated range."
                )
            unrestricted = 0
        else:
            assert h == 2
            unrestricted = 42
        # The integer-doping envelope is piecewise linear apart from the
        # charge term 3 d^2 / 200. Its chord can exceed it by at most 3/800.
        if lo:
            j = lo.numerator // lo.denominator
            k = -(-hi.numerator // hi.denominator)
            penalty = min(minimum[j : k + 1]) - Fraction(3, 800) + (2 - h) * lo
            if penalty <= 0:
                raise ArithmeticError("The stated density interval was not excluded.")
        else:
            penalty = 0
        # Compare (3) and (3a) at fixed local or mean density.
        constant = Fraction("1.500037") - h
        # Minimize over the mean number while obeying one local reading.
        # The linear coefficient 1/20 is sufficient to put the first minimum at zero.
        A = Fraction(50, 33)
        y = lo / 100
        assert A * y / 50 < Fraction(1, 20)
        slope = max(Fraction(), A * y / 50 - constant)
        gain = slope**2 / (4 * (Fraction("0.00352") + A / 10000))
        local = Fraction(9, 20) * y**2
        mean = constant * lo + 100 * local
        moment_local = max(local, A * y**2 - gain)
        moment_mean = max(mean, constant * lo + Fraction("0.00352") * lo**2)
        advantage = -wall[1] if h == 2 else 0
        # At |x| < 1.502218 at most 0.22 sum(delta^2) is needed
        # for the linear term on each integer sector.
        robust = Fraction(23, 100) * y**2
        row = dict(
            x=r["x"],
            abs_x_upper=upper(readings[x]),
            published=r["published"],
            dy=r["dy"],
            n_if_half_filled=1,
            delta=lower(1 - n),
            within=abs(1 - n) <= error,
            mean_d_min=lower(lo),
            mean_d_max=upper(hi),
            unrestricted_d_upper=upper(unrestricted),
            unrestricted_local_lower=lower(local) if plateau else "",
            unrestricted_mean_lower=lower(mean) if plateau else "",
            with_dx_local_lower=lower(robust) if plateau else "",
            with_dx_mean_lower=lower(100 * robust) if plateau else "",
            rotation_local_lower=lower(A * y**2),
            rotation_mean_lower=lower(penalty),
            constant_length_local_lower=lower(moment_local) if plateau else "",
            constant_length_mean_lower=lower(moment_mean) if plateau else "",
            spin_rms_lower=distance_lower(advantage),
            spin_rms_local_lower=distance_lower(A * y**2 + advantage) if h == 2 else "",
            spin_rms_mean_lower=distance_lower(penalty + advantage) if h == 2 else "",
            wall_run=wall[0] if h == 2 else "",
            wall_minus_neel_upper=upper(wall[1]) if h == 2 else "",
        )
        rows.append(row)
    if len(rows) != 9 or sum(r["within"] for r in rows) != 5:
        raise ArithmeticError("Unexpected density readings.")
    write_rows(folder / "1005_5284_fig12_bounds.csv", rows, lineterminator="\n")


def main(folder=OUT):
    with ctx.workprec(192):
        half_filling()
    with jax.enable_x64():
        hopping = np.asarray(rectangular_hopping((10, 10), pbc=True))
    check_identity(hopping)
    check_spectra(hopping)
    wall = wall_trial(folder, hopping)
    rows = []
    minimum = [Fraction()] + [None] * 100
    for family, i, j, nodes, loss in rotation_bounds():
        for d, node in enumerate(nodes, 1):
            bound = Fraction(int(node) - loss, UNIT)
            if bound <= Fraction(d, 20) + Fraction(3, 200):
                raise ArithmeticError(f"Inconclusive interpolation at d = {d}.")
            minimum[d] = bound if minimum[d] is None else min(minimum[d], bound)
            rows.append(
                dict(
                    family=family,
                    qx_index=i,
                    qy_index=j,
                    d=d,
                    grid_lower=lower(Fraction(int(node), UNIT)),
                    interpolation_upper=upper(Fraction(loss, UNIT)),
                    excess_lower=lower(bound),
                )
            )
    assert len(rows) == 2200
    write_rows(folder / "1005_5284_fig12_symmetry.csv", rows, lineterminator="\n")
    compare(folder, minimum, wall)


if __name__ == "__main__":
    main()
