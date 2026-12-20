r"""Free Hubbard systems in Figs. 9, 15, 17 and 18 of arXiv:1005.5284.

In the periodic system the readings enter only the last two examples. The family of
pure states and the upper bound in the README use only the free hopping
operator. The periodic table gives total energies at mean number 100.
The two open traps use the potential in Eq. (31) and a variable number.
"""

from fractions import Fraction
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.experiment import read_rows, write_rows
from gaussianx.gaussian import fermions
from gaussianx.lattice import PeriodicLattice, rectangular_hopping
from gaussianx.models.kraus_hubbard import kraus_hubbard_hamiltonian
from gaussianx.observable import gaussian_pairing, gaussian_pairing_per_particle
from gaussianx.operator import Hubbard
from gaussianx.vqs import FermionGaussian

OUT = Path(__file__).parent


def readings(folder):
    ref = read_rows(folder / "published_1005_5284_equilibrium.csv")
    (moment,) = [r for r in ref if r["quantity"] == "C0" and float(r["u"]) == 0]
    (pair,) = [
        r
        for r in ref
        if int(r["figure"]) == 18 and float(r["V_t"]) == float(r["u"]) == 0
    ]
    return float(moment["published"]), float(pair["published"])


def compare(folder=OUT):
    """Test the free-shell bound, then construct witnesses at the two readings."""
    L = 10
    V = L**2
    shape = (L, L)
    h = rectangular_hopping(shape, pbc=True)
    H = Hubbard(h, 0.0)
    energies, basis = np.linalg.eigh(np.asarray(h))
    zero = abs(energies) < 1e-10
    lower = energies < -1e-10
    minimum = 2 * energies[lower].sum()
    filled = basis[:, lower] @ basis[:, lower].T
    Q = basis[:, zero] @ basis[:, zero].T
    r = zero.sum() / V
    np.testing.assert_allclose(np.diag(Q), r, rtol=0, atol=1e-12)
    np.testing.assert_allclose(h @ Q, 0, atol=1e-12)
    eye = np.eye(V)
    D = np.diag(PeriodicLattice.hypercube(shape).sublattice_signs())
    R = eye[np.arange(V).reshape(shape)[::-1].ravel()]
    np.testing.assert_allclose(D @ R, -R @ D)
    np.testing.assert_allclose((D @ R @ Q).T, -D @ R @ Q, atol=1e-12)
    spin = np.repeat([-1.0, 1.0], V)
    rows = []

    def measure(name, block, *, p=None, c=None, fitted="", control=False):
        state = FermionGaussian.from_spin_block(jnp.asarray(block))
        n, cov = map(np.asarray, fermions.density_correlations(state.Gamma_f))
        np.testing.assert_allclose(n[:V] + n[V:], 1, atol=1e-12, rtol=0)
        np.testing.assert_allclose(spin @ n, 0, atol=1e-12)
        i = np.arange(V)
        double = cov[i, i + V] + n[:V] * n[V:]
        C = 1 - 2 * double
        P = float(gaussian_pairing(state))
        np.testing.assert_allclose(
            P, float(gaussian_pairing_per_particle(state)) / 2, atol=1e-12
        )
        upper = 0.5 + r * (r / 2 - P)
        energy = float(state.expect(H))
        excess = energy - minimum
        if control:
            if excess <= 1 or C.mean() <= upper:
                raise ArithmeticError(
                    "The localized Néel control should violate the ground-state bound"
                )
        elif abs(excess) > 1e-9 or P > r / 2 + 1e-10 or C.mean() > upper + 1e-10:
            raise ArithmeticError("The free-state energy or moment bound failed")
        defect = np.max(abs(block @ block - block))
        if p is not None:
            np.testing.assert_allclose(P, p, atol=1e-12, rtol=0)
            np.testing.assert_allclose(
                C, 0.5 + (upper - 0.5) * c**2, atol=1e-12, rtol=0
            )
            np.testing.assert_allclose(
                [defect, spin @ cov @ spin, cov.sum() - 2 * V * P], 0, atol=1e-10
            )
        rows.append(
            dict(
                state=name,
                fitted_to=fitted,
                control=control,
                shell_rank=zero.sum(),
                mean_N=n.sum(),
                variance_N=cov.sum(),
                variance_imbalance=spin @ cov @ spin,
                energy=energy,
                ground_energy=minimum,
                energy_excess=excess,
                purity_defect=defect,
                cosine=c,
                P=P,
                max_P=r / 2,
                C0=C.mean(),
                min_local=C.min(),
                max_local=C.max(),
                upper_C0_at_P=upper,
                slack=upper - C.mean(),
            )
        )

    def pure(name, p, c, fitted=""):
        # On the zero shell the two diagonal blocks are equal. The
        # anomalous block anticommutes with their traceless part.
        b = np.sqrt(p / (2 * r))
        a = np.sqrt(0.25 - b**2)
        X = a * (c * D + np.sqrt(1 - c * c) * R) @ Q
        Y = b * D @ R @ Q
        base = filled + 0.5 * Q
        block = np.block([[eye - base - X, Y], [Y.T, base - X]])
        measure(name, block, p=p, c=c, fitted=fitted)

    half = filled + 0.5 * Q
    z = np.zeros_like(half)
    measure("equal mixture", np.block([[eye - half, z], [z, half]]))
    localized = (eye + D) / 2
    measure("localized spins", np.block([[localized, z], [z, localized]]), control=True)
    pure("unpaired", 0.0, 0.0)
    pure("staggered", 0.0, 1.0)
    pure("maximal pairing", r / 2, 0.0)
    moment, pair = readings(folder)
    pure("upper boundary", pair, 1.0, "Fig. 18")
    cosine2 = (moment - 0.5) / (r * (r / 2 - pair))
    if not 0 <= cosine2 <= 1:
        raise ValueError("The two readings are outside this family of states")
    pure("joint example", pair, np.sqrt(cosine2), "Figs. 9 and 18")
    np.testing.assert_allclose(rows[-1]["C0"], moment, atol=1e-12, rtol=0)
    write_rows(folder / "1005_5284_free_shell.csv", rows, lineterminator="\n")


def free_gaps(vt, mu):
    """Check all roots of the two one-dimensional Jacobi matrices in Fig. 17.

    Evaluate the characteristic polynomial at integer endpoints after
    scaling. The square spectrum consists of the pairwise sums, with
    multiplicity two for spin.
    """
    scale = 10**11
    diagonal = [
        scale * (Fraction(str(vt)) * (2 * i - 9) ** 2 / 4 + Fraction(str(mu)) / 2)
        for i in range(10)
    ]
    if not all(x.denominator == 1 for x in diagonal):
        raise ValueError("The chosen scale must give an integer diagonal.")
    diagonal = list(map(int, diagonal))

    def characteristic(x):
        a, b = 0, 1
        for d in diagonal:
            a, b = b, (x - d) * b - scale**2 * a
        return b

    trial = (
        np.asarray(rectangular_hopping((10,), pbc=False)) + np.diag(diagonal) / scale
    )
    roots = [round(float(x) * scale) for x in np.linalg.eigvalsh(trial)]
    if min(np.diff(roots)) <= 2 or any(
        characteristic(x - 1) * characteristic(x + 1) >= 0 for x in roots
    ):
        raise ArithmeticError("Could not separate the ten one-dimensional levels.")
    levels = sorted(a + b for a in roots for b in roots)
    pos = next(i for i, e in enumerate(levels) if e > 0)
    if (
        levels[pos] != levels[pos + 1]
        or levels[pos + 2] - levels[pos] <= 4
        or min(map(abs, levels)) <= 2
    ):
        raise ArithmeticError("Expected an isolated first empty doublet.")
    other = min(-levels[pos - 1], levels[pos + 2])
    pair = min(abs(a + b) for a in levels for b in levels) - 4
    if pair <= 0:
        raise ArithmeticError("Cannot exclude a stationary anomalous matrix.")
    return (
        2 * pos,
        Fraction(levels[pos] - 2, scale),
        Fraction(levels[pos] + 2, scale),
        Fraction(other - 2, scale),
        Fraction(pair, scale),
    )


def free_traps(folder):
    """Test the two positive readings at zero interaction after the axis exchange."""
    mesh = read_rows(folder / "published_1005_5284_fig17_mesh.csv", default=float)
    points = read_rows(
        folder / "published_1005_5284_fig17_boundaries.csv", default=float
    )
    densities = read_rows(folder / "published_1005_5284_fig15.csv", default=float)
    rows = []
    for c in mesh:
        if c["mu"] != 0 or c["lower"] <= 0:
            continue
        vt, mu = c["V_t"], -c["u"] / 2
        # A local test using only the two outermost crossings on the first edge.
        cuts = sorted(
            (r["y"], r["dy"], r["level"])
            for r in points
            if r["V_t"] == vt
            and abs(r["x"] - (10 - 2 * mu)) <= r["dx"]
            and r["dy"] < r["y"] < 1 - r["dy"]
        )
        (s, ds, a), (t, dt, b) = cuts[0], cuts[-1]
        if a <= b or s + ds >= t - dt:
            raise ValueError("Expected separated crossings with decreasing height.")
        # Round the crossing coordinates out to five decimals before division.
        left = Fraction(int(np.floor((s - ds) * 1e5)), 10**5)
        right = Fraction(int(np.ceil((t + dt) * 1e5)), 10**5)
        intercept = Fraction(str(a)) + (Fraction(str(a)) - Fraction(str(b))) * left / (
            right - left
        )
        p = Fraction(int(intercept * 10000), 10000)
        if not 0 < p <= c["lower"]:
            raise AssertionError("Inconsistent local bound and global reconstruction.")
        n, g, upper, other, pair = free_gaps(vt, mu)

        def occupation(r):
            return ((1 - r) - np.sqrt((1 - r) ** 2 - r * n)) / 2

        # Enclose the smaller root at the conservative threshold p.
        q = Fraction(int(occupation(float(p)) * 10**10), 10**10)
        high = q + Fraction(1, 10**10)
        if not (
            0 < q < high < (1 - p) / 2
            and 4 * q * (1 - p - q) <= p * n <= 4 * high * (1 - p - high)
            and upper * (1 + p) < other * (1 - p - 2 * high)
        ):
            raise ArithmeticError("The lowest shell does not establish the cost.")
        H, _ = kraus_hubbard_hamiltonian((10, 10), u=0.0, V_trap=vt, mu=mu, pbc=False)
        e, V = np.linalg.eigh(np.asarray(H.hopping))
        if (e < 0).sum() * 2 != n:
            raise AssertionError("Particle count differs from the separated spectrum.")
        occupied = V[:, e < 0]
        normal = occupied @ occupied.T
        first = V[:, n // 2 : n // 2 + 2]
        shell = first @ first.T
        np.testing.assert_allclose(e[n // 2 : n // 2 + 2], float(g), rtol=0, atol=5e-11)
        (cell,) = [
            r
            for r in densities
            if r["V_t"] == vt and r["mu_low"] == mu and r["u_left"] == 0
        ]
        lo, hi = cell["lower"], cell["upper"]
        # A compatible example at the midpoint. The occupation is fitted to Fig. 17 alone.
        target = (c["lower"] + c["upper"]) / 2
        x = occupation(target)
        D = normal + x * shell
        F = np.sqrt(x * (1 - x)) * shell
        block = np.block([[np.eye(100) - D, F], [F, D]])
        state = FermionGaussian.from_spin_block(jnp.asarray(block))
        excess = float(state.expect(H)) - 2 * e[e < 0].sum()
        pairing = float(gaussian_pairing_per_particle(state)) / 2
        density = 2 * D[44, 44]
        np.testing.assert_allclose(block @ block, block, rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            [excess, pairing], [4 * x * e[n // 2], target], rtol=0, atol=1e-11
        )
        np.testing.assert_allclose(
            2 * D.diagonal()[[44, 45, 54, 55]], density, rtol=0, atol=1e-12
        )
        rows.append(
            dict(
                V_t=vt,
                u=0,
                mu=mu,
                number=n,
                empty_gap_lower=float(g),
                other_gap_lower=float(other),
                pair_gap_lower=float(pair),
                near_level=a,
                near_distance_lower=float(left),
                far_level=b,
                far_distance_upper=float(right),
                pairing_min=float(p),
                cost_lower=float(4 * g * q),
                ground_center=2 * normal[44, 44],
                density_lower=lo,
                density_upper=hi,
                ground_overlap=lo <= 2 * normal[44, 44] <= hi,
                trial_occupation=x,
                trial_pairing=pairing,
                trial_center=density,
                trial_overlap=lo <= density <= hi,
                trial_excess=excess,
            )
        )
    if len(rows) != 2:
        raise ValueError("Expected two nonzero readings at zero interaction.")
    write_rows(folder / "1005_5284_fig17_free.csv", rows)


if __name__ == "__main__":
    with jax.enable_x64():
        compare()
        free_traps(OUT)
