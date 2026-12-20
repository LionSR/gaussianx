r"""The direction of the Néel vector in Figs. 10 and 11 of arXiv:1005.5284v2.

Use the half-filled gap equation to enclose the two coefficients of each
correlation in the squared direction cosine. Intersect all marker intervals.
Separately compare the prediction from just the peak with all the markers
outside that peak. Energies are in units of the hopping.
"""

from fractions import Fraction
from itertools import product
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flint import arb, ctx

from gaussianx.experiment import read_rows, write_rows
from gaussianx.lattice import dispersion_cubic
from gaussianx.models import hubbard_equilibrium as eq

if __package__:
    from .population_bounds import lower, upper
else:
    from population_bounds import lower, upper


OUT = Path(__file__).parent
SITES = tuple(product(range(10), repeat=2))
V = len(SITES)
PEAK = (5, 5)
ORIGIN = (0, 0)


def ball(x):
    return arb(x.numerator) / x.denominator


def lo(x):
    return Fraction(str(x.lower().fmpq()))


def hi(x):
    return Fraction(str(x.upper().fmpq()))


def readings(folder):
    """Allow for calibration, marker positions and five-place tabulation."""
    frame = read_rows(folder / "published_1005_5284_spin_axes.csv")
    margins = {}
    cuts = {}
    for row in frame:
        slope = abs(Fraction(row["slope"]))
        a = Fraction(row["pdf_allowance"])
        margins[row["figure"]] = slope * a + Fraction(row["printed_half_digit"])
        if not row["side"]:
            continue
        tick, cut, frame_y, x, y = (
            Fraction(row[k]) for k in ("tick", "cut", "frame", "x", "y")
        )
        c, b, v = abs(tick - cut), abs(x - cut), y - frame_y
        assert min(c, b, v) > a and (x - cut) * (tick - cut) < 0
        # The vertical tick is labelled 80. The last visible segment is
        # projected to the tick through its intersection with the frame.
        top = Fraction(row["intercept"]) - slope * frame_y
        cuts[row["side"]] = (
            top + slope * ((c - a) * (v - a) / (b + a) - a),
            top + slope * c * v / b,
            top + slope * ((c + a) * (v + a) / (b - a) + a),
        )
    left, right = cuts["left"], cuts["right"]
    clipped = max(left[0], right[0]), (left[1] + right[1]) / 2, min(left[2], right[2])
    if not clipped[2] > clipped[1] > clipped[0] > 80:
        raise ArithmeticError("The two sides fail to identify a clipped peak.")
    data = {}
    for row in read_rows(folder / "published_1005_5284_fig10_11.csv"):
        key = (int(row["u"]), row["quantity"], (int(row["x"]), int(row["y"])))
        y = Fraction(row["value"])
        err = margins[row["figure"]]
        interval = y - err, y, y + err
        if key in data and data[key] != interval:
            raise ArithmeticError("The two ends of the path disagree.")
        data[key] = interval
    if len(data) != 299 or (10, "S", PEAK) in data:
        raise ValueError("Unexpected magnetic paths.")
    data[10, "S", PEAK] = clipped
    return data


def coefficients(u, gap, cosine):
    """Compute C and S from the one-particle projector using real balls."""
    eps = [-2 * (cosine[i] + cosine[j]) for i, j in SITES]

    def gap_residual(b):
        return u * sum(1 / (e * e + b * b).sqrt() for e in eps) - 2 * V

    left, right = arb(str(gap)) - arb("1e-13"), arb(str(gap)) + arb("1e-13")
    if not gap_residual(left) > 0 or not gap_residual(right) < 0:
        raise ArithmeticError("Unbracketed magnetic gap.")
    b = left.union(right)
    inv = [1 / (e * e + b * b).sqrt() for e in eps]
    m2 = (2 * b / u) ** 2
    z = sum((b * f) ** 2 for f in inv) / V
    corr = {}
    for r in SITES:
        origin = int(r == ORIGIN)
        a = (
            origin
            - sum(
                e * f * h
                for e, f, h in zip(eps, inv, cosine_matrix(cosine, r), strict=True)
            )
            / V
        )
        c = (
            b
            * sum(f * h for f, h in zip(inv, cosine_matrix(cosine, r), strict=True))
            / V
        )
        corr["C", r] = (origin - (a * a - c * c) / 2, (-1) ** sum(r) * m2 - c * c)
    for k in SITES:
        phase = cosine_matrix(cosine, k)
        corr["S", k] = tuple(
            sum(h * corr["C", r][j] for r, h in zip(SITES, phase, strict=True))
            for j in (0, 1)
        )
    # At zero wave vector the origin average is Var(N_up - N_down)/V.
    for k, target in [(ORIGIN, (z, -z)), (PEAK, (arb(1), V * m2 - z))]:
        for got, want in zip(corr["S", k], target, strict=True):
            if not (got - want).contains(0) or not abs(got - want) < arb("1e-8"):
                raise ArithmeticError("Magnetic sum rule failed.")
    return corr, z


def cosine_matrix(cosine, r):
    return [cosine[(r[0] * i + r[1] * j) % 10] for i, j in SITES]


def constrain(interval, a, b, reading):
    """Outer enclosure of all s with a+b*s in the ordinate interval."""
    x, y = interval
    low, _, high = reading
    if b.contains(0):
        if not ball(low) < a + b * arb("0.5 +/- 0.5") < ball(high):
            raise ArithmeticError("Unresolved direction-independent reading.")
        return interval
    p, q = (ball(low) - a) / b, (ball(high) - a) / b
    return max(x, min(lo(p), lo(q))), min(y, max(hi(p), hi(q)))


def analyse(u, gap, data, rows):
    cosine = [(arb(i) / 5).cos_pi() for i in range(10)]
    corr, z = coefficients(u, gap, cosine)
    peak = data[u, "S", PEAK]
    a, b = corr["S", PEAK]
    weight = (ball(peak[1]) - a) / b
    fitted = arb(rows[0]["cos2"])
    allowed = {q: (Fraction(0), Fraction(1)) for q in ("C", "S")}
    counts = {q: 0 for q in allowed}
    fixed = 0
    isotropic = 0
    predictions = []
    for row in rows:
        q = row["quantity"]
        r = int(row["x"]), int(row["y"])
        a, b = corr[q, r]
        # Unlike the enclosed Fourier sum, the real-space orbitals were
        # obtained by minimization. A peak sums over all 100 sites.
        reference_error = max(
            hi(abs(a - arb(row["transverse"]))),
            hi(abs(a + b - arb(row["collinear"]))),
        )
        if reference_error > Fraction("2e-8"):
            raise ArithmeticError(
                "The direct projector disagrees with the rotated states."
            )
        low, centre, high = data[u, q, r]
        if row["published"]:
            assert Fraction(row["published"]) == centre
        else:
            assert u == 10 and q == "S" and r == PEAK
        allowed[q] = constrain(allowed[q], a, b, (low, centre, high))
        at_fit = a + b * fitted
        at_peak = a + b * weight
        from_fit = bool(ball(low) < at_fit < ball(high))
        from_peak = bool(ball(low) < at_peak < ball(high))
        if not from_fit:
            raise ArithmeticError("The archived fit fails a reading interval.")
        if q != "S" or r != PEAK:
            counts[q] += int(from_peak)
        collinear = a + b
        uniform = a + b / 3
        fixed += int(collinear < ball(low) or collinear > ball(high))
        isotropic += int(uniform < ball(low) or uniform > ball(high))
        predictions.append(
            dict(
                u=u,
                quantity=q,
                index=row["index"],
                x=r[0],
                y=r[1],
                reading="marker" if row["published"] else "straight segments",
                low=lower(low),
                central=float(centre),
                high=upper(high),
                difference_from_real_space_upper=float(reference_error),
                from_C=float(at_fit),
                C_in_range=from_fit,
                from_peak=float(at_peak),
                peak_in_range=from_peak,
                calibration=(q == "S" and r == PEAK),
            )
        )
    L = max(allowed["C"][0], allowed["S"][0])
    H = min(allowed["C"][1], allowed["S"][1])
    if not (0 < L < H < 1) or not (ball(L) < fitted < ball(H)):
        raise ArithmeticError("Spin direction is unresolved.")
    if not fixed or not isotropic:
        raise ArithmeticError("The two control directions must violate a reading.")
    # Test the negative control with D=0 and the isotropic average s=1/3.
    result = dict(
        u=u,
        C_low=lower(allowed["C"][0]),
        C_high=upper(allowed["C"][1]),
        S_low=lower(allowed["S"][0]),
        S_high=upper(allowed["S"][1]),
        joint_low=lower(L),
        joint_high=upper(H),
        cos2_fit=rows[0]["cos2"],
        cos2_from_peak=float(weight),
        imbalance2_low=lower(V * lo(z) * (1 - H)),
        imbalance2_high=upper(V * hi(z) * (1 - L)),
        peak_low=lower(peak[0]),
        peak_centre=float(peak[1]),
        peak_high=upper(peak[2]),
        predicted_peak_low=lower(
            lo(corr["S", PEAK][0] + corr["S", PEAK][1] * ball(allowed["C"][0]))
        ),
        predicted_peak_high=upper(
            hi(corr["S", PEAK][0] + corr["S", PEAK][1] * ball(allowed["C"][1]))
        ),
        from_peak_C=counts["C"],
        from_peak_other_S=counts["S"],
        excluded_fixed=fixed,
        excluded_isotropic=isotropic,
    )
    return result, predictions


def main(folder=OUT):
    data = readings(folder)
    observed = read_rows(folder / "1005_5284_fig10_11_comparison.csv")
    with jax.enable_x64():
        eps = dispersion_cubic((10, 10), double_bonds=False)
        gaps = np.asarray(
            jax.vmap(lambda u: eq.half_filled_bcs(eps, u).gap)(jnp.arange(1.0, 11.0))
        )
    summary, detail = [], []
    with ctx.workprec(192):
        for u, gap in enumerate(gaps, 1):
            rows = [r for r in observed if int(r["u"]) == u]
            assert len(rows) == 32
            s, points = analyse(u, gap, data, rows)
            summary.append(s)
            detail.extend(points)
    write_rows(folder / "1005_5284_spin_intervals.csv", summary, lineterminator="\n")
    write_rows(folder / "1005_5284_spin_predictions.csv", detail, lineterminator="\n")


if __name__ == "__main__":
    main()
