r"""Ground-state tests for the two square-lattice observables of Shi et al.

The first check uses only the published QMC drawings. The second asks if
the drawn ratios could have used the Gaussian minima as numerators and
ground energies as denominators. The inequalities eliminate the unknown
energies without reconstructing the reference values.
All energies in the comparisons are per site, with no potential term.
"""

from fractions import Fraction
from itertools import product
from pathlib import Path
from typing import NamedTuple

from gaussianx.experiment import read_rows, write_rows

OUT = Path(__file__).parent


class Interval(NamedTuple):
    low: Fraction
    high: Fraction


def interval(row):
    x, w = Fraction(row["published"]), Fraction(row["reading"])
    return Interval(x - w, x + w)


def published():
    rows = read_rows(OUT / "published_2308_06700.csv")
    selected = {}
    for r in rows:
        key = r["method"], r["panel"][0]
        if key not in (("QMC", "4"), ("QMC", "5"), ("error", "4")):
            continue
        L = int(r["L"])
        n = L**2 * Fraction(r["rho"])
        g = -Fraction(r["U"])
        assert n.denominator == g.denominator == 1
        tag = "ratio" if key[0] == "error" else "energy" if key[1] == "4" else "d"
        address = tag, L, int(n), int(g)
        assert address not in selected
        selected[address] = r
    return selected


def minima():
    data = {}
    for r in read_rows(OUT / "2308_06700_gaussian_bounds.csv"):
        L, n = int(r["L"]), int(r["pairs"])
        g = -Fraction(r["U"])
        if r["dim"] == "2" and 4 * n in (L**2, 2 * L**2) and 1 <= g <= 12:
            key = L, n, g
            assert key not in data
            data[key] = Interval(
                *(Fraction(r[f"energy_{k}"]) / L**2 for k in ("lower", "upper"))
            )
    assert len(data) == 96
    return data


def miss(e, other, d, next_d):
    """Minimum excess over the two bounds on e(g) - e(g+1)."""
    return max(0, d.low - e.high + other.low, e.low - other.high - next_d.high)


def direct(source):
    """Allow a common extra half-width for all the energy readings."""
    rows = []
    # A feasibility witness at half filling, found after testing the drawings.
    move = {8: "0.004197715", 9: "-0.004197715", 10: "0.001", 11: "0.001", 12: "-0.002"}
    for n in (25, 50):
        energy = [source["energy", 10, n, g] for g in range(13)]
        occupancy = [source["d", 10, n, g] for g in range(13)]
        e = list(map(interval, energy))
        d = list(map(interval, occupancy))
        diff = [miss(e[g], e[g + 1], d[g], d[g + 1]) for g in range(12)]
        extra = Fraction(max(diff), 2)
        assert extra == (0 if n == 25 else Fraction("0.004020805"))
        y = [Fraction(r["published"]) for r in energy]
        z = [Fraction(r["published"]) for r in occupancy]
        if n == 50:
            for g, step in move.items():
                y[g] += Fraction(step)
            z[8] = d[8].low
        for g in range(13):
            assert e[g].low - extra <= y[g] <= e[g].high + extra
            assert d[g].low <= z[g] <= d[g].high
            if g < 12:
                assert z[g] <= y[g] - y[g + 1] <= z[g + 1]
            curvature = ""
            if 0 < g < 12:
                curvature = float(e[g - 1].low + e[g + 1].low - 2 * e[g].high)
            rows.append(
                dict(
                    L=10,
                    n=n,
                    U=-g,
                    energy=energy[g]["published"],
                    energy_reading=energy[g]["reading"],
                    d=occupancy[g]["published"],
                    d_reading=occupancy[g]["reading"],
                    second_difference_lower=curvature,
                    adjacent_excess=float(diff[g]) if g < 12 else "",
                    minimum_extra=float(extra),
                    witness_energy=float(y[g]),
                    witness_d=float(z[g]),
                )
            )
    write_rows(OUT / "2308_06700_qmc_slopes.csv", rows, lineterminator="\n")


def scaled_gap(e, r, d, signs):
    r"""Check both inequalities after eliminating the unknown reference.

    Write p = 1 ± r for the two possible ratios of negative energies.
    The lower and upper margins are affine separately in each variable.
    A negative maximum excludes this sign choice on the entire box.
    """
    assert all(v.high < 0 for v in e)
    assert all(0 <= v.low <= v.high < 1 for v in r)
    assert d[0].low <= d[1].high
    left, right = [], []
    for x, y in product(*r):
        p, q = 1 + signs[0] * x, 1 + signs[1] * y
        left.append(e[0].high * q - e[1].low * p - d[0].low * p * q)
        right.append(d[1].high * p * q - e[0].low * q + e[1].high * p)
    return max(0, -max(left), -max(right))


def check_margins():
    """An affine energy with slope 1/5 gives equality at both ends."""
    def value(x):
        return Interval(Fraction(x), Fraction(x))

    e = value("-4/5"), value("-27/25")
    r = value("1/5"), value("1/10")
    d = value("1/5"), value("1/5")
    assert scaled_gap(e, r, d, (-1, -1)) == 0
    assert scaled_gap(e, r, d, (1, -1)) > 0
    shifted = value("21/100"), value("21/100")
    assert scaled_gap(e, r, shifted, (-1, -1)) == Fraction(9, 1250)
    # E = -1 and G = -4/5 give r = 1/5. Moving either endpoint by
    # 1/10 tests the factor 1 + p at the nearer edge of the interval.
    target = Fraction(-1)
    assert energy_allowance(e[0], target, Interval(*map(Fraction, ("1/10", "3/10")))) == 0
    assert energy_allowance(e[0], target, value("3/10")) == Fraction(1, 17)
    assert energy_allowance(e[0], target, value("1/10")) == Fraction(1, 19)


def indirect(source, bounds):
    check_margins()
    rows = []
    for L, n, g in sorted(bounds):
        if g == 12:
            continue
        e, r, d = [], [], []
        for j in (g, g + 1):
            e.append(bounds[L, n, j])
            r.append(interval(source["ratio", L, n, j]))
            d.append(interval(source["d", L, n, j]))
        tests = [scaled_gap(e, r, d, s) for s in product((-1, 1), repeat=2)]
        rows.append(
            dict(
                L=L,
                n=n,
                U=-int(g),
                next_U=-int(g) - 1,
                scaled_gap_both_lower=float(tests[0]),
                scaled_gap_either_sign=float(min(tests)),
                possible_at_reading_precision=min(tests) == 0,
            )
        )
    assert len(rows) == 88
    write_rows(OUT / "2308_06700_ratio_slopes.csv", rows, lineterminator="\n")


def energy_allowance(base, e, r):
    """Least common energy allowance for a drawn ratio, in units of t per site.

    Both energies are negative. At fixed p = 1 ± r the equality G = p E
    requires the interval for G to meet the interval for p E. Widening
    both input energies by h closes a gap of (1 + p) h. On either side
    of the overlap the required h increases away from the contact point.
    """
    assert e < base.low <= base.high < 0 and 0 <= r.low <= r.high < 1

    def minimum(a, b):
        return max(
            Fraction(0),
            (base.low - a * e) / (1 + a),
            (b * e - base.high) / (1 + b),
        )

    gap = min(minimum(1 - r.high, 1 - r.low), minimum(1 + r.low, 1 + r.high))
    assert e + gap < 0
    return gap


def diagonalization(source, bounds, curve):
    """Use the ground energy in the sector of the quoted densities.

    The Gaussian state has this mean number. The diagonalization uses
    the exact number. Report the two energy constraints separately.
    """
    rows = []
    for item in curve:
        L, n, g = int(item["L"]), int(item["n"]), -Fraction(item["U"])
        assert L == 4 and n in (4, 8) and int(g) == g and 1 <= g <= 12
        assert Fraction(item["residual"]) < Fraction("1e-8")
        e = Fraction(item["ed_energy"])
        d = Fraction(item["ed_d"])
        ref = source["ratio", L, n, g]
        measured = source["d", L, n, g]
        r, occupation = interval(ref), interval(measured)
        base = bounds[L, n, g]
        assert e < base.low <= base.high < 0
        low, high = 1 - base.low / e, 1 - base.high / e
        allowance = energy_allowance(base, e, r)
        assert (allowance == 0) == (low <= r.high and high >= r.low)
        rows.append(
            dict(
                run=item["run"],
                L=L,
                n=n,
                U=-int(g),
                ed_energy=item["ed_energy"],
                ed_d=item["ed_d"],
                residual=item["residual"],
                gaussian_low=float(base.low),
                gaussian_high=float(base.high),
                error_with_ed=float((low + high) / 2),
                published_error=ref["published"],
                error_reading=ref["reading"],
                error_overlap=low <= r.high and high >= r.low,
                error_below_minimum=float(max(0, low - r.high)),
                error_above_minimum=float(max(0, r.low - high)),
                minimum_common_shift=float(allowance),
                published_d=measured["published"],
                d_reading=measured["reading"],
                d_overlap=occupation.low <= d <= occupation.high,
                d_difference=float(d - Fraction(measured["published"])),
            )
        )
    return rows


def main():
    source = published()
    bounds = minima()
    direct(source)
    indirect(source, bounds)
    exact = diagonalization(
        source, bounds, read_rows(OUT / "2308_06700_exact_curve.csv")
    )
    assert {(row["n"], row["U"]) for row in exact} == set(
        product((4, 8), range(-12, 0))
    )
    assert len(exact) == 24
    write_rows(OUT / "2308_06700_ed_comparison.csv", exact, lineterminator="\n")


if __name__ == "__main__":
    main()
