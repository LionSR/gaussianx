r"""Bounds on the number of Gibbs updates in arXiv:1005.5284v2.

Use only published ordinate intervals to test consecutive temperatures.
No converged solution and no simulated trajectory enter these bounds.
The coupling enters in units of t and beta in inverse hopping units.
"""

from fractions import Fraction
from pathlib import Path

from flint import arb, ctx

from gaussianx.experiment import read_rows, write_rows

if __package__:
    from .spin_bounds import ball, hi, lo, lower, upper
else:
    from spin_bounds import ball, hi, lo, lower, upper


OUT = Path(__file__).parent


def interval(r):
    y = Fraction(r["published"])
    # Both the measured centre and its half-width are printed to eight places.
    error = Fraction(r["dy"]) + Fraction("1e-8")
    return y - error, y + error


def sqrt_lower(x):
    return lo(ball(x).sqrt()) if x > 0 else Fraction(0)


def sqrt_upper(x):
    if x < 0:
        raise ArithmeticError("A squared order parameter cannot be negative.")
    return hi(ball(x).sqrt()) if x else Fraction(0)


def frequencies():
    # The 100 momenta have 6 distinct one-dimensional cosines.
    e = [-2 * (arb(i) / 5).cos_pi() for i in range(6)]
    w = [1, 2, 2, 2, 2, 1]
    return [
        ((x + y) ** 2, w[i] * w[j]) for i, x in enumerate(e) for j, y in enumerate(e)
    ]


def update(levels, u, beta, m):
    """Enclose one update of the staggered magnetization at a fixed input."""
    if not m:
        return arb(0)
    b = u * ball(m) / 2
    roots = [((x + b * b).sqrt(), count) for x, count in levels]
    return b * sum(count * (beta * e / 2).tanh() / e for e, count in roots) / 100


def iteration_bounds(a, b, c, d, fc, fa):
    """Bound the iteration count at one temperature from the endpoint ratios."""
    result = dict(count_lower="0", count_upper="")
    if c > b:
        if not fc < ball(c):
            raise ArithmeticError("The descent from the lower endpoint is unresolved.")
        ratio = (ball(b) / ball(c)).log() / (fc / ball(c)).log()
        result["count_lower"] = lower(lo(ratio))
    if a > 0 and fa < ball(a):
        if a > d:
            raise ArithmeticError("No descent can account for the observed increase.")
        ratio = (ball(a) / ball(d)).log() / (fa / ball(a)).log()
        result["count_upper"] = upper(hi(ratio))
    return result


def hot_side(u, bounds):
    """Test a fixed count on every mesh point from j-1 down to k.

    tanh(x) <= x gives F_beta(m) <= (u beta / 4) m. Skip starting
    values with no measured lower endpoint on the warmer side.
    """
    for k, (a, _) in sorted(bounds.items()):
        if a <= 0:
            continue
        factor = Fraction(1)
        for j in range(k + 1, min(400, (3999 // u) + 1) + 1):
            factor *= Fraction(u * (j - 1), 4000)
            if j not in bounds:
                continue
            d = bounds[j][1]
            if d * factor < a:
                raise ArithmeticError("Even a single update at each point is too many.")
            yield dict(
                u=u,
                beta=k / 1000,
                initial_beta=j / 1000,
                initial_high=upper(d),
                final_low=lower(a),
                factor_high=upper(factor),
                twice_high=upper(d * factor**2),
                excludes_two_or_more=d * factor**2 < a,
            )


def tests(levels, u, beta, current, previous):
    """Necessary conditions using the endpoint values of an increasing map."""
    a, b = current
    c, d = previous
    if not (0 <= a <= b <= 1 and 0 <= c <= d <= 1):
        raise ArithmeticError("Inconsistent moment intervals.")
    fa = update(levels, u, beta, a)
    fc = update(levels, u, beta, c)
    fixed_gap = a - hi(fa)
    one_low = lo(fc)
    one_high = hi(update(levels, u, beta, d))
    two_high = hi(update(levels, u, beta, one_high))
    return dict(
        **iteration_bounds(a, b, c, d, fc, fa),
        excludes_one=one_low > b or one_high < a,
        moment_low=lower(a),
        moment_high=upper(b),
        start_low=lower(c),
        start_high=upper(d),
        one_low=lower(one_low),
        one_high=upper(one_high),
        two_high=upper(two_high),
        fixed_gap_lower=lower(fixed_gap),
        excludes_fixed_point=fixed_gap > 0,
        requires_change=c > b,
        requires_one=c > b
        and one_high < d
        and two_high < a
        and one_low <= b
        and one_high >= a,
    )


def surface(folder, levels):
    moments = {}
    projected = {}
    z_min, z_max = Fraction(0), Fraction(1)
    data = {}
    for r in read_rows(folder / "published_1005_5284_fig13.csv"):
        key = 100 * Fraction(r["beta"])
        assert key.denominator == 1
        data[int(key), int(r["d"])] = interval(r)
    assert len(data) == 1000
    for k in range(1, 101):
        a, b = data[k, 1]
        low, high = sqrt_lower(1 - 4 * b), min(Fraction(1), sqrt_upper(1 - 4 * a))
        moments[k] = low, high
        even = [data[k, d] for d in (2, 4, 6, 8, 10)]
        x = max(Fraction(0), 2 * sqrt_lower(max(t[0] for t in even)) - 1)
        y = 2 * sqrt_upper(min(t[1] for t in even)) - 1
        projected[k] = x, y
        z_min = max(z_min, x / high)
        if low:
            z_max = min(z_max, y / low)
    if not 0 < z_min < z_max <= 1:
        raise ArithmeticError("No common positive projection.")
    joint = {
        k: (max(a, projected[k][0] / z_max), min(b, projected[k][1] / z_min))
        for k, (a, b) in moments.items()
    }
    out = []
    for k in range(1, 101):
        for source, bounds in [("local", moments), ("common axis", joint)]:
            # The first measured temperature puts no constraint on the state
            # used to initialize the scan at beta=1.
            previous = bounds.get(k + 1, (Fraction(0), Fraction(1)))
            d = tests(levels, 10, arb(k) / 100, bounds[k], previous)
            out.append(
                dict(
                    beta=k / 100,
                    source=source,
                    literal_distance_excluded=data[k, 10][0] > Fraction(1, 4),
                    mz_low=lower(projected[k][0]),
                    mz_high=upper(projected[k][1]),
                    common_z_low=lower(z_min),
                    common_z_high=upper(z_max),
                    **d,
                )
            )
    write_rows(folder / "1005_5284_fig13_updates.csv", out, lineterminator="\n")


def order_parameters(folder, levels):
    """Combine the two independent paths in Fig. 14 on their common grid."""
    readings = {}
    for r in read_rows(folder / "published_1005_5284_fig14_vertices.csv"):
        key = 1000 * Fraction(r["beta"])
        assert key.denominator == 1
        readings[int(r["u"]), int(key), r["quantity"]] = interval(r)
    if len(readings) != 1347:
        raise ArithmeticError("Unexpected number of Fig. 14 vertices.")
    out = []
    warm = []
    for u in (25, 50, 75, 100):
        z_min, z_max = Fraction(0), Fraction(1)
        moments = {}
        projected = {}
        for k in range(1, 401):
            if (u, k, "O_M") in readings:
                a, b = readings[u, k, "O_M"]
                moments[k] = (
                    sqrt_lower(1 - 2 * b),
                    min(Fraction(1), sqrt_upper(1 - 2 * a)),
                )
            if (u, k, "A") in readings:
                a, b = readings[u, k, "A"]
                projected[k] = (
                    max(Fraction(), 2 * sqrt_lower(a) - 1),
                    2 * sqrt_upper(b) - 1,
                )
            if k in moments and k in projected:
                low, high = moments[k]
                x, y = projected[k]
                z_min = max(z_min, x / high)
                if low:
                    z_max = min(z_max, y / low)
        if not 0 < z_min < z_max <= 1:
            raise ArithmeticError("The spin data have no common projection.")
        joint = {}
        for k in sorted(moments.keys() | projected.keys()):
            x, y = projected.get(k, (Fraction(), Fraction(1)))
            low, high = moments.get(k, (Fraction(), Fraction(1)))
            joint[k] = max(low, x / z_max), min(high, y / z_min)
        warm.extend(hot_side(u, joint))
        for k, bounds in joint.items():
            previous = joint.get(k + 1, (Fraction(0), Fraction(1)))
            d = tests(levels, u, arb(k) / 1000, bounds, previous)
            out.append(
                dict(
                    u=u,
                    beta=k / 1000,
                    has_A=k in projected,
                    has_O=k in moments,
                    consecutive=k + 1 in joint,
                    common_z_low=lower(z_min),
                    common_z_high=upper(z_max),
                    **d,
                )
            )
    write_rows(folder / "1005_5284_fig14_updates.csv", out, lineterminator="\n")
    write_rows(folder / "1005_5284_fig14_counts.csv", warm, lineterminator="\n")


def main(folder=OUT):
    with ctx.workprec(192):
        levels = frequencies()
        surface(folder, levels)
        order_parameters(folder, levels)


if __name__ == "__main__":
    main()
