r"""Check the signed sum against itself and against the published calculations.

The script reads the saved tables only and prints the numbers quoted under
"Checks" and "Limits" in `README.md`. Both published calculations have $t''=0$,
so the fit is evaluated at $t''=0$ for these comparisons. The determinant Monte
Carlo of the paper has $U/t=11$ and $\Delta\tau=0.02$. With `--search` the script
ranks the orders of the fit instead.
"""

from functools import cache
from itertools import product

import numpy as np

from gaussianx import experiment as ex

import compare
from compare import ORDERS, PANELS, SIDES, Fit, number, side_of
from sample import HERE

DISTANCES = {"S7C": "C2 1,0", "S7D": "C2 1,1", "S7E": "C2 2,0"}
OTHER_ORDERS = (((5, 3), (2, 2), (3, 2), (3, 2)), ((5, 4), (2, 2), (3, 2), (3, 1)),
                ((6, 3), (2, 2), (3, 2), (3, 1)), ((4, 3), (2, 1), (2, 2), (2, 1)))
OTHER_THRESHOLDS = (5, 7, 14)
GRID = (((4, 3), (5, 3), (6, 3), (4, 4), (5, 4), (6, 4), (5, 5)), *(((1, 1), (2, 1), (3, 1), (1, 2), (2, 2), (3, 2)),) * 3)
"""Orders of the four polynomials in the search."""


class Options(ex.Config):
    """Print the checks. With `search`, rank all orders of the fit in `GRID` with `workers` processes instead."""

    search: bool = False
    workers: int = 1


def fits_of(points, name, density=None, **options):
    """The fit of one quantity on either side of half filling."""
    return {s: Fit(rows, name.format(s), density and density.format(s), **options) for s, rows in points.items()}


def stationary(label, halves):
    print(f"Halves of the chains, {label}: mean squared difference {np.mean(halves):.2f}, largest {np.max(halves):.1f}, {len(halves)} points")


def spin_parts(label, rows):
    """Longitudinal minus transverse part of the spin correlations."""
    names = [k.removesuffix(" transverse") for k in rows[0] if k.endswith(" transverse")]
    change = np.array([[r[f"{k} longitudinal"] - r[f"{k} transverse"] for k in names] for r in rows])
    error = np.array([[np.hypot(r[f"{k} longitudinal error"], r[f"{k} transverse error"]) for k in names] for r in rows])
    weight = error[:, 0] ** -2
    print(f"Spin components, {label}: chi-square {np.mean((change / error) ** 2):.2f} per value, {change.size} values, "
          f"largest {abs(change / error).max():.1f} errors, nearest neighbours {weight @ change[:, 0] / weight.sum():+.4f}({weight.sum() ** -0.5:.4f})")


def left_out(rows, points):
    """The points at half filling that do not enter the fits, against fits to the longitudinal part of all other points."""
    where = np.array([(0.0, r["T"], *compare.systematics(r)) for r in rows], float).T
    for name in DISTANCES.values():
        chi2 = {}
        for part in ("longitudinal", "transverse"):
            value, error = (np.array([r[f"{name} {part}{suffix}"] for r in rows]) for suffix in ("", " error"))
            fits = fits_of(points, f"{name} longitudinal").values()
            chi2[part] = np.mean([(value - v) ** 2 / (error**2 + e**2) for v, e in (fit(*where) for fit in fits)])
        print(f"Left out, {name}: chi-square per value against the fits", ", ".join(f"{part} {x:.2f}" for part, x in chi2.items()))


def moved_interaction(rows, fits, name):
    """Changes of one quantity at T/t = 1/3 for U/t = 10.8 and 11.6, with the doping and the change of U."""
    def change(r):
        side = side_of(r["doping"])
        return r["doping"], r["u"] - 11.2, r[name.format(side)] - fits[side](r["doping"], r["T"], 1.0, 0.0, 0.0)[0]

    return np.array(sorted(change(r) for r in rows if r["u"] != 11.2)).T


def monte_carlo(points, rows):
    """Fit minus the determinant Monte Carlo of the paper. The deviations in units of the error are corrected for U/t = 11 and the time step."""
    data, every = ex.read_rows(HERE / "monte_carlo.csv", types={"panel": str}, default=float), []
    for panel, name in DISTANCES.items():
        fits = fits_of(points, name)
        here = [r for r in data if r["panel"] == panel]
        published, spread = (np.array([r[k] for r in here]) for k in ("value", "value_err"))
        at_zero, at_step = (np.transpose([fits[side_of(r["doping"])](r["doping"], r["T"], step, 1.0, 0.0) for r in here]) for step in (0.0, 0.16))
        doping, moved, shift = moved_interaction(rows, fits, name)
        expected = 0.2 * np.interp([r["doping"] for r in here], doping, shift / moved)
        change, pulls = at_zero[0] - published, (at_step[0] - expected - published) / np.hypot(at_step[1], spread)
        every.extend(pulls)
        print(f"Published Monte Carlo, {name}: {len(change)} points, mean {change.mean():+.4f} with {expected.mean():+.4f} expected from U")
        print("    at half filling:", ", ".join(f"T/t = {r['T']} {c:+.4f} ({p:+.1f} errors)" for r, c, p in zip(here, change, pulls) if abs(r["doping"]) < 0.001))
        rest = [abs(c) for r, c in zip(here, change) if r["T"] > 0.21]
        print(f"    largest difference above T/t = 0.2: {max(rest):.4f}")
    print(f"Published Monte Carlo: chi-square {np.mean(np.square(every)):.2f} per value, {len(every)} values")


def cylinder(points, published):
    """Fit minus the published cylinder at its own settings."""
    for panel, (title, name, density, _) in PANELS.items():
        fits, out = fits_of(points, name, density), []
        for side, sign in SIDES.items():
            x = sign * np.linspace(0.03, 0.16, 14)
            line = sorted((r["doping"], r["value"]) for r in published if (r["panel"], r["curve"]) == (panel, f"line {side}s"))
            change = fits[side](x, 0.25, 0.0, 1.0, 0.0)[0] - np.interp(x, *np.transpose(line))
            out.append(f"{side}s mean {change.mean():+.4f}, largest {abs(change).max():.4f}")
        print(f"Published cylinder, {panel} {title}:", "; ".join(out))


def strong_doping(rows, published):
    """Nearest neighbours around many doublons: 6 x 6 samples at two time steps, without a fit, against the cylinder."""
    curves = {T: sorted((r["doping"], r["value"]) for r in published if (r["panel"], r["T"]) == ("S7A", T)) for T in (0.25, 0.3, 0.35, 0.5)}
    samples = {(r["T"], r["mu"], r["dt"]): r for r in rows if (r["size"], r["second"], r["u"]) == (6, 0, 11.2)}
    for (T, mu, dt), fine in samples.items():
        coarse = samples.get((T, mu, 2 * dt))
        if coarse is None or not 0.25 < fine["doping"] < 0.31 or min(abs(T - known) for known in curves) > 0.02:
            continue
        value, doping = ((4 * fine[k] - coarse[k]) / 3 for k in ("C2 1,0", "doping"))
        error = np.hypot(4 * fine["C2 1,0 error"], coarse["C2 1,0 error"]) / 3
        reference = np.interp(T, list(curves), [np.interp(doping, *np.transpose(c)) for c in curves.values()])
        print(f"Strong doping, T {T:.3f}, doping {doping:.3f}: samples {value:.4f}({error:.4f}), cylinder {reference:.4f}")


def sizes(points, rows, table):
    """Largest changes from 6 x 6 to 8 x 8 at the settings of the experiment, and from the calibration error of U at T/t = 1/3."""
    for panel, (title, name, density, _) in PANELS.items():
        fits = fits_of(points, name, density)
        lattice = [fits[side_of(d)](d, T)[0] - fits[side_of(d)](d, T, 0.0, 0.0)[0] for d, T, *_ in table[panel]]
        interaction = moved_interaction(rows, fits, name)[2]
        print(f"Largest changes, {panel} {title}: larger lattice {np.abs(lattice).max():.4f}, interaction 10.8 and 11.6 {np.abs(interaction).max():.4f}")


def akaike(points, orders):
    """Chi-square plus twice the number of parameters, summed over all quantities."""
    fits = [fit for _, name, density, _ in PANELS.values() for fit in fits_of(points, name, density, orders=orders).values()]
    return sum(f.chi2 * (f.points - f.parameters) + 2 * f.parameters for f in fits)


def neighbours(orders):
    """Orders that differ by one in one power of one polynomial."""
    for k, pair in enumerate(orders):
        for axis in range(2):
            for step in (-1, 1):
                changed = tuple(n + step * (a == axis) for a, n in enumerate(pair))
                yield *orders[:k], changed, *orders[k + 1:]


@cache
def points_of_fits():
    return compare.read_points(HERE)


def score(orders):
    return akaike(points_of_fits(), orders)


def search(workers):
    """Rank the choices of the orders."""
    grid = list(product(*GRID))
    ranked = sorted(zip(ex.process_map(score, grid, workers=workers), grid))
    print(f"Akaike criterion of {len(grid)} choices, lowest first:", *(f"{value:.1f} for {orders}" for value, orders in ranked[:4]), sep="\n    ")


def choices(points, table):
    """Changes of the temperatures and of the predictions, in units of the experimental error, for other fits."""
    ours, others = akaike(points, ORDERS), {o: akaike(points, o) for o in neighbours(ORDERS)}
    best = min(others, key=others.get)
    print(f"Akaike criterion {ours:.0f}, lowest of {len(others)} neighbouring choices {others[best]:.0f} for {best}")
    variants = [(f"orders {o}", points, o) for o in OTHER_ORDERS]
    variants += [(f"threshold {n}", compare.read_points(HERE, resolved=n), ORDERS) for n in OTHER_THRESHOLDS]
    variants += [(f"all points at half filling and orders {o}", compare.read_points(HERE, relaxed=0.0), o) for o in (ORDERS, OTHER_ORDERS[1])]
    for label, data, orders in variants:
        fits = fits_of(data, "C2 1,0", orders=orders)
        moved = max(abs(compare.temperature_of(fits[side_of(d)], d, value, error)[0] - T) for d, T, error, value in table["2A"])
        medians, largest = [], []
        for panel, (_, name, density, _) in list(PANELS.items())[1:]:
            old, new = fits_of(points, name, density), fits_of(data, name, density, orders=orders)
            change = [(abs(new[side_of(d)](d, T)[0] - old[side_of(d)](d, T)[0]) / error, panel, d) for d, T, error, _ in table[panel]]
            medians.append(np.median([c[0] for c in change]))
            largest.append(max(change))
        size, where, doping = max(largest)
        print(f"Fit with {label}: temperatures move by up to {moved:.4f}, predictions by a median of up to {max(medians):.2f} "
              f"and at most {size:.2f} errors, in {where} at {doping:+.3f}")


def bins(points, table):
    """Changes of the predictions, in units of the experimental error, with the mean temperature of the settings within 0.02 of a bin."""
    change = []
    for panel, (_, name, density, _) in PANELS.items():
        for d, T, error, _ in table[panel] if density else ():
            fit = Fit(points[side_of(d)], name.format(side_of(d)), density.format(side_of(d)))
            near = np.mean([s[1] for s in table["2A"] if abs(s[0] - d) <= 0.02 and s[0] * d > 0])
            change.append((abs(fit(d, near)[0] - fit(d, T)[0]) / error, panel, d))
    size, where, doping = max(change)
    print(f"Mean temperature of the settings near a bin: median change {np.median([c[0] for c in change]):.2f}, largest {size:.2f} errors in {where} at {doping:+.3f}")


def colder(points, rows):
    """Chi-square per point for holes when all temperatures are lower by a quarter, for the chosen and for the other orders."""
    for panel in ("2B", "3E", "4D"):
        _, name, density, _ = PANELS[panel]
        here, out = [r for r in rows if r["observable"].startswith(panel)], []
        for orders in (ORDERS, *OTHER_ORDERS):
            scan = compare.temperature_scan(panel, fits_of(points, name, density, orders=orders), here)
            chi2 = {r["factor"]: r["chi2"] for r in scan if r["side"] == "hole"}
            out.append(f"{chi2[1.0]:.1f} to {chi2[0.75]:.1f}")
        print(f"Temperatures lower by a quarter, {panel} for holes: chi-square per point from", ", ".join(out))


def main(options: Options):
    if options.search:
        return search(options.workers)
    rows = compare.all_points(HERE)
    points = points_of_fits()
    published = ex.read_rows(HERE / "tensor_network.csv", types={"panel": str, "curve": str}, default=number)
    types = dict.fromkeys(("doping", "T", "value", "err_lo", "fixed_number"), number)
    settings = [r for r in ex.read_rows(HERE / "comparison.csv", types=types) if r["theory"] == "signed"]
    table = {p: [(r["doping"], r["T"], r["err_lo"], r["value"]) for r in settings if r["observable"].startswith(p)] for p in PANELS}

    used = [r for r in rows if r["u"] == 11.2 and r["sign"] > compare.RESOLVED * r["sign error"]]
    cold = [r for r in used if r["mu"] == 0 and r["T"] < compare.RELAXED]
    stationary("away from half filling", [r["halves"] for r in used if r["mu"]])
    stationary("half filling", [r["halves"] for r in used if not r["mu"]])
    stationary("unsigned mixture", [r["halves"] for r in ex.read_rows(HERE / "unsigned.csv", default=float)])
    spin_parts("points of the fits", [r for r in used if r["mu"] or r["T"] > compare.RELAXED])
    spin_parts("points left out", cold)
    left_out(cold, points)
    monte_carlo(points, rows)
    cylinder(points, published)
    strong_doping(rows, published)
    sizes(points, rows, table)
    choices(points, table)
    bins(points, table)
    colder(points, settings)


if __name__ == "__main__":
    ex.run_cli(Options, main)
