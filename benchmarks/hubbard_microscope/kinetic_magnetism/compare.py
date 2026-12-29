r"""Compare the thermal t-t' Hubbard model with arXiv:2612.33146 at the temperature of the experiment.

On either side of half filling every correlation function $O$ is a smooth
function of doping $\delta$ and temperature. One weighted least-squares fit per
side combines all lattices, time steps and both values of $t''$,
$$nO=p_0+\Delta\tau^2p_1+[L=8]\,p_2+[t''\ne0]\,p_3,$$
with polynomials $p_k(\delta,T)$. Here $n$ is the density of the dopants or
dopant pairs next to which $O$ is measured, and $n=1$ without a dopant. The
fit is evaluated on the 8 x 8 torus at $t''/t=-0.027$ and $\Delta\tau=0$.
The nearest-neighbour correlation of the experiment fixes the temperature of
every setting. All other values are predictions. A smooth curve through these
temperatures applies to the doping bins of Figs. 3 and 4, which contain
snapshots from several settings. The unsigned mixture is sampled along this
curve and interpolated in doping.
"""

from pathlib import Path
import warnings

import numpy as np
from scipy.interpolate import PchipInterpolator

from gaussianx import experiment as ex

from sample import HERE

TASK = "qiu-dopants"
ORDERS = ((5, 3), (2, 2), (3, 2), (3, 1))
"""Highest powers of doping and temperature in the four polynomials. Of the 1512 choices in `checks.py --search` they
have the lowest sum over all quantities of the chi-square plus twice the number of parameters."""
SIDES = {"hole": -1, "doublon": 1}
PANELS = {
    "2A": ("Nearest neighbours", "C2 1,0", None, None),
    "2B": ("Diagonal neighbours", "C2 1,1", None, None),
    "2C": ("Distance two", "C2 2,0", None, None),
    "3C": ("Square bond", "{} C3 square", "{}s", "C2 1,0"),
    "3D": ("Diamond bond", "{} C3 diamond", "{}s", "C2 1,1"),
    "3E": ("Across a dopant", "{} across", "{}s", None),
    "3F": ("Split over alternating", "{} E split", "{}s", None),
    "4C": ("Opposite an axial pair", "{} C4 axial", "{} axial pairs", "C2 1,0"),
    "4D": ("Across a diagonal pair", "{} C4 diagonal", "{} diagonal pairs", "C2 1,1"),
}
"""Title, quantity, density of the dopants, and the spin correlation that is subtracted."""
FACTORS = (0.7, 0.75, 0.8, 0.9, 1.0, 1.1, 1.2, 1.25, 1.3)
"""Common factors of all temperatures, to see which temperature each panel would prefer."""
RESOLVED = 10
"""Smallest mean sign that enters the fits, in standard errors. Below it the ratio of two averages is not reliable."""
RELAXED = 0.23
"""Lowest temperature of the points at half filling in the fits. The chains relax slowly there, and below this temperature
the two spin components differ."""
SITES = 125
"""Lattice sites in the analysis region, from the published numbers of dopants and snapshots."""
RECOMBINED = 0.3
"""Fraction of the virtual pairs that recombine before the image, as estimated in the paper."""
FIDELITY = 0.01
"""Assumed error of the published detection fidelity 0.98. With 0.99 the doping axis of the paper would move by 0.01."""
CORRECTIONS = ("numerical_err", "temperature_err", "fixed_number", "recombination", "fidelity", "lattice_shift", "second_shift")
"""Extra columns of the signed sum: parts of the error and sizes of corrections. Empty cells are not estimated."""


class Options(ex.Config):
    """Fit the points, infer the temperatures and write the predictions."""

    folder: Path = HERE
    output: Path = HERE


def number(text):
    """A table cell as a float, with nan for an empty one."""
    return float(text or "nan")


def side_of(doping):
    return "doublon" if doping > 0 else "hole"


def all_points(folder):
    """All points of `reduce.py`, with their temperature."""
    rows = [r | {"T": 1 / r["beta"]} for r in ex.read_rows(folder / "points.csv", default=float)]
    if rows and "min sign significance" not in rows[0]:
        warnings.warn("Legacy pooled-twist points.csv: comparison is historical; re-reduce raw chains before interpreting results.", RuntimeWarning, stacklevel=2)
    return rows


def sign_resolved(row, threshold=RESOLVED):
    """Every independently normalized boundary twist must resolve its own sign."""
    if "min sign significance" in row:
        return row["min sign significance"] > threshold
    return row["sign"] > threshold * row["sign error"]


def systematics(r):
    """Arguments of `Fit` after doping and temperature: the squared time step, and whether the point has 8 x 8 sites and t''."""
    return (r["dt"] / 0.05) ** 2, r["size"] == 8, r["second"] != 0


def monomials(doping, temperature, orders):
    x, y = doping / 0.3, (temperature - 0.3) / 0.1
    return np.stack([x**i * y**j for i in range(orders[0] + 1) for j in range(orders[1] + 1)], axis=-1)


class LeastSquares:
    """Weighted linear fit. A call returns values and standard errors, which include a chi-square above one."""

    def solve(self, value, error, *where):
        A, y = self.design(*where) / error[:, None], value / error
        self.coefficients, *_ = np.linalg.lstsq(A, y, rcond=None)
        residual = y - A @ self.coefficients
        self.points, self.parameters = len(y), np.linalg.matrix_rank(A)
        self.chi2 = float(residual @ residual / (self.points - self.parameters))
        self.covariance = np.linalg.pinv(A.T @ A, hermitian=True) * max(1.0, self.chi2)

    def __call__(self, *where):
        x = self.design(*where)
        return x @ self.coefficients, np.sqrt(np.einsum("...i,ij,...j->...", x, self.covariance, x))


class Curve(LeastSquares):
    """Temperature as a function of doping, a cubic polynomial on either side of half filling with one value there."""

    def __init__(self, settings):
        doping, T, error = np.array(settings).T
        self.solve(T, error, doping)

    def design(self, doping):
        sides = [np.where(np.multiply(doping, s) > 0, doping, 0.0) / 0.3 for s in SIDES.values()]
        return np.stack([np.ones_like(sides[0]), *(x**k for x in sides for k in (1, 2, 3))], axis=-1)


class Fit(LeastSquares):
    """One quantity on one side of half filling, called with doping and temperature."""

    def __init__(self, rows, name, density=None, *, orders=ORDERS, error=None):
        value = np.array([r[name] for r in rows])
        error = np.array([r[f"{name} error"] if error is None else error for r in rows])
        good = np.isfinite(value) & np.isfinite(error) & (error > 0)
        self.orders = orders
        self.density = Fit(rows, density, orders=orders) if density else None
        where = (np.array(c, float)[good] for c in zip(*((r["doping"], r["T"], *systematics(r)) for r in rows)))
        self.solve(value[good], error[good], *where)

    def design(self, doping, temperature, step=0.0, large=1.0, second=1.0):
        doping, temperature, *scales = np.broadcast_arrays(doping, temperature, 1.0, step, large, second)
        x = np.concatenate([s[..., None] * monomials(doping, temperature, o) for s, o in zip(scales, self.orders)], axis=-1)
        return x / self.density(doping, temperature, step, large, second)[0][..., None] if self.density else x

    def slope(self, doping, temperature, *, axis, step=0.005):
        """Derivative with respect to doping (axis 0) or temperature (axis 1)."""
        d, T = np.eye(2)[axis] * step
        return (self(doping + d, temperature + T)[0] - self(doping - d, temperature - T)[0]) / (2 * step)


def interpolate(rows, name, doping):
    """Value and standard error of the unsigned mixture between its particle numbers."""
    x, y, error = np.array(sorted((r["doping"], r[name], r[f"{name} error"]) for r in rows if np.isfinite(r[name]))).T
    return float(PchipInterpolator(x, y)(doping)), np.interp(doping, x, error)


def split(rows, key):
    """Rows on the two sides of half filling, which belongs to both."""
    return {side: [r for r in rows if r[key] * sign >= 0] for side, sign in SIDES.items()}


def read_points(folder, *, resolved=RESOLVED, relaxed=RELAXED):
    """The points of `reduce.py` that enter the fits, on either side of half filling."""
    return split([r for r in all_points(folder) if (r["u"], r["diagonal"]) == (11.2, 0.14) and sign_resolved(r, resolved)
                  and (r["mu"] or r["T"] > relaxed)], "mu")


def temperature_of(fit, doping, value, error, *, second=1.0):
    """Highest sampled temperature at which the fitted correlation equals the measured one, with its error."""
    grid = np.linspace(0.5, 0.2, 1201)
    curve, spread = fit(doping, grid, 0.0, 1.0, second)
    if not curve[0] > value > curve.min():
        raise ValueError(f"No sampled temperature gives the measured correlation at doping {doping}.")
    k = np.argmax(curve <= value)
    return grid[k], np.hypot(error, spread[k]) / abs(np.gradient(curve, grid)[k])


def temperature_scan(panel, fits, rows):
    """Chi-square per point of one panel when all temperatures change by a common factor within the sampled range."""
    for side, sign in SIDES.items():
        here = [r for r in rows if r["doping"] * sign > 0]
        d, T, value, error, fixed = (np.array([r[k] for r in here]) for k in ("doping", "T", "value", "err_lo", "fixed_number"))
        for factor in FACTORS:
            prediction, spread = fits[side](d, np.clip(factor * T, 0.2, 0.5))
            chi2 = np.mean((prediction + fixed - value) ** 2 / (error**2 + spread**2))
            yield {"panel": panel, "side": side, "factor": factor, "chi2": float(chi2)}


def asymmetry(rows):
    """Hole minus doublon for the doping bins of Figs. 3 and 4, paired by their distance from half filling."""
    out = []
    for observable in dict.fromkeys(r["observable"] for r in rows if r["observable"][0] in "34"):
        here = sorted((r for r in rows if (r["observable"], r["theory"]) == (observable, "signed")), key=lambda r: abs(r["doping"]))
        for hole, doublon in zip(*([r for r in here if r["doping"] * sign > 0] for sign in SIDES.values())):
            out.append({"observable": observable, "hole_doping": hole["doping"], "doublon_doping": doublon["doping"],
                        **{k: hole[k] - doublon[k] for k in ("value", "prediction", "cylinder")},
                        "value_err": np.hypot(hole["err_lo"], doublon["err_lo"]), "prediction_err": np.hypot(hole["mc_se"], doublon["mc_se"])})
    return out


def main(options: Options):
    exact, positive = read_points(options.folder), split(ex.read_rows(options.folder / "unsigned.csv", default=float), "doping")
    measured = ex.read_rows(options.folder / "measured.csv", types={"panel": str}, default=number)
    published = ex.read_rows(options.folder / "tensor_network.csv", types={"panel": str, "curve": str}, default=number)
    bare = {s: {k: Fit(rows, k) for k in ("C2 1,0", "C2 1,1", "C2 2,0", "holes", "doublons")} for s, rows in exact.items()}
    potential = {s: Fit([r for r in rows if r["mu"]], "mu", error=0.01) for s, rows in exact.items()}

    settings, table = [], []
    for r in sorted((r for r in measured if r["panel"] == "2A"), key=lambda r: r["doping"]):
        d, point = r["doping"], (r["doping"], r["value"], r["value_err"])
        fit = bare[side_of(d)]["C2 1,0"]
        settings.append((d, *temperature_of(fit, *point)))
        authors = min((abs(p["doping"] - d), p["value"]) for p in measured if p["panel"] == "S7B")[1]
        row = (*settings[-1], temperature_of(fit, *point, second=0.0)[0], authors)
        table.append(dict(zip(("doping", "T", "T_err", "T_without_second", "published"), (f"{x:.4f}" for x in row))))
    ex.write_rows(options.output / "temperatures.csv", table)
    curve = Curve(settings)
    away = max(abs(r["T"] - curve(r["doping"])[0]) for rows in positive.values() for r in rows)
    scatter = np.array([T - curve(d)[0] for d, T, _ in settings])
    print(f"Curve of the temperatures: chi-square per degree of freedom {curve.chi2:.2f}, scatter {np.sqrt(np.mean(scatter**2)):.4f} rms, "
          f"largest {abs(scatter).max():.4f}. The unsigned mixture is within {away:.4f} of it.")

    out, scan = [], []
    for panel, (title, name, density, background) in PANELS.items():
        fits = {s: Fit(rows, name.format(s), density and density.format(s)) for s, rows in exact.items()}
        for k, r in enumerate(r for r in measured if r["panel"] == panel):
            d, value, error = r["doping"], r["value"], r["value_err"]
            side, other = ("doublon", "hole") if d > 0 else ("hole", "doublon")
            fit, smooth = fits[side], curve(d)
            T, dT = smooth if density else min((abs(s[0] - d), s[1:]) for s in settings)[1]
            slope = abs(fit.slope(d, T, axis=1))
            line = sorted((p["doping"], p["value"]) for p in published if p["panel"] == panel and p["curve"] == f"line {side}s")
            row = {"task": TASK, "theory": "", "id": f"qiu26-{panel}-{k:02d}", "observable": f"{panel} · {title}",
                   "value": value, "err_lo": error, "err_hi": error, "prediction": None, "residual": None, "mc_se": None,
                   "finding": "no_prediction", "reason": "temperature_calibration", "doping": d, "T": T, "T_err": dT,
                   "cylinder": np.interp(d, *zip(*line)), **dict.fromkeys(CORRECTIONS)}

            def judged(theory, prediction, uncertainty, **extra):
                conclusive = uncertainty <= error
                residual, finding = ex.compare_intervals(prediction, value, error, eligible=conclusive)
                return row | {"theory": theory, "prediction": prediction, "residual": float(residual), "mc_se": uncertainty,
                              "finding": str(finding), "reason": "" if conclusive else "prediction_uncertain", **extra}

            guess, spread = interpolate(positive[side], name.format(side), d)
            out.append(judged("unsigned", guess, np.hypot(spread, slope * smooth[1]), T=smooth[0], T_err=smooth[1]))
            if panel == "2A":
                out.append(row | {"theory": "signed"})
                continue
            here, numerical = fit(d, T)
            fixed, recombined, excess = 0.0, None, None
            dopants, virtual = (bare[side][f"{s}s"](d, T)[0] for s in (side, other))
            if background:
                # The published estimator subtracts the background at a fixed number of dopants in the region.
                fluctuations = T / potential[side].slope(d, T, axis=0)
                change = SIDES[side] * bare[side][background].slope(d, T, axis=0)
                fixed = -(2 if "pairs" in density else 1) * fluctuations * change / (SITES * dopants)
            if density == "{}s":
                # Virtual dopants have the surroundings of half filling, and lost atoms those of any site.
                lost = RECOMBINED * virtual
                recombined = lost * (here - fit(0.0, T)[0]) / (dopants - lost)
                if side == "hole":
                    typical = {"3E": bare[side]["C2 2,0"](d, T)[0], "3F": 1.0}.get(panel, 0.0)
                    excess = FIDELITY * (1 - dopants - virtual) / dopants * (here - typical)
            corrections = (numerical, slope * dT, fixed, recombined, excess,
                           here - fit(d, T, 0.0, 0.0)[0], here - fit(d, T, 0.0, 1.0, 0.0)[0])
            out.append(judged("signed", here + fixed, np.hypot(numerical, slope * dT), **dict(zip(CORRECTIONS, corrections))))
        by_theory = {t: [r for r in out if r["observable"].startswith(panel) and r["theory"] == t] for t in ("signed", "unsigned")}
        if panel == "2A":
            by_theory.pop("signed")
        else:
            scan += temperature_scan(panel, fits, by_theory["signed"])
        for theory, rows in by_theory.items():
            counts = " ".join(f"{sum(r['finding'] == f for r in rows)} {f}" for f in ("within", "outside", "inconclusive"))
            print(panel, theory, counts, f"mean absolute error {np.mean([abs(r['residual']) for r in rows]):.4f}")
        print(panel, f"cylinder at T/t = 0.25, mean absolute error {np.mean([abs(r['cylinder'] - r['value']) for r in rows]):.4f},",
              "chi-square per degree of freedom of the fits", *(f"{s} {f.chi2:.2f}" for s, f in fits.items()))
    for name, rows in (("comparison", out), ("asymmetry", asymmetry(out)), ("temperature_scan", scan)):
        ex.write_rows(options.output / f"{name}.csv", [{k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()} for row in rows])


if __name__ == "__main__":
    ex.run_cli(Options, main)
