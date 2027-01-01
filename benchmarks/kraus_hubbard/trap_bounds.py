r"""Rigorous Gaussian minima for the three nonzero traps in Figs. 15, 17 and 18.

Use the zero-temperature fields to propose a small ball. The interval
calculation treats every potential as a specified decimal, including
the ones selected by imposing unit central density in floating point.
"""

from __future__ import annotations

from decimal import ROUND_CEILING, Decimal, localcontext
from functools import partial
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr

from gaussianx.experiment import (
    Config,
    Run,
    read_arrays,
    read_rows,
    records,
    run_cli,
    sweep,
    write_arrays,
    write_rows,
)
from gaussianx.lattice import rectangular_hopping
from gaussianx.models import hubbard_equilibrium as eq

OUT = Path(__file__).resolve().parent
SHAPE = (10, 10)
TRAPS = (0.05, 0.1, 0.25)
CENTRE = np.arange(100).reshape(SHAPE)[4:6, 4:6].ravel()


class Trial(Config):
    u: float
    trap: float
    fixed_density: bool
    tol: float = 1e-13
    max_steps: int = 12000
    radius: str = "1e-8"


class Shifted(Trial, kw_only=True):
    """Test one change of potential by a tenth of the hopping."""

    tenths: int


class Sensitivity(Trial, kw_only=True):
    """Fixed potential near the weak-pairing discrepancy in Figs. 17 and 18.

    A normal reference supplies a trial density for both ends of a
    plateau. With no reference, solve for pairing without constraining it.
    """

    potential: str
    normal_reference: str = ""


def sensitivity_grid():
    """Test the ends of two candidate plateaux and a point just beyond each."""
    return [
        Sensitivity(
            trap=0.25,
            u=-1.0,
            fixed_density=False,
            radius="1.5e-7",
            max_steps=18000,
            potential=mu,
            normal_reference=ref,
        )
        for mu, ref in (
            ("0.4000", "a9896936b9"),
            ("0.5088", "a9896936b9"),
            ("0.5090", ""),
            ("0.5331", ""),
            ("0.5333", "994890bb7f"),
            ("0.6000", "994890bb7f"),
        )
    ]


class Options(Config):
    """Enclose the pairing per particle at the nominal and adjusted potentials."""

    root: Path = Path("runs/hubbard_trap_bounds")
    pilot: bool = False
    shard: tuple[int, int] | None = None
    verify_run: str = ""
    maps: bool = False
    sensitivity: bool = False


def grid():
    base = [
        Trial(u=float(u), trap=trap, fixed_density=fixed_density)
        for trap in TRAPS
        for u in range(-10, 0)
        for fixed_density in (False, True)
    ]
    return base + [
        Shifted(u=c.u, trap=c.trap, fixed_density=False, tenths=d)
        for c in base
        if not c.fixed_density
        for d in (-1, 1)
    ]


def map_grid():
    """The diagonal mu = -u/2 - 1 containing both attractive mismatches in Fig. 15."""
    return [
        Shifted(
            u=-float(g),
            trap=v,
            fixed_density=False,
            tenths=-10,
            # The last point in the deepest trap is close to marginal stability.
            max_steps=60000 if (g, v) == (10, 0.25) else 12000,
        )
        for v in TRAPS
        for g in range(1, 11)
    ]


def matrix(trap, mu):
    """Form the open square Hamiltonian with a decimal diagonal."""
    hopping = np.asarray(rectangular_hopping(SHAPE, pbc=False), dtype=int).astype(
        object
    )
    for k, (i, j) in enumerate(np.ndindex(SHAPE)):
        r4 = (2 * i - 9) ** 2 + (2 * j - 9) ** 2
        hopping[k, k] = Decimal(str(trap)) * r4 / 4 + Decimal(str(mu))
    return hopping


def compute(c: Trial, run: Run):
    start = perf_counter()
    h = jnp.asarray(matrix(c.trap, 0).astype(float))
    fields = jnp.stack([jax.nn.sigmoid(-jnp.diag(h)), jnp.full(100, 0.27)])
    centre = jnp.zeros(100).at[CENTRE].set(0.25)
    potential = -Decimal(str(c.u)) / 2
    if isinstance(c, Shifted):
        potential += Decimal(c.tenths) / 10
    if isinstance(c, Sensitivity):
        potential = Decimal(c.potential)
        if c.normal_reference:
            a = read_arrays(OUT / "data_1005/fig18_fields.nc", as_dict=True)
            (i,) = np.flatnonzero(a["run"] == c.normal_reference)
            x = a["density"][i].reshape(100)
            proposal = np.stack([x, np.zeros_like(x)])
            block = eq.singlet_block(
                h + float(potential) * jnp.eye(100), c.u, jnp.asarray(proposal)
            )
            residual = float(jnp.max(jnp.abs(eq.singlet_fields(block) - proposal)))
            metrics = dict(
                converged=residual <= c.tol, residual=residual, steps=0, mu=c.potential
            )
            return enclose(c, run, proposal, metrics, start)
    sol = eq.singlet_gibbs(
        h,
        c.u,
        fields,
        centre=centre if c.fixed_density else None,
        potential=float(potential),
        gain=1.0,
        max_steps=c.max_steps,
        tol=c.tol,
        mixing=0.75,
    )
    rho, f = eq.singlet_fields(sol.value)
    proposal = np.stack([rho, np.abs(f)])
    mu = str(float(sol.aux["potential"]))
    metrics = dict(
        converged=bool(sol.converged),
        residual=float(sol.residual),
        steps=int(sol.steps),
        mu=mu,
    )
    return enclose(c, run, proposal, metrics, start)


def enclose(c, run, proposal, metrics, start):
    before = perf_counter()
    mu = metrics["mu"]
    try:
        box = eq.trapped_gaussian_bounds(
            matrix(c.trap, mu), str(-c.u), proposal, radius=c.radius
        )
        metrics.update(
            certified=True,
            reason="",
            **{key: str(value) for key, value in box._asdict().items()},
        )
    except ArithmeticError as exc:
        metrics.update(certified=False, reason=str(exc))
    print(
        run.id,
        c.u,
        c.trap,
        c.fixed_density,
        metrics,
        f"solve={before - start:.3f}s proof={perf_counter() - before:.3f}s",
        flush=True,
    )
    return metrics, dict(fields=proposal)


class Threshold(Config):
    """Lower edge of one published pairing interval at fixed potential."""

    trial: str
    u: float
    trap: float
    mu: str
    pairing_min: str


def cost(c: Threshold, run: Run, *, fields):
    result = eq.normal_gaussian_bounds(
        matrix(c.trap, c.mu), str(c.u), fields[c.trial][0], c.pairing_min
    )
    return {k: str(v) for k, v in result._asdict().items()}


def density_choice(rows):
    """Select a tenth-step only when it brings the centre to 1.00."""
    points = {}
    cutoff = Decimal("0.005")
    for row in rows:
        row["inferred"] = False
        if not row["fixed_density"]:
            key = row["u"], row["trap"]
            error = abs(row["central_trial"] - 1)
            if abs(error - cutoff) <= row["central_error"]:
                raise ArithmeticError("The enclosure crosses a rounding boundary.")
            points.setdefault(key, {})[row["tenths"]] = (error, row)

    for entries in points.values():
        nominal = entries[0][1]
        choices = [row for error, row in entries.values() if error < cutoff]
        selected = nominal
        if len(choices) == 1:
            selected = choices[0]
        selected["inferred"] = True


def centre_bound(row, z):
    """The central mean has unit Euclidean norm in the per-spin fields."""
    with localcontext() as ctx:
        ctx.prec = 48
        n0 = sum(Decimal(str(x)) for x in z[0, CENTRE]) / 2
        ctx.rounding = ROUND_CEILING
        error = (
            Decimal(row["residual_upper"]) / (1 - Decimal(row["derivative_upper"]))
        ).quantize(Decimal("1e-14"))
    return n0, error


def archive(path, rows, fields, description):
    """Save fields of the 100 sites, one array for every row of a table."""
    axes = ("run", "x", "y")
    dataset = xr.Dataset(
        {name: (axes, values.reshape(-1, *SHAPE)) for name, values in fields.items()},
        coords={"run": [r["run"] for r in rows], "x": np.arange(10), "y": np.arange(10)},
        attrs={
            "source": "arXiv:1005.5284v2",
            "description": description,
            "conventions": "Hopping t = 1. Lattice spacing = 1. Spin order down, up.",
        },
    )
    for name in dataset.variables:
        dataset[name].attrs["units"] = "1"
    write_arrays(path, dataset)


def archive_centres(path, rows, fields, figures, table):
    """Save the centres of the balls used in the interval calculation."""
    archive(
        path,
        rows,
        {"density": fields[:, 0], "amplitude": fields[:, 1]},
        f"{figures}. Trial density per spin and nonnegative local pair amplitude. "
        f"Potentials and bounds are indexed by run in {table}.",
    )


def collect_maps(runs, folder=OUT):
    """Compare the same ground state with the two maps at fixed potential."""
    density = {
        tuple(Decimal(r[k]) for k in ("V_t", "u_left", "mu_low")): r
        for r in read_rows(folder / "published_1005_5284_fig15.csv")
    }
    pairing = {
        tuple(Decimal(r[k]) for k in ("V_t", "u", "mu")): r
        for r in read_rows(folder / "published_1005_5284_fig17.csv")
    }
    fields = np.stack([r.load_arrays()["fields"] for r in runs])
    rows = records(runs)
    if len(rows) != len(map_grid()):
        raise ArithmeticError("The map comparison needs all three traps.")
    for row, z in zip(rows, fields, strict=True):
        trap, u, mu = (Decimal(str(row[k])) for k in ("trap", "u", "mu"))
        if mu != -u / 2 - 1:
            raise ValueError(f"Unexpected chemical potential {mu}.")
        if not row["certified"]:
            raise ArithmeticError(f"Unverified minimum at {row['run']}.")
        n0, err = centre_bound(row, z)
        row.update(central_trial=n0, central_error=err)

        def compare(label, ref, low, high):
            if ref is None:
                if u != -1 or label == "density":
                    raise KeyError((trap, u, mu, label))
                return
            a, b = Decimal(ref["lower"]), Decimal(ref["upper"])
            row.update(
                {
                    label + "_lower": a,
                    label + "_upper": b,
                    label + "_difference_lower": low - b,
                    label + "_difference_upper": high - a,
                    label + "_overlap": low <= b and high >= a,
                }
            )

        compare("density", density[(trap, u, mu)], n0 - err, n0 + err)
        lo, hi = (Decimal(row["pairing_" + k]) for k in ("lower", "upper"))
        row.update(exchanged_u=-2 * mu, exchanged_mu=-u / 2)
        compare("printed", pairing.get((trap, u, mu)), lo, hi)
        compare("exchanged", pairing.get((trap, -2 * mu, -u / 2)), lo, hi)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    table = "1005_5284_map_bounds.csv"
    write_rows(folder / table, rows, keys)
    path = folder / "data_1005/map_fields.nc"
    archive_centres(path, rows, fields, "Figs. 15 and 17", table)


def collect(runs, root, folder=OUT):
    published = {
        (float(r["u"]), float(r["V_t"])): r
        for r in read_rows(folder / "published_1005_5284_equilibrium.csv")
        if r["figure"] == "18"
    }
    rows = records(runs)
    if len(rows) != len(grid()) or not all(r["certified"] for r in rows):
        raise ArithmeticError("The table requires a verified enclosure at every point.")
    fields = np.stack([r.load_arrays()["fields"] for r in runs])
    for row, z in zip(rows, fields, strict=True):
        source = published[row["u"], row["trap"]]
        value, err = (Decimal(source[k]) for k in ("published", "dy"))
        lo, hi = (Decimal(row["pairing_" + k]) for k in ("lower", "upper"))
        n0, error = centre_bound(row, z)
        row.setdefault("tenths", 0)
        row.update(
            central_trial=n0,
            central_error=error,
            published=value,
            dy=err,
            difference_lower=lo - value,
            difference_upper=hi - value,
            overlap=lo <= value + err and hi >= value - err,
        )
    density_choice(rows)
    checks = [
        Threshold(
            trial=r["run"],
            u=r["u"],
            trap=r["trap"],
            mu=r["mu"],
            pairing_min=str(r["published"] - r["dy"]),
        )
        for r in rows
        if r["trap"] == 0.25 and r["u"] == -1 and not r["fixed_density"]
    ]
    by_id = {r["run"]: z for r, z in zip(rows, fields, strict=True)}
    results = sweep(checks, partial(cost, fields=by_id), root=root / "normal_bounds")
    write_rows(folder / "1005_5284_pairing_cost.csv", records(results))
    table = "1005_5284_trap_bounds.csv"
    write_rows(folder / table, rows)
    path = folder / "data_1005/fig18_fields.nc"
    archive_centres(path, rows, fields, "Fig. 18", table)


def collect_sensitivity(runs, folder=OUT):
    """Check all three drawings at the nominal abscissa, without moving the readings."""

    def reading(file, **where):
        rows = read_rows(folder / f"published_1005_5284_{file}.csv")
        (r,) = (
            r
            for r in rows
            if all(r[k] and Decimal(r[k]) == v for k, v in where.items())
        )
        if "dy" in r:
            y, dy = Decimal(r["published"]), Decimal(r["dy"])
            return y - dy, y + dy
        return Decimal(r["lower"]), Decimal(r["upper"])

    density = reading("fig15", V_t=0.25, u_left=-1, mu_low=0.5)
    mesh = reading("fig17_mesh", V_t=0.25, u=-1, mu=0.5)
    marker = reading("equilibrium", figure=18, V_t=0.25, u=-1)
    rows = records(runs)
    if len(rows) != len(sensitivity_grid()):
        raise ArithmeticError("The sensitivity check needs both pairs of endpoints.")
    fields = np.stack([r.load_arrays()["fields"] for r in runs])
    normal = {}
    for row, z in zip(rows, fields, strict=True):
        if not (row["certified"] and row["converged"]):
            raise ArithmeticError(f"Unverified trial at {row['run']}.")
        if Decimal(row["mu"]) != Decimal(row["potential"]):
            raise ValueError("The potential changed during the iteration.")
        key = row["normal_reference"]
        if key:
            # At both endpoints use exactly the same normal field.
            if np.any(z[1]) or not np.array_equal(normal.setdefault(key, z), z):
                raise ValueError("The normal trials must use a common centre.")
        n, err = centre_bound(row, z)
        lo, hi = (Decimal(row["pairing_" + k]) for k in ("lower", "upper"))
        row.update(central_trial=n, central_error=err, nominal_mu="0.5")
        for label, (a, b), low, high in (
            ("fig15", density, n - err, n + err),
            ("fig17", mesh, lo, hi),
            ("fig18", marker, lo, hi),
        ):
            row.update(
                {
                    label + "_lower": a,
                    label + "_upper": b,
                    label + "_difference_lower": low - b,
                    label + "_difference_upper": high - a,
                    label + "_overlap": low <= b and high >= a,
                }
            )
    table = "1005_5284_trap_sensitivity.csv"
    write_rows(folder / table, rows)
    path = folder / "data_1005/fig18_sensitivity.nc"
    archive_centres(path, rows, fields, "Fig. 18", table)


def verify(run, *, maps=False, sensitivity=False):
    table, fields = "trap_bounds", "fig18_fields"
    if maps:
        table, fields = "map_bounds", "map_fields"
    if sensitivity:
        table, fields = "trap_sensitivity", "fig18_sensitivity"
    rows = read_rows(OUT / f"1005_5284_{table}.csv")
    archived = read_arrays(OUT / "data_1005" / f"{fields}.nc", as_dict=True)
    (i,) = np.nonzero(np.asarray(archived["run"]) == run)[0]
    (row,) = [r for r in rows if r["run"] == run]
    box = eq.trapped_gaussian_bounds(
        matrix(row["trap"], row["mu"]),
        str(-Decimal(row["u"])),
        np.stack([archived["density"][i], archived["amplitude"][i]]).reshape(2, 100),
        radius=row["radius"],
    )
    for key in ("energy", "number", "pairing"):
        if getattr(box, key + "_lower") > Decimal(row[key + "_upper"]) or getattr(
            box, key + "_upper"
        ) < Decimal(row[key + "_lower"]):
            raise ArithmeticError(f"Disjoint {key} enclosures at {run}")
    print(run, box)
    if maps or sensitivity:
        return
    for check in read_rows(OUT / "1005_5284_pairing_cost.csv"):
        if check["trial"] == run:
            result = eq.normal_gaussian_bounds(
                matrix(row["trap"], row["mu"]),
                row["u"],
                archived["density"][i].reshape(100),
                check["pairing_min"],
            )
            print(run, result)


def main(opts: Options):
    with jax.enable_x64():
        if opts.maps and opts.sensitivity:
            raise ValueError("Select one comparison at a time.")
        if opts.verify_run:
            return verify(opts.verify_run, maps=opts.maps, sensitivity=opts.sensitivity)
        if opts.sensitivity:
            configs = sensitivity_grid()
            if opts.pilot:
                configs = [c for c in configs if c.potential == "0.5090"]
            results = sweep(configs, compute, root=opts.root, shard=opts.shard)
            if opts.shard is None and not opts.pilot:
                collect_sensitivity(results)
            return
        if opts.maps:
            configs = map_grid()
            if opts.pilot:
                configs = [c for c in configs if c.u == -8 and c.trap == 0.05]
            results = sweep(configs, compute, root=opts.root, shard=opts.shard)
            if opts.shard is None and not opts.pilot:
                collect_maps(results)
            return
        configs = grid()
        if opts.pilot:
            configs = [
                c
                for c in configs
                if c.trap == 0.25
                and c.u == -3
                and not c.fixed_density
                and not isinstance(c, Shifted)
            ]
        results = sweep(configs, compute, root=opts.root, shard=opts.shard)
        if opts.shard is None and not opts.pilot:
            collect(results, opts.root)


if __name__ == "__main__":
    run_cli(Options, main)
