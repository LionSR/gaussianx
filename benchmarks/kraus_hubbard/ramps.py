r"""Interaction and trap ramps in Figs. 21–24 of arXiv:1005.5284v2.

In a uniform system the two initial states are the pure BCS and Néel
representatives. The trap starts in a singlet ground state at fixed chemical
potential. Record the entire return path, including the turning point. Evaluate
the changes in energy and pairing on dividing the step size by two.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.experiment import Config, Run, read_rows, run_cli, sweep, write_rows
from gaussianx.lattice import dispersion_cubic, rectangular_hopping
from gaussianx.models import hubbard_evolution as he, kraus_hubbard as kh
from gaussianx.observable.mean_field import thermal_gap
from gaussianx.vqs import FermionGaussian

if __package__:
    from . import kraus_data as kd
else:
    import kraus_data as kd


SHAPE = (10, 10)
OUT = Path(__file__).resolve().parent


class Ramp(Config):
    kind: Literal["trap", "uniform", "rate"]
    time: int
    u0: float
    substeps: int
    intervals: int = 400
    tol: float = 1e-9
    max_steps: int = 4000

    @property
    def duration(self):
        # T_f labels the published curve. Under the alternative inferred
        # from the vertex spacing, the common slope is 20/T_f even for
        # an inset that traverses only four units of interaction.
        return self.time * abs(self.u0) / 10 if self.kind == "rate" else self.time

    @property
    def dt(self):
        return self.duration / (self.substeps * self.intervals)


class Options(Config):
    """Evolve under the ramps or combine the completed runs."""

    root: Path = Path("runs/hubbard_ramps")
    part: Literal["all", "trap", "uniform", "rate"] = "all"
    shard: tuple[int, int] | None = None
    pilot: bool = False


def grid() -> list[Ramp]:
    return (
        [
            Ramp("uniform", t, u, s * max(1, (t + 3) // 4))
            for u, times in [
                (-7.0, (1, 10, 100, 200, 400)),
                (-2.0, (100, 250)),
                (2.0, (100, 250)),
            ]
            for t in times
            for s in (1, 2, 4)
        ]
        + [
            Ramp("rate", t, u, s * max(1, (int(t * abs(u) / 10) + 3) // 4))
            for u, times in [
                (-10.0, (1, 10, 100, 200, 400)),
                (-2.0, (100, 250)),
                (2.0, (100, 250)),
            ]
            for t in times
            for s in (1, 2, 4)
        ]
        + [Ramp("trap", t, -6.0, s * (t // 20)) for t in (100, 200) for s in (1, 2, 4)]
    )


def initial_trap(c):
    H, _ = kh.kraus_hubbard_hamiltonian(
        SHAPE, u=c.u0, mu=3.0, V_trap=0.1, pbc=False, shifted_interaction=False
    )
    sol = kh.solve_ghft_ground_state(H, SHAPE, u=c.u0, tol=c.tol, max_steps=c.max_steps)
    if not sol.converged:
        raise ArithmeticError(f"Unconverged initial state, residual {sol.residual}")
    block = sol.value.spin_block
    np.testing.assert_allclose(
        FermionGaussian.from_spin_block(block).Gamma_f,
        sol.value.Gamma_f,
        atol=1e-8,
        rtol=0.0,
    )
    return block, dict(
        initial_residual=float(sol.residual),
        initial_steps=int(sol.steps),
        unshifted_energy=float(sol.value.expect(H)),
    )


def trap(c, block):
    h = rectangular_hopping(SHAPE, pbc=False)
    x2 = (jnp.arange(10) - 4.5) ** 2
    r2 = (x2[None, :] + x2[:, None]).reshape(-1)
    vt = 0.25 - 0.15 * jnp.abs(jnp.linspace(-1.0, 1.0, 2 * c.intervals + 1))
    v = 3.0 + vt[:, None] * r2
    y = he.spin_block_ramp(
        block, h, v, c.u0 * jnp.ones_like(vt), 2.0 * c.time, substeps=c.substeps
    )
    # Subtract the normalized Fock trace. Its one-body term changes with Vt.
    e = y.energy - (100 * (3.0 + c.u0 / 4.0) + r2.sum() * vt)
    G = y.final_block
    return dict(
        control=vt,
        energy=e,
        pairing=y.pairing * 100 / y.particles,
        particles=y.particles,
        purity_error=jnp.max(abs(G @ G - G)),
    )


def uniform(c):
    eps = dispersion_cubic(SHAPE, double_bonds=False)
    u = jnp.linspace(c.u0, -c.u0, c.intervals + 1)
    y = he.half_filled_ramp(eps, u, float(c.duration), substeps=c.substeps)
    return dict(
        control=u,
        energy=y.energy,
        pairing=y.pairing,
        particles=jnp.full_like(u, 100.0),
        purity_error=jnp.max(y.length_error),
    )


def compute(c: Ramp, run: Run):
    metrics = {}
    if c.kind == "trap":
        block, metrics = initial_trap(c)
    start = perf_counter()
    a = trap(c, block) if c.kind == "trap" else uniform(c)
    a = jax.tree.map(np.asarray, a)
    if not all(np.isfinite(v).all() for v in a.values()):
        raise ArithmeticError("Nonfinite trajectory")
    metrics.update(
        seconds=perf_counter() - start,
        dt=c.dt,
        number_drift=float(np.ptp(a["particles"])),
        purity_error=float(a["purity_error"]),
    )
    print(
        run.id,
        c.kind,
        c.time,
        c.u0,
        metrics,
        a["energy"][[0, -1]],
        a["pairing"][[0, -1]],
        flush=True,
    )
    return metrics, a


def compare(data, folder):
    """Check Fig. 22 with a rotation from Fig. 18 and one from the first forward point."""
    rows = read_rows(
        folder / "published_1005_5284_ramps.csv",
        types=dict(
            figure=int,
            T_f=lambda s: int(s) if s else "",
            x=float,
            dx=float,
            dy=float,
            published=float,
        ),
    )
    init = next(
        row
        for row in rows
        if row["figure"] == 22
        and row["direction"] == "fwd"
        and row["T_f"] == 100
        and row["x"] == -2.0
    )
    amplitude = data["r22_fwd_P_100"][0]
    ratio = init["published"] / amplitude
    dratio = init["dy"] / amplitude
    if not 0 <= ratio <= 1:
        raise ValueError("Initial pairing outside the charge-rotation orbit")
    ref18 = next(
        r
        for r in read_rows(folder / "published_1005_5284_equilibrium.csv")
        if r["figure"] == "18" and float(r["u"]) == -2 and float(r["V_t"]) == 0.0
    )
    weight18 = float(ref18["published"]) / amplitude
    error18 = float(ref18["dy"]) / amplitude
    data.update(
        charge_weight=ratio,
        charge_weight_width=dratio,
        weight18=weight18,
        error18=error18,
    )
    table = []
    for row in rows:
        t = row["T_f"]
        fig = row["figure"]
        direction = row["direction"]
        col = "E" if fig in (21, 23) else "P"
        if direction.startswith("ground"):
            x, y = data["r21_u_ref"], data["r21_E_ref"]
        elif fig in (21, 22):
            prefix = "r21" if direction == "main" else "r22_" + direction
            x = data[f"{prefix}_u_{t}"]
            y = data[f"{prefix}_{col}_{t}"]
        else:
            x = data[f"trap_Vt_{direction}_{t}"]
            y = data[f"trap_{col}_{direction}_{t}"]
        if x[0] > x[-1]:
            x, y = x[::-1], y[::-1]
        q, dx, dy = row["x"], row["dx"], row["dy"]
        centre = np.interp(q, x, y)
        neighborhood = np.r_[np.interp([q - dx, q + dx], x, y), y[abs(x - q) <= dx]]
        ref = row["published"]

        def overlap(lo, hi):
            return bool(lo <= ref + dy and hi >= ref - dy)

        lo, hi = neighborhood.min(), neighborhood.max()
        entry = dict(
            **row,
            calculated=centre,
            delta=centre - ref,
            lower=lo,
            upper=hi,
            overlap=overlap(lo, hi),
            inferred="",
            delta_inferred="",
            inferred_lower="",
            inferred_upper="",
            inferred_overlap="",
            calibration=row is init,
        )
        entry.update(
            fixed_rate="",
            fixed_rate_delta="",
            fixed_rate_lower="",
            fixed_rate_upper="",
            fixed_rate_overlap="",
            from18="",
            from18_delta="",
            from18_lower="",
            from18_upper="",
            from18_overlap="",
        )
        if fig in (21, 22) and not direction.startswith("ground"):
            rx = data[f"rate_{prefix}_u_{t}"]
            ry = data[f"rate_{prefix}_{col}_{t}"]
            if rx[0] > rx[-1]:
                rx, ry = rx[::-1], ry[::-1]
            rpts = np.r_[np.interp([q - dx, q + dx], rx, ry), ry[abs(rx - q) <= dx]]
            k, dk = (ratio, dratio) if fig == 22 and direction == "fwd" else (1.0, 0.0)
            rlo, rhi = rpts.min() * (k - dk), rpts.max() * (k + dk)
            rv = np.interp(q, rx, ry) * k
            entry.update(
                fixed_rate=rv,
                fixed_rate_delta=rv - ref,
                fixed_rate_lower=rlo,
                fixed_rate_upper=rhi,
                fixed_rate_overlap=overlap(rlo, rhi),
            )
        if fig == 22 and direction == "fwd":
            proj18 = weight18 * np.interp(q, rx, ry)
            lower18, upper18 = (
                (weight18 - error18) * rpts.min(),
                (weight18 + error18) * rpts.max(),
            )
            entry.update(
                from18=proj18,
                from18_delta=proj18 - ref,
                from18_lower=lower18,
                from18_upper=upper18,
                from18_overlap=overlap(lower18, upper18),
            )
            a, b = (ratio - dratio) * lo, (ratio + dratio) * hi
            entry.update(
                inferred=ratio * centre,
                delta_inferred=ratio * centre - ref,
                inferred_lower=a,
                inferred_upper=b,
                inferred_overlap=overlap(a, b),
            )
        table.append(entry)
    write_rows(folder / "1005_5284_ramp_comparison.csv", table, lineterminator="\n")


def collect(runs: list[Run], folder: Path = OUT):
    data = {}
    diagnostics = []
    paths = {"bec_bcs": [], "pairing_u2": [], "trap": [], "rate": []}
    groups = {}
    for run in runs:
        c = run.load_config(Ramp)
        groups.setdefault((c.kind, c.time, c.u0), []).append((c.dt, run))
    if len(groups) != 20:
        raise ValueError("Missing ramps")
    for (kind, t, u), group in groups.items():
        previous = None
        if len(group) != 3:
            raise ValueError(f"Step comparison missing at {kind}, T={t}, u={u}")
        for dt, run in sorted(group, reverse=True):
            a = run.load_arrays()
            m = run.metrics
            differences = {
                f"max_change_{k}": ""
                if previous is None
                else np.max(abs(a[k] - previous[k]))
                for k in ("energy", "pairing")
            }
            diagnostics.append(
                dict(
                    run=run.id,
                    kind=kind,
                    T=t,
                    duration=run.load_config(Ramp).duration,
                    u0=u,
                    dt=dt,
                    initial_residual=m.get("initial_residual", ""),
                    initial_steps=m.get("initial_steps", ""),
                    number_drift=m["number_drift"],
                    purity_error=m["purity_error"],
                    **differences,
                )
            )
            previous = a
        control, E, P, N = (a[k] for k in ("control", "energy", "pairing", "particles"))
        if kind == "trap":
            mid = len(control) // 2
            name = "trap"
            for direction, part in (
                ("inc", slice(None, mid + 1)),
                ("dec", slice(mid, None)),
            ):
                for key, val in (("Vt", control), ("E", E), ("P", P), ("N", N)):
                    data[f"trap_{key}_{direction}_{t}"] = val[part]
        else:
            main = abs(u) in (7.0, 10.0)
            name = "bec_bcs" if main else "pairing_u2"
            prefix = "r21" if main else ("r22_fwd" if u < 0 else "r22_rev")
            if kind == "rate":
                prefix = "rate_" + prefix
                name = "rate"
            for key, val in (("u", control), ("E", E), ("P", P)):
                data[f"{prefix}_{key}_{t}"] = val
        times = np.linspace(
            0, run.load_config(Ramp).duration * (2 if kind == "trap" else 1), len(E)
        )
        paths[name].extend(
            dict(
                T_f=t,
                time=ti,
                u0=u,
                **{"V_t" if kind == "trap" else "u": x},
                E=e,
                P_per_particle_Kraus=p,
                N_tot=n,
            )
            for ti, x, e, p, n in zip(times, control, E, P, N, strict=True)
        )
    for name, rows in paths.items():
        write_rows(folder / f"1005_5284_ramp_{name}.csv", rows, lineterminator="\n")
    write_rows(folder / "1005_5284_ramp_checks.csv", diagnostics, lineterminator="\n")
    eps = dispersion_cubic(SHAPE, double_bonds=False)

    def energy(u):
        delta = thermal_gap(eps, abs(u) / 2)
        return -jnp.hypot(eps, delta).sum() + eps.size * delta**2 / jnp.where(
            u == 0, 1.0, abs(u)
        )

    x = jnp.arange(-7.0, 8.0)
    data.update(r21_u_ref=x, r21_E_ref=jax.vmap(energy)(x))
    (folder / "data_1005").mkdir(exist_ok=True, parents=True)
    compare(data, folder)
    kd.ramps(folder / "data_1005/stage4_ramps.nc", data)
    return data


def main(opts: Options):
    configs = grid()
    if opts.pilot:
        configs = [Ramp("uniform", 1, -7.0, 1, 200), Ramp("trap", 1, -6.0, 1, 100)]
    if opts.part != "all":
        configs = [c for c in configs if c.kind == opts.part]
    with jax.enable_x64():
        results = sweep(configs, compute, root=opts.root, shard=opts.shard)
        if opts.shard is None and not opts.pilot and opts.part == "all":
            return collect(results)


if __name__ == "__main__":
    run_cli(Options, main)
