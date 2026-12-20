r"""Ground and thermal singlets for Figs. 16 and 18–20 of arXiv:1005.5284v2.

In a trap the nominal value $\mu=-u/2$ need not give unit density at the
centre. Solve both the specified-potential problem and the condition on
the four central sites. For Fig. 19 change beta in increments of 0.01,
starting on the cold branch. No thermal covariance is projected to purity.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.experiment import Config, Run, run_cli, sweep, write_rows
from gaussianx.lattice import rectangular_hopping
from gaussianx.models import hubbard_equilibrium as eq
from gaussianx.observable import pair_wavefunction_momentum
from gaussianx.operator import Hubbard
from gaussianx.vqs import FermionGaussian, HFBKet

if __package__:
    from . import kraus_data as kd
else:
    import kraus_data as kd


SHAPE = (10, 10)
VT = (0.0, 0.05, 0.1, 0.25)
US = (-10.0, -5.0)
OUT = Path(__file__).resolve().parent


class Series(Config):
    u: float
    trap: float
    fixed_density: bool
    n_beta: int
    max_steps: int = 12000
    tol: float = 1.0e-9
    mixing: float = 0.75


class Options(Config):
    """Solve both interpretations of half filling for trapped fermions."""

    root: Path = Path("runs/hubbard_thermal")
    pilot: bool = False
    shard: tuple[int, int] | None = None


def grid():
    return [
        Series(
            u=float(u),
            trap=vt,
            fixed_density=fix,
            n_beta=200 if u in US else 0,
        )
        for vt in (*VT, 0.01, 0.025, 0.125)
        for u in range(-10, 0)
        if vt in VT or u in US or (u == -6 and vt in (0.025, 0.125))
        for fix in ((False, True) if vt in (*VT[1:], 0.01) else (False,))
    ]


@partial(jax.jit, static_argnames=("fixed", "thermal", "wave"))
def solve(h, u, betas, steps, tol, mixing, *, fixed, thermal, wave):
    centre = jnp.zeros(SHAPE).at[4:6, 4:6].set(0.25).ravel()
    initial = jnp.stack([jax.nn.sigmoid(-jnp.diag(h)), jnp.full(100, 0.27)])

    def equilibrate(fields, mu, beta):
        return eq.singlet_gibbs(
            h,
            u,
            fields,
            beta,
            centre=centre if fixed else None,
            potential=mu,
            gain=jnp.maximum(1.0, 1.0 / beta),
            max_steps=steps,
            tol=tol,
            mixing=mixing,
        )

    def observables(s):
        block = s.value
        n = 2 * eq.singlet_fields(block)[0]
        squared = 2 * jnp.sum(abs(block[:100, 100:]) ** 2)
        return dict(
            mu=s.aux["potential"],
            n_centre=n @ centre,
            N_tot=n.sum(),
            pairing=squared / 100,
            P_per_particle=squared / n.sum(),
            converged=s.converged,
            steps=s.steps,
            residual=s.residual,
        )

    cold = equilibrate(initial, -u / 2, jnp.inf)
    out = observables(cold)
    gs = FermionGaussian.from_spin_block(cold.value)
    mu = cold.aux["potential"]
    out.update(
        profile=(2 * eq.singlet_fields(cold.value)[0]).reshape(SHAPE),
        energy=gs.expect(Hubbard(h + mu * jnp.eye(100), u)),
        purity=jnp.max(abs(cold.value @ cold.value - cold.value)),
    )
    if wave:
        wf = pair_wavefunction_momentum(gs, SHAPE, thouless=True)
        pair = pair_wavefunction_momentum(gs, SHAPE)
        Z = gs.thouless_matrix()
        labels = jnp.arange(10)
        minus = (-labels) % 10
        out.update(
            Z_du=Z[:100, 100:],
            phi2=jnp.fft.fftshift(wf.sum(axis=(-2, -1))),
            phi2_opposite=jnp.fft.fftshift(
                wf[labels[:, None], labels, minus[:, None], minus]
            ),
            anomalous2=jnp.fft.fftshift(pair.sum(axis=(-2, -1))),
            chart_error=jnp.max(abs(HFBKet.from_thouless(Z).Gamma_f - gs.Gamma_f)),
            smallest_hole=jnp.linalg.eigvalsh(gs.Gamma_f[:200, :200])[0],
        )
    if thermal:

        def update(carry, b):
            fields, mu = carry
            result = equilibrate(fields, mu, b)
            return (
                eq.singlet_fields(result.value),
                result.aux["potential"],
            ), observables(result)

        _, samples = jax.lax.scan(
            update, (eq.singlet_fields(cold.value), mu), betas[::-1]
        )
        out.update({"thermal_" + k: v[::-1] for k, v in samples.items()})
    return out


def compute(c: Series, run: Run):
    t0 = perf_counter()
    x2 = (jnp.arange(10) - 4.5) ** 2
    r2 = (x2[None, :] + x2[:, None]).reshape(-1)
    h = rectangular_hopping(SHAPE, pbc=c.trap == 0.0) + c.trap * jnp.diag(r2)
    beta = 2.0 * jnp.arange(1, c.n_beta + 1) / max(1, c.n_beta)
    a = jax.device_get(
        solve(
            h,
            c.u,
            beta,
            c.max_steps,
            c.tol,
            c.mixing,
            fixed=c.fixed_density,
            thermal=c.n_beta > 0,
            wave=c.u == -6.0,
        )
    )
    if not all(np.isfinite(v).all() for v in a.values()):
        raise ArithmeticError(f"Nonfinite result at {c}")
    a.update(beta=np.asarray(beta))
    if "chart_error" in a:
        np.testing.assert_allclose(a["chart_error"], 0.0, atol=1.0e-9)
    count = int(a["converged"]) + int(np.sum(a.get("thermal_converged", 0)))
    maximum = max(float(a["residual"]), float(np.max(a.get("thermal_residual", 0.0))))
    seconds = perf_counter() - t0
    print(
        run.id,
        c.u,
        c.trap,
        c.fixed_density,
        f"{count}/{1 + c.n_beta}",
        f"residual={maximum:.3g} mu={a['mu']:.6g} n={a['n_centre']:.6g} "
        f"P={a['P_per_particle']:.6g} time={seconds:.2f}",
        flush=True,
    )
    return dict(converged=count, residual=maximum, seconds=seconds), a


def collect(results: list[Run], folder: Path = OUT):
    """Report the prescribed density and the nominal-potential calculation."""
    ground = []
    thermal = []
    fitted = {}
    components = (
        "mu",
        "n_centre",
        "N_tot",
        "pairing",
        "P_per_particle",
        "steps",
        "residual",
        "converged",
    )
    for run in results:
        c = run.load_config(Series)
        a = run.load_arrays()
        fitted[c.u, c.trap, c.fixed_density] = a
        meta = dict(
            run=run.id,
            u=c.u,
            V_trap=c.trap,
            condition="centre" if c.fixed_density else "fixed_mu",
        )
        ground.append(
            dict(
                **meta,
                **{k: a[k].item() for k in components},
                energy=float(a["energy"]),
                purity=float(a["purity"]),
                chart_error=a.get("chart_error", ""),
                smallest_hole=a.get("smallest_hole", ""),
            )
        )
        if c.n_beta:
            thermal.extend(
                dict(**meta, beta=b, **{k: a["thermal_" + k][i] for k in components})
                for i, b in enumerate(a["beta"])
            )
    for label, rows in (("trap_pairing", ground), ("trap_thermal", thermal)):
        write_rows(folder / f"1005_5284_{label}.csv", rows, lineterminator="\n")
        print(label, sum(row["converged"] for row in rows), "/", len(rows), "converged")
    data = dict(
        Vts_fig16=np.array([0.01, 0.05, 0.1, 0.25]),
        Vts_trap=np.array(VT),
        us_fig18=np.arange(-10.0, 11.0),
        us_fig19=np.array(US),
        betas_fig19=np.arange(201) / 100.0,
    )
    for condition, suffix in ((True, ""), (False, "_nominal")):

        def get(u, vt):
            return fitted[u, vt, condition and vt != 0.0]

        data["profiles_fig16" + suffix] = np.array(
            [get(-5.0, v)["profile"] for v in data["Vts_fig16"]]
        )
        data["converged_fig16" + suffix] = np.array(
            [get(-5.0, v)["converged"] for v in data["Vts_fig16"]]
        )
        # Number-conserving Slater states have zero anomalous amplitude.
        P = np.zeros((4, 21))
        ok = np.ones_like(P, dtype=bool)
        for i, v in enumerate(VT):
            for j, u in enumerate(data["us_fig18"][:10]):
                P[i, j] = get(u, v)["P_per_particle"]
                ok[i, j] = get(u, v)["converged"]
        data["P_fig18" + suffix] = P
        data["converged_fig18" + suffix] = ok
        # The beta=0 covariance is I/2 and its pairing vanishes exactly.
        for key, name, first in (
            ("P_per_particle", "P_fig19", 0.0),
            ("converged", "converged_fig19", True),
        ):
            data[name + suffix] = np.array(
                [[np.r_[first, get(u, v)["thermal_" + key]] for v in VT] for u in US]
            )
        for key in ("Z_du", "phi2", "phi2_opposite", "anomalous2"):
            data[key + "_fig20" + suffix] = np.array([get(-6.0, v)[key] for v in VT])
    # Use the same alternative for the pair function as for Fig. 19.
    for key in ("Z_du", "phi2", "phi2_opposite", "anomalous2"):
        data[key + "_fig20_half_curvature"] = np.array(
            [fitted[-6.0, v / 2, False][key] for v in VT]
        )
    # A common factor in the quadratic potential is tested on all three
    # nonzero traps. Keep this alternative separate from the stated grid.
    data["P_fig19_half_curvature"] = np.array(
        [
            [np.r_[0.0, fitted[u, v / 2, False]["thermal_P_per_particle"]] for v in VT]
            for u in US
        ]
    )
    data["P_fig19_weak"] = np.array(
        [np.r_[0.0, fitted[u, 0.01, False]["thermal_P_per_particle"]] for u in US]
    )
    (folder / "data_1005").mkdir(exist_ok=True, parents=True)
    kd.trapped(folder / "data_1005/stage3_trapped.nc", data)
    write_rows(
        folder / "1005_5284_trap_density_u5.csv",
        [
            dict(
                V_trap=vt,
                h=h + 1,
                v=v + 1,
                density=data["profiles_fig16"][i, h, v],
                nominal=data["profiles_fig16_nominal"][i, h, v],
            )
            for i, vt in enumerate(data["Vts_fig16"])
            for h, v in np.ndindex(SHAPE)
        ],
        lineterminator="\n",
    )
    return data


def main(opts: Options):
    configs = grid()
    if opts.pilot:
        configs = [
            Series(u=-10.0, trap=0.1, fixed_density=True, n_beta=8),
            Series(u=-6.0, trap=0.1, fixed_density=True, n_beta=0),
        ]
    with jax.enable_x64():
        results = sweep(configs, compute, root=opts.root, shard=opts.shard)
        if opts.shard is None and not opts.pilot:
            return collect(results)


if __name__ == "__main__":
    run_cli(Options, main)
