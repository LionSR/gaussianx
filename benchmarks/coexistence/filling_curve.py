r"""Filling at point P in Figs. 1(a) and 3(c,d) of arXiv:1912.11907v1.

The uniform branch is solved at every interior filling. At half filling
include the independent CDW solution. On either side of it compare the
continued mixed branch where it exists. Each branch is a stationary state,
including unstable ones. The Maxwell construction is a separate calculation.
"""

from functools import partial
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from gaussianx.experiment import Config, cache_or_run, run_cli
from gaussianx.models import holstein
from gaussianx.models.holstein import cdw, filling

OUT = Path(__file__).parent
T = 0.2


class Cut(Config):
    L: int = 50
    g: float = 5.0
    omega: float = 10.0
    tol: float = 1e-9
    cap: int = 10000


class Options(Config):
    root: Path = Path("runs/shi_thermal_filling")
    force: bool = False
    report_only: bool = False


@partial(jax.jit, static_argnums=0)
def uniform(c, nu):
    model = holstein.nearest_neighbor((c.L, c.L), omega_b=c.omega, g=c.g)

    def one(n):
        found = filling.solve(model, T, n, tol=c.tol, max_steps=c.cap)
        state, mu = found.value
        obs = filling.observables(state, model, T)
        return dict(
            mu=mu,
            f_s=obs["f_s"],
            Delta_0=obs["Delta_0"],
            Delta_pi=jnp.zeros_like(n),
            residual=found.residual,
            steps=found.steps,
            converged=found.converged,
            nu=n,
            achieved=obs["filling"],
        )

    return jax.lax.map(one, nu)


def compute(c: Cut):
    model = holstein.nearest_neighbor((c.L, c.L), omega_b=c.omega, g=c.g)
    charge = cdw.solve(model, T, tol=c.tol).checked()
    f = cdw.observables(charge.value, model, T)["free_energy"]
    result = jax.device_get(uniform(c, jnp.arange(1, 100) / 100))
    if not result["converged"].all():
        raise ValueError(f"Unresolved fillings {result['nu'][~result['converged']]}")
    z = 2 * c.g**2 / c.omega
    result.update(
        charge_f=f + z,
        charge_mu=-z,
        charge_residual=charge.residual,
        charge_steps=charge.steps,
    )
    return dict(max_residual=float(result["residual"].max())), result


def export(a, c):
    u = pd.DataFrame({k: v for k, v in a.items() if not k.startswith("charge_")})
    u["branch"] = "uniform"
    p = pd.read_csv(OUT / "profile.csv")
    p = p[p.coordinate == "filling"].copy()
    p["branch"] = "mixed"
    p["nu"] = p.filling.round(2)
    p["f_s"] = p.free_energy + 4 * c.g**2 * p.filling / c.omega
    p["achieved"] = p.filling
    p["converged"] = p.residual <= 1e-9
    p = p[u.columns.difference(["steps"])]
    # Particle-hole symmetry gives the other mixed solution after a
    # sublattice exchange to keep the sign of the density wave fixed.
    reflected = p.assign(
        nu=(1 - p.nu).round(2),
        achieved=1 - p.achieved,
        mu=-4 * c.g**2 / c.omega - p.mu,
        Delta_pi=-p.Delta_pi,
        branch="reflected",
    )
    charge = dict(
        nu=0.5,
        achieved=0.5,
        branch="CDW",
        Delta_0=0.0,
        Delta_pi=0.0,
        converged=True,
        mu=float(a["charge_mu"]),
        f_s=float(a["charge_f"]),
        residual=float(a["charge_residual"]),
        steps=int(a["charge_steps"]),
    )
    # At exactly zero or full filling the fermion sector is a singleton,
    # leaving a displaced free oscillator. No finite mu gives either limit at T>0.
    edge = [
        dict(
            nu=v,
            achieved=v,
            branch="saturated",
            Delta_0=0.0,
            Delta_pi=0.0,
            f_s=T * np.log1p(-np.exp(-c.omega / T)),
        )
        for v in (0.0, 1.0)
    ]
    all_states = pd.concat(
        [u, p, reflected, pd.DataFrame([charge, *edge])], ignore_index=True
    )
    # Compare to the stationary continuation used in Fig. 3, not the
    # phase-separated free-energy envelope. Keep uniform alternatives.
    all_states["selected"] = (all_states.branch != "uniform") | (
        (all_states.nu < 0.40) | (all_states.nu > 0.60)
    )
    all_states["Delta_pi_plot"] = -all_states.Delta_pi
    all_states.sort_values(["nu", "branch"]).to_csv(
        OUT / "stationary_filling.csv", index=False
    )


def draw(table):
    from matplotlib.figure import Figure
    from gaussianx import plotting

    with plotting.style():
        fig = Figure(figsize=(9.0, 6.0), layout="constrained")
        axes = fig.subplots(2, 2, sharex=True)
        for ax, name, ylabel in zip(
            axes.ravel(),
            ("Delta_0", "Delta_pi", "mu", "f_s"),
            (r"$\Delta_0/t$", r"$\Delta_\pi/t$", r"$\mu/t$", r"$f_s/t$"),
            strict=True,
        ):
            key = name if name != "Delta_pi" else "Delta_pi_plot"
            for branch in ("uniform", "mixed", "reflected", "CDW", "saturated"):
                part = table[table.branch == branch].sort_values("nu")
                if name == "mu" and branch == "saturated":
                    continue
                if branch == "uniform":
                    for _, a in part.groupby(part.nu < 0.5):
                        (line,) = ax.plot(a.nu, a[key], color=plotting.BLUE)
                elif branch in ("CDW", "saturated"):
                    (dot,) = ax.plot(part.nu, part[key], "s", ms=4, color=plotting.RUST)
                else:
                    ax.plot(part.nu, part[key], color=plotting.BLUE)
            if name == "mu":
                ax.vlines(
                    0.5,
                    table.bar_left.dropna().iat[0],
                    table.bar_right.dropna().iat[0],
                    color=plotting.GRAY,
                    lw=1.6,
                    zorder=1,
                )
                ax.annotate(
                    "Fig. 1(a) inset",
                    xy=(0.5, -5.09),
                    xytext=(0.59, -5.36),
                    color=plotting.GRAY,
                    fontsize=8,
                    arrowprops=dict(arrowstyle="-", lw=0.8, color=plotting.GRAY),
                )
            pp = table[table.pi_vertex] if name == "Delta_pi" else table
            (points,) = ax.plot(
                pp.nu,
                pp[name + "_paper"],
                "o",
                ms=3.0,
                mec=plotting.INK,
                mew=0.7,
                mfc="none",
            )
            ax.set(ylabel=ylabel, xlim=(-0.02, 1.02), xticks=[0, 0.25, 0.5, 0.75, 1])
        for a in axes[-1]:
            a.set_xlabel(r"Filling per spin $\nu$")
        fig.suptitle(
            r"Holstein model at $P$     $g/t=5,\quad \omega_b/t=10,\quad T/t=0.2$"
        )
        fig.legend(
            [line, dot, points],
            [
                "Uniform or mixed branch",
                "CDW or saturated limit",
                "Published vertices, Fig. 3",
            ],
            ncols=3,
            loc="outside lower center",
        )
        plotting.savepdf(fig, OUT / "filling_curve.pdf")


def compare():
    table = pd.read_csv(OUT / "stationary_filling.csv")
    states = table[table.selected]
    paper = pd.read_csv(OUT / "published_filling.csv")
    if len(states) != len(paper):
        raise ValueError("Missing or repeated filling.")
    common = paper.merge(
        states, on="nu", validate="one_to_one", suffixes=("_paper", "")
    )
    if len(common) != 101:
        raise ValueError("Incomplete comparison grid.")
    for name in ("mu", "f_s", "Delta_0", "Delta_pi", "mu_inset"):
        source = dict(mu_inset="mu", Delta_pi="Delta_pi_plot").get(name, name)
        reference = name if name == "mu_inset" else name + "_paper"
        common[name + "_difference"] = common[source] - common[reference]
    draw(common)
    common.to_csv(OUT / "filling_comparison.csv", index=False)
    print(
        "Maximum discrepancy between the two published mu curves:",
        (common.mu_paper - common.mu_inset).abs().max(),
    )
    print(
        common.groupby("branch")[[k for k in common if k.endswith("_difference")]]
        .agg(lambda x: x.abs().max())
        .to_string()
    )


def main(opts: Options):
    if not opts.report_only:
        c = Cut()
        with jax.enable_x64():
            run = cache_or_run(
                c, lambda _: compute(c), root=opts.root, force=opts.force
            )
            export(run.load_arrays(), c)
    compare()


if __name__ == "__main__":
    run_cli(Options, main)
