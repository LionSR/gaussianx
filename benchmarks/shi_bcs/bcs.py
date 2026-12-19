"""Shi, Demler & Cirac Fig. 2: fixed-T Gaussian flow, ITVM and BCS. t = 1."""

from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from gaussianx import plotting, solvers
from gaussianx.dynamics import rk4_step, singlet_covariance, singlet_rhs
from gaussianx.gaussian.fermions import mode_entropy
from gaussianx.experiment import Config, cache_or_run, run_cli

OUT = Path(__file__).resolve().parent
U = -2.0


def lattice(L=50):
    """Group degenerate signed energies; each block counts one k, not half the BZ."""
    if L % 2:
        raise ValueError("half-filling symmetry requires even L")
    # Reflect to the first quadrant before evaluating cospi. Append the
    # particle-hole partners explicitly, so all 2L-2 zero modes are exact.
    k = np.arange(L // 2)
    c = 2 * np.asarray(jax.lax.cospi(2 * np.minimum(k, L // 2 - k) / L))
    c = np.r_[c, -c]
    xi, count = np.unique(np.add.outer(c, c), return_counts=True)
    return xi, count / L**2


def continuum(n=128):
    # Even integrands: positive half of square-lattice DOS, xi = 4 x^4.
    # Gauss–Legendre rule from the Jacobi matrix of the recurrence.
    k = jnp.arange(1, n)
    off = k / jnp.sqrt(4 * k**2 - 1)
    x, vectors = jnp.linalg.eigh(jnp.diag(off, 1) + jnp.diag(off, -1))
    x, w = (1 + x) / 2, 2 * vectors[0] ** 2
    # Complete elliptic integral K(1 − x⁸) = π / 2 AGM(1, x⁴), whose mean
    # converges quadratically from any x⁴ above the smallest float.
    a, b = jnp.ones_like(x), x**4
    for _ in range(12):
        a, b = (a + b) / 2, jnp.sqrt(a * b)
    return 4 * x**4, w * 4 * x**3 / (jnp.pi * a)


def instability(T, grid, gap=0.0):
    xi, w = grid
    E = jnp.hypot(xi, gap)
    safe = jnp.where(E > 0, E, 1.0)
    # The zero-energy limit of tanh(E / 2T) / (2E) is 1 / (4T).
    response = jnp.where(E > 0, jnp.tanh(safe / (2 * T)) / (2 * safe), 0.25 / T)
    return -U * (w @ response) - 1


@jax.jit
@partial(jax.vmap, in_axes=(0, None))
def bcs(T, grid):
    """Independent equilibrium reference: scalar gap equation and BdG potential.

    Return the columns (gap, f) for a vector of temperatures.
    """
    xi, w = grid
    d, _, _ = solvers.bracketed(lambda d: instability(T, grid, d), 0.0, 2.0, xtol=1e-14)
    d = jnp.where(instability(T, grid) > 0, d, 0.0)
    E = jnp.hypot(xi, d)
    thermal = w @ jnp.log1p(jnp.exp(-E / jnp.where(T > 0, T, 1.0)))
    return jnp.stack([d, U / 4 - d * d / U - w @ E - 2 * T * thermal])


def rhs(q, xi, w, T, eps=0.0, U0=U):
    """SM45 in logit coordinates. eps multiplies pair creation + h.c."""
    s, (x, _) = singlet_covariance(q)
    Delta = eps - U0 / 2 * (w @ x)
    return singlet_rhs(q, s, Delta, xi, T)


def observe(q, xi, w, T, U0=U):
    s, (x, z) = singlet_covariance(q)
    pair = -0.5 * (w @ x)
    density = 1 - w @ z
    energy = -w @ (xi * z) + U0 * (0.25 + pair**2)
    entropy = 2 * (w @ mode_entropy(2 * s))
    return jnp.array([abs(U0 * pair), energy - T * entropy, entropy, density])


def speed(q, xi, w, T):
    # Evaluate the covariance equation itself, not the speed of the logits.
    _, r = singlet_covariance(q)
    d = -U / 2 * (w @ r[0])
    a = jnp.stack([jnp.full_like(xi, d), xi]) - 2 * T * q
    dr = (1 + jnp.sum(r * r, axis=0)) * a - 2 * jnp.sum(r * a, axis=0) * r
    return jnp.max(jnp.linalg.norm(dr, axis=0))


def relax(T, xi, w, seed=0.1, dt=0.2, tol=1e-12, max_steps=200_000):
    """Require stationarity; a zero seed still selects the unpaired branch."""
    row = _relax(T, xi, w, seed, dt, tol, max_steps)
    if not float(row[5]) <= tol:
        raise RuntimeError(
            f"T={T}: covariance flow failed, residual={float(row[5]):.3g}"
        )
    return row


@jax.jit
def _relax(T, xi, w, seed, dt, tol, max_steps):
    q = jnp.stack([jnp.full_like(xi, seed), jnp.zeros_like(xi)])

    def advance(state):
        q, i, f, rise = state
        q = rk4_step(rhs, q, dt, xi, w, T)
        new = observe(q, xi, w, T)[1]
        return q, i + 1, new, jnp.maximum(rise, new - f)

    def running(state):
        q, i, *_ = state
        return (i < max_steps) & (speed(q, xi, w, T) > tol)

    q, i, _, rise = jax.lax.while_loop(
        running, advance, (q, 0, observe(q, xi, w, T)[1], 0.0)
    )
    return jnp.r_[observe(q, xi, w, T), i * dt, speed(q, xi, w, T), rise]


@jax.jit
def imaginary(temps, xi, w, eps, dt=0.05, U0=U):
    """One cooling trajectory per source. Input temperatures positive, descending."""
    tau = 0.5 / temps
    intervals = jnp.diff(tau, prepend=0.0)

    def segment(q, data):
        duration, T = data
        n = jnp.ceil(duration / dt).astype(int)
        q = jax.lax.fori_loop(
            0, n, lambda _, q: rk4_step(rhs, q, duration / n, xi, w, 0.0, eps, U0), q
        )
        return q, observe(q, xi, w, T, U0)

    return jax.lax.scan(segment, jnp.zeros((2, len(xi))), (intervals, temps))


@plotting.style()
def plot(table, paper):
    from matplotlib.figure import Figure

    def curve(name):
        return table[table.method == name][["gap", "f"]].to_numpy()

    flow, limited = curve("FEFVM"), curve("finite50")
    it = [curve(name) for name in ("ITVM1e-8", "ITVM1e-12")]
    T = table.loc[table.method == "FEFVM", "T"].to_numpy()
    T_it = table.loc[table.method == "ITVM1e-8", "T"].to_numpy()
    bulk = continuum()
    fig = Figure(figsize=(9.5, 4.45))
    a, b = fig.subplots(1, 2)
    t = np.unique(np.r_[np.linspace(0, 0.3, 601), np.linspace(0.205, 0.206, 101)])
    ref = bcs(t, bulk)

    def comparison(ax, i):
        shift = i * U / 4
        (line,) = ax.plot(t, ref[:, i] - shift, color=plotting.BLUE)
        (markers,) = ax.plot(
            T, flow[:, i] - shift, "o", color=plotting.RUST, mfc="white"
        )
        return line, markers

    for i, ax in enumerate((a, b)):
        line, markers = comparison(ax, i)
        ax.set(xlim=(-0.004, 0.304), xticks=[0, 0.1, 0.2, 0.3], xlabel="$T/t$")
        shift = i * U / 4
        small = ax.inset_axes([0.14, 0.17, 0.41, 0.41])
        (l1,) = small.plot(T_it, it[0][:, i] - shift, "--", color=plotting.INK)
        (l2,) = small.plot(T_it, it[1][:, i] - shift, color=plotting.BLUE, zorder=1)
        small.set(
            xlim=(0, 0.05),
            xticks=[0, 0.02, 0.04],
            ylim=[(-0.02, 0.4), (-1.64, -1.62)][i],
            yticks=[[0, 0.2, 0.4], [-1.64, -1.63, -1.62]][i],
        )
        small.xaxis.set_major_formatter("{x:g}")
        small.tick_params(labelsize=7, length=2, pad=3)
        small.text(
            0.98,
            0.86 if not i else 0.12,
            "ITVM",
            transform=small.transAxes,
            ha="right",
            va="center",
            fontsize=8,
        )
    a.set(
        title="Pairing gap",
        ylabel=r"$|\Delta_s|/t$",
        ylim=(-0.012, 0.405),
        yticks=np.arange(5) / 10,
    )
    b.set(
        title="Free energy per site",
        ylabel="$(f-U/4)/t$",
        ylim=(-1.70, -1.63),
        yticks=[-1.70, -1.68, -1.66, -1.64],
    )
    physical = b.secondary_yaxis(
        "right", functions=(lambda y: y + U / 4, lambda y: y - U / 4)
    )
    physical.spines["right"].set_visible(True)
    physical.set(ylabel="Physical $f/t$", yticks=[-2.20, -2.18, -2.16, -2.14])
    zoom = a.inset_axes([0.726, 0.61, 0.254, 0.35])
    comparison(zoom, 0)
    published = paper[(paper.method == "FEFVM") & (paper.quantity == "gap")]
    (stop,) = zoom.plot(T, limited[:, 0], color=plotting.TEAL, lw=1.35)
    (original,) = zoom.plot(
        published["T"], published.reference, "x", color=plotting.INK, ms=5
    )
    zoom.set(
        xlim=(0.198, 0.222), ylim=(-0.01, 0.118), xticks=[0.20, 0.22], yticks=[0, 0.10]
    )
    zoom.tick_params(labelsize=7, length=2, pad=2)
    fig.legend(
        [line, markers, stop, original, l1, l2],
        [
            r"BCS $L\to\infty$",
            "Converged $L=50$",
            r"Flow at $\tau=200$ (inset)",
            "Published gap (inset)",
            r"ITVM $\epsilon=10^{-8}$",
            r"ITVM $\epsilon=10^{-12}$",
        ],
        ncols=3,
        loc="outside lower center",
    )
    fig.suptitle(
        r"Half-filled square lattice   ·   $U/t=-2$   ·   periodic $50\times50$"
    )
    plotting.savepdf(fig, OUT / "fig2.pdf")


class Calculation(Config):
    size: int = 50
    quadrature: int = 128
    seed: float = 0.1
    dt: float = 0.2
    tol: float = 1e-12
    max_steps: int = 200000
    finite_seed: float = 0.2125
    finite_steps: int = 1000
    cooling_dt: float = 0.05


class Options(Config):
    root: Path = Path("runs/hubbard_bcs")
    force: bool = False
    report_only: bool = False


@jax.jit
def relax_all(temps, grid, seed, dt, tol, steps):
    """Evolve independently at each fixed temperature."""
    return jax.lax.map(lambda t: _relax(t, *grid, seed, dt, tol, steps), temps)


@jax.jit
def sensitivity(temps, grid, seeds, dt):
    """Save gap trajectories at multiples of 50 steps from each seed."""
    xi, w = grid

    def one(s, T):
        def advance(q, _):
            q = jax.lax.fori_loop(0, 50, lambda _, q: rk4_step(rhs, q, dt, xi, w, T), q)
            _, (x, _) = singlet_covariance(q)
            return q, -U * (w @ x) / 2

        q0 = jnp.stack([jnp.full_like(xi, s), jnp.zeros_like(xi)])
        return jax.lax.scan(advance, q0, None, length=30)[1]

    return jax.vmap(jax.vmap(one, in_axes=(None, 0)), in_axes=(0, None))(seeds, temps)


def compute(c: Calculation):
    grid, bulk = lattice(c.size), continuum(c.quadrature)
    # Even functions suffice for the gap equation. To measure the filling
    # during the bulk flow we restore the negative-energy partners as well.
    x, w = bulk
    signed = (jnp.r_[x, -x], jnp.r_[w, w] / 2)
    T = np.arange(61) / 200
    T_it = np.r_[T[T > 0.05][::-1], np.arange(500, 9, -1) / 10000]
    a = dict(T=T, T_it=T_it, BCS50=bcs(T, grid), BCSbulk=bcs(T, bulk))
    a["FEFVM"] = relax_all(T, grid, c.seed, c.dt, c.tol, c.max_steps)
    if not np.max(a["FEFVM"][:, 5]) <= c.tol:
        raise ArithmeticError("At least one fixed-temperature flow failed to converge.")

    for name, g in (("finite50", grid), ("finiteBulk", signed)):
        for more, factor in (("", 1), ("_refined", 2)):
            a[name + more] = relax_all(
                T, g, c.finite_seed, c.dt / factor, -1.0, c.finite_steps * factor
            )
    for name, eps in (("ITVM1e-8", 1e-8), ("ITVM1e-12", 1e-12)):
        a[name] = imaginary(T_it, *grid, eps, c.cooling_dt)[1]
        a[name + "_refined"] = imaginary(T_it, *grid, eps, c.cooling_dt / 2)[1]
    a["seeds"] = np.r_[
        0.03, 0.05, 0.1, 0.15, 0.1875, np.arange(80, 91) / 400, 0.25, 0.3, 0.5, 1.0, 2.0
    ]
    a["times"] = 50 * c.dt * np.arange(1, 31)
    a["near"] = T[39:47]
    a["trial"] = sensitivity(a["near"], grid, a["seeds"], c.dt)
    a = {name: np.asarray(x) for name, x in a.items()}
    for name, y in a.items():
        if not np.isfinite(y).all():
            raise ArithmeticError(f"Nonfinite {name} series.")
        if y.ndim == 2 and y.shape[1] >= 4 and np.max(np.abs(y[:, 3] - 1)) > 1e-12:
            raise ArithmeticError(f"Half filling lost for {name}.")
        if y.ndim == 2 and y.shape[1] == 7 and y[:, 6].max() > 1e-13:
            raise ArithmeticError(f"Free energy increased for {name}.")
    tc = {
        name: float(solvers.zero(instability, 0.01, 0.5, g, xtol=2e-12)[0])
        for name, g in (("tc50", grid), ("tc_bulk", bulk))
    }
    return tc, a


def export(a):
    cols = ["gap", "f", "entropy", "density", "tau", "max_rdot", "max_df"]
    curves = [
        "FEFVM",
        "BCS50",
        "BCSbulk",
        "ITVM1e-8",
        "ITVM1e-12",
        "finite50",
        "finiteBulk",
    ]
    curves += [name + "_refined" for name in curves[3:]]
    table = pd.concat(
        pd.DataFrame(a[name], columns=cols[: a[name].shape[1]]).assign(
            method=name, T=a["T_it"] if name.startswith("ITVM") else a["T"]
        )
        for name in curves
    ).assign(f_shifted=lambda t: t["f"] - U / 4)
    table[["method", "T", "gap", "f", "f_shifted", *cols[2:]]].to_csv(
        OUT / "fig2.csv", index=False, lineterminator="\n"
    )
    i, j, k = np.indices(a["trial"].shape).reshape(3, -1)
    pd.DataFrame(
        dict(
            seed=a["seeds"][i],
            T=a["near"][j],
            tau=a["times"][k],
            gap=a["trial"].ravel(),
        )
    ).to_csv(OUT / "finite_time.csv", index=False)


def compare():
    table = pd.read_csv(OUT / "fig2.csv")
    paper = pd.read_csv(OUT / "published_fig2.csv")
    long = table.melt(
        id_vars=["method", "T"],
        value_vars=["gap", "f_shifted"],
        var_name="quantity",
        value_name="value",
    )
    key = ["method", "T", "quantity"]
    data = paper.merge(long, on=key, how="left", validate="many_to_one")
    alternatives = long[long.method.isin(["finite50", "finiteBulk"])].copy()
    alternatives["method"] = alternatives.method.map(
        {"finite50": "FEFVM", "finiteBulk": "BCSbulk"}
    )
    data = data.merge(
        alternatives.rename(columns={"value": "finite"}),
        on=key,
        how="left",
        validate="many_to_one",
    )
    if (
        data.value.isna().any()
        or data.loc[data.method.isin(["FEFVM", "BCSbulk"]), "finite"].isna().any()
    ):
        raise ValueError("Missing comparison.")
    data["error"] = data.value - data.reference
    data["within"] = data.error.abs() <= data.dy
    data["finite_error"] = data.finite - data.reference
    data["finite_within"] = (data.finite_error.abs() <= data.dy).where(
        data.finite.notna()
    )
    data.to_csv(OUT / "comparison.csv", index=False)
    print(
        data.groupby(["method", "quantity", "shape"]).agg(
            n=("within", "size"),
            baseline=("within", "sum"),
            finite=("finite_within", "sum"),
        )
    )
    trials = pd.read_csv(OUT / "finite_time.csv")
    ref = paper[(paper.method == "FEFVM") & (paper.quantity == "gap")]
    fits = trials.merge(ref[["T", "reference", "dy"]], on="T", validate="many_to_one")
    fits["error"] = (fits.gap - fits.reference).abs()
    fits["inside"] = fits.error <= fits.dy
    score = fits.groupby(["seed", "tau"]).agg(
        max_error=("error", "max"), inside=("inside", "sum")
    )
    print(score.nsmallest(3, "max_error"))
    return table, paper


@jax.enable_x64()
def main(opts: Options):
    if not opts.report_only:
        c = Calculation()
        run = cache_or_run(c, lambda _: compute(c), root=opts.root, force=opts.force)
        print(run.metrics)
        export(run.load_arrays())
    table, paper = compare()
    plot(table, paper)


if __name__ == "__main__":
    run_cli(Options, main)
