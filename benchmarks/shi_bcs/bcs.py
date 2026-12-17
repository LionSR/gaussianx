"""Shi, Demler & Cirac Fig. 2: fixed-T Gaussian flow, ITVM and BCS. t = 1."""

from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from vargaussx import plotting, solvers
from vargaussx.dynamics import rk4_step, singlet_covariance, singlet_rhs
from vargaussx.gaussian.fermions import mode_entropy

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
def plot(T, flow, T_it, it, bulk):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9.5, 4.1))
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
    zoom = a.inset_axes([0.75, 0.65, 0.23, 0.31])
    comparison(zoom, 0)
    # Approximate vector marker centers (source Fig. 2a), for comparison only.
    (original,) = zoom.plot(
        [0.200, 0.205, 0.210, 0.215, 0.220],
        [0.106834, 0.053950, 0.013821, 0.002434, 0.000388],
        "x",
        color=plotting.INK,
        ms=5,
    )
    zoom.set(
        xlim=(0.198, 0.222), ylim=(-0.01, 0.118), xticks=[0.20, 0.22], yticks=[0, 0.10]
    )
    zoom.tick_params(labelsize=7, length=2, pad=2)
    fig.legend(
        [line, markers, original, l1, l2],
        [
            r"BCS $L\to\infty$",
            "FEFVM $L=50$",
            "Paper (zoom)",
            r"ITVM $\epsilon=10^{-8}$",
            r"ITVM $\epsilon=10^{-12}$",
        ],
        ncols=5,
        loc="outside lower center",
    )
    fig.suptitle(
        r"Half-filled square lattice   ·   $U/t=-2$   ·   periodic $50\times50$"
    )
    plotting.savepdf(fig, OUT / "fig2.pdf")


@jax.enable_x64()
def main():
    grid, bulk = lattice(), continuum()
    T = np.arange(61) / 200
    flow = np.array([relax(t, *grid) for t in T])
    finite, limit = (np.asarray(bcs(T, g)) for g in (grid, bulk))
    T_it = np.r_[T[T > 0.05][::-1], np.arange(500, 9, -1) / 10000]
    it = [np.asarray(imaginary(T_it, *grid, eps)[1]) for eps in (1e-8, 1e-12)]
    if not (np.isfinite(flow).all() and flow[:, 6].max() < 1e-13):
        raise RuntimeError("fixed-T integration failed")
    for name, g, zero in [("L=50", grid, finite[0]), ("bulk", bulk, limit[0])]:
        Tc, _, _ = solvers.zero(instability, 0.01, 0.5, g, xtol=2e-12)
        print(name, "Tc", Tc, "gap(0), f(0)", *zero)
    print("max errors vs BCS L=50 (gap,f)", np.max(abs(flow[:, :2] - finite), axis=0))
    print("max finite-size differences", np.max(abs(limit - finite), axis=0))
    print("max speed, f increase", *flow[:, 5:].max(axis=0))
    # Each method fills a leading part of these columns; the rest stay blank.
    columns = ["gap", "f", "entropy", "density", "tau", "max_rdot", "max_df"]
    table = pd.concat(
        pd.DataFrame(result, columns=columns[: result.shape[1]]).assign(
            method=name, T=ts
        )
        for name, ts, result in [
            ("FEFVM", T, flow),
            ("BCS50", T, finite),
            ("BCSbulk", T, limit),
            ("ITVM1e-8", T_it, it[0]),
            ("ITVM1e-12", T_it, it[1]),
        ]
    ).assign(f_shifted=lambda t: t["f"] - U / 4)
    table[["method", "T", "gap", "f", "f_shifted", *columns[2:]]].to_csv(
        OUT / "fig2.csv", index=False, lineterminator="\n"
    )
    plot(T, flow, T_it, it, bulk)


if __name__ == "__main__":
    main()
