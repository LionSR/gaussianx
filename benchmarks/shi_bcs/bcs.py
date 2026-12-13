"""Shi, Demler & Cirac Fig. 2: fixed-T Gaussian flow, ITVM and BCS. t = 1."""

import csv
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq
from scipy.special import ellipkm1, roots_legendre

from flowngs.fermions import mode_entropy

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
    x, w = roots_legendre(n)
    x = (1 + x) / 2
    return 4 * x**4, w * 8 * x**3 * ellipkm1(x**8) / np.pi**2


def instability(T, grid, gap=0.0):
    xi, w = grid
    E = np.hypot(xi, gap)
    occupation = np.ones_like(E) if T == 0 else np.tanh(E / (2 * T))
    # The zero-energy limit of tanh(E / 2T) / (2E) is 1 / (4T).
    response = np.full_like(E, 0.25 / T if T else np.inf)
    np.divide(occupation, 2 * E, where=E > 0, out=response)
    return -U * (w @ response) - 1


def bcs(T, grid):
    """Independent equilibrium reference: scalar gap equation and BdG potential."""
    xi, w = grid
    d = (
        brentq(lambda d: instability(T, grid, d), 0, 2, xtol=1e-14)
        if instability(T, grid) > 0
        else 0.0
    )
    E = np.hypot(xi, d)
    f = U / 4 - d * d / U - w @ E
    if T:
        f -= 2 * T * (w @ np.log1p(np.exp(-E / T)))
    return d, f


def unpack(q):
    """Return s=|q| and r=q tanh(s)/s, including dr/dq=I at q=0."""
    s2 = jnp.sum(q * q, axis=0)
    # Mask before sqrt: the singular derivative would leak into the pullback.
    safe = jnp.sqrt(jnp.where(s2 == 0, 1.0, s2))
    scale = jnp.where(s2 == 0, 1.0, jnp.tanh(safe) / safe)
    return jnp.where(s2 == 0, 0.0, safe), scale * q


def rhs(q, xi, w, T, eps=0.0, U0=U):
    """SM45 in logit coordinates. eps multiplies pair creation + h.c."""
    s, (x, _) = unpack(q)
    d = eps - U0 / 2 * (w @ x)
    # Extra transverse mobility (2s coth(2s) - 1) / s², times q_perp q_perp^T.
    a = jnp.where(s == 0, 1.0, s)
    transverse = jnp.where(s == 0, 4 / 3, (2 * a / jnp.tanh(2 * a) - 1) / a**2)
    cross = transverse * (d * q[1] - xi * q[0])
    return jnp.stack([d + cross * q[1], xi - cross * q[0]]) - 2 * T * q


def step(q, dt, *args):
    k1 = rhs(q, *args)
    k2 = rhs(q + dt / 2 * k1, *args)
    k3 = rhs(q + dt / 2 * k2, *args)
    k4 = rhs(q + dt * k3, *args)
    return q + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def observe(q, xi, w, T, U0=U):
    s, (x, z) = unpack(q)
    pair = -0.5 * (w @ x)
    density = 1 - w @ z
    energy = -w @ (xi * z) + U0 * (0.25 + pair**2)
    entropy = 2 * (w @ mode_entropy(2 * s))
    return jnp.array([abs(U0 * pair), energy - T * entropy, entropy, density])


def speed(q, xi, w, T):
    # Evaluate the covariance equation itself, not the speed of the logits.
    _, r = unpack(q)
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
        q = step(q, dt, xi, w, T)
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
            0, n, lambda _, q: step(q, duration / n, xi, w, 0.0, eps, U0), q
        )
        return q, observe(q, xi, w, T, U0)

    return jax.lax.scan(segment, jnp.zeros((2, len(xi))), (intervals, temps))


def plot(T, flow, T_it, it, bulk):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "axes.unicode_minus": True,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.1))
    fig.subplots_adjust(left=0.077, right=0.916, bottom=0.245, top=0.88, wspace=0.28)
    t = np.unique(np.r_[np.linspace(0, 0.3, 601), np.linspace(0.205, 0.206, 101)])
    ref = np.array([bcs(v, bulk) for v in t])
    for i, ax in enumerate(axes):
        shift = i * U / 4
        (line,) = ax.plot(t, ref[:, i] - shift, color="#223e56", lw=1.5)
        (markers,) = ax.plot(
            T, flow[:, i] - shift, "o", ms=4, color="#ca3c23", mfc="white", mew=1
        )
        ax.set(xlim=(-0.003, 0.304), xticks=[0, 0.1, 0.2, 0.3], xlabel="$T/t$")
        ax.set_title(
            ["(a)   Pairing gap", "(b)   Free energy per site"][i],
            loc="left",
            weight="bold",
        )
        ax.grid(axis="y", color=".92", linewidth=0.6)
        small = ax.inset_axes([0.13, 0.16, 0.43, 0.43])
        (l1,) = small.plot(T_it, it[0][:, i] - shift, "--", color=".12", lw=1.2)
        (l2,) = small.plot(T_it, it[1][:, i] - shift, color="#008171", lw=1.3, zorder=1)
        small.set(
            xlim=(0, 0.05),
            xticks=[0, 0.02, 0.04],
            ylim=[(-0.008, 0.4), (-1.64, -1.62)][i],
            yticks=[[0, 0.2, 0.4], [-1.64, -1.63, -1.62]][i],
        )
        small.tick_params(labelsize=7, length=2, pad=2)
        small.text(
            0.98,
            0.93 if not i else 0.17,
            "ITVM",
            transform=small.transAxes,
            ha="right",
            va="top",
            fontsize=8,
        )
    a, b = axes
    a.set(ylabel=r"$|\Delta_s|/t$", ylim=(-0.01, 0.405), yticks=np.arange(5) / 10)
    b.set(
        ylabel="$(f-U/4)/t$", ylim=(-1.70, -1.63), yticks=[-1.70, -1.68, -1.66, -1.64]
    )
    physical = b.secondary_yaxis(
        "right", functions=(lambda y: y + U / 4, lambda y: y - U / 4)
    )
    physical.spines["right"].set_visible(True)
    physical.set(ylabel="Physical $f/t$", yticks=[-2.20, -2.18, -2.16, -2.14])
    zoom = a.inset_axes([0.739, 0.665, 0.25, 0.31])
    zoom.plot(t, ref[:, 0], color=line.get_color(), lw=1)
    zoom.plot(T, flow[:, 0], "o", ms=4, color=markers.get_color(), mfc="white")
    # Approximate vector marker centers (source Fig. 2a), for comparison only.
    (original,) = zoom.plot(
        [0.200, 0.205, 0.210, 0.215, 0.220],
        [0.106834, 0.053950, 0.013821, 0.002434, 0.000388],
        "x",
        color="#8645aa",
        ms=5,
        mew=1.2,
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
            r"ITVM $10^{-8}$",
            r"ITVM $10^{-12}$",
        ],
        ncols=5,
        loc="lower center",
        frameon=False,
        bbox_to_anchor=(0.5, 0.012),
    )
    fig.suptitle(
        r"Half-filled square lattice   /   $U/t=-2$   /   periodic $50\times50$",
        fontsize=10,
    )
    fig.savefig(OUT / "fig2.pdf", metadata={"CreationDate": None})
    plt.close(fig)


@jax.enable_x64()
def main():
    grid, bulk = lattice(), continuum()
    T = np.arange(61) / 200
    flow = np.array([relax(t, *grid) for t in T])
    finite, limit = (np.array([bcs(t, g) for t in T]) for g in (grid, bulk))
    T_it = np.r_[T[T > 0.05][::-1], np.arange(500, 9, -1) / 10000]
    it = [np.asarray(imaginary(T_it, *grid, eps)[1]) for eps in (1e-8, 1e-12)]
    if not (np.isfinite(flow).all() and flow[:, 6].max() < 1e-13):
        raise RuntimeError("fixed-T integration failed")
    for name, g in [("L=50", grid), ("bulk", bulk)]:
        print(
            name,
            "Tc",
            brentq(instability, 0.01, 0.5, args=(g,)),
            "gap(0), f(0)",
            *bcs(0, g),
        )
    print("max errors vs BCS L=50 (gap,f)", np.max(abs(flow[:, :2] - finite), axis=0))
    print("max finite-size differences", np.max(abs(limit - finite), axis=0))
    print("max speed, f increase", *flow[:, 5:].max(axis=0))
    with (OUT / "fig2.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "method",
                "T",
                "gap",
                "f",
                "f_shifted",
                "entropy",
                "density",
                "tau",
                "max_rdot",
                "max_df",
            ]
        )
        for name, ts, result in [
            ("FEFVM", T, flow),
            ("BCS50", T, finite),
            ("BCSbulk", T, limit),
            ("ITVM1e-8", T_it, it[0]),
            ("ITVM1e-12", T_it, it[1]),
        ]:
            for t, (gap, free, *other) in zip(ts, result):
                row = [name, t, gap, free, free - U / 4, *other]
                writer.writerow(row + [""] * (10 - len(row)))
    plot(T, flow, T_it, it, bulk)


if __name__ == "__main__":
    main()
