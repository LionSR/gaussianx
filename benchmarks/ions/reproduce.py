"""N=48 open ion chain. Run directly; see README.md for units."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import block_diag
from numpy.testing import assert_allclose

from gaussianx import plotting
from gaussianx.gaussian import fermions
from gaussianx.models import ions


def check_states():
    K = 1.6 * jnp.eye(4) + 0.25 * ions.stiffness(4, 0.5) - 0.25 * jnp.eye(4)
    w, M, _ = ions.modes(K)
    vacuum = block_diag((M / w) @ M.T, (M * w) @ M.T)
    C = fermions.normal_covariance(jnp.diag(jnp.array([1.0, 0.0, 1.0, 0.0])))
    lam = -0.84 * jnp.linalg.inv(K)
    z = jnp.zeros(4)
    E = ions.energy(K, ions.dipolar(4), 0.42, C, lam, jnp.zeros(8), vacuum)
    E = E - w.sum() / 2
    assert_allclose(E, -0.7439494523, atol=1e-10, rtol=0)
    # Negative controls: removing the Lang-Firsov shift raises E; uniform state breaks S(pi) = 4.
    E_wrong = ions.energy(K, ions.dipolar(4), 0.42, C, jnp.zeros_like(lam), jnp.zeros(8), vacuum) - w.sum() / 2
    assert float(E_wrong - E) > 0.1
    assert_allclose(ions.phonons(w, M, C, lam, z, vacuum)[1], 0, atol=1e-14)
    assert_allclose(
        ions.structure_factor(C, jnp.array([0.0, jnp.pi])), [0.0, 4.0], atol=1e-14
    )
    C_uniform = fermions.normal_covariance(jnp.full((4, 4), 0.0) + 0.5 * jnp.eye(4))
    assert float(abs(ions.structure_factor(C_uniform, jnp.array([jnp.pi]))[0] - 4.0)) > 1.0
    print("shift", float(E))


def reproduce():
    N = 48
    xi = np.array([-3, 0, 3])
    K = ions.stiffness(N, 10.0**xi)
    w, M, g = map(np.asarray, ions.modes(K, mass=0.5))
    assert_allclose(w[:, 0], 1, atol=1e-11, rtol=0)
    assert_allclose(w[-1, -1], 91.6687221314, atol=1e-10, rtol=0)
    assert_allclose(
        (g * w[:, None, :]) @ g.mT, np.broadcast_to(np.eye(N), K.shape), atol=1e-13
    )
    # Negative controls: rescaling g breaks completeness; wrong stiffness coefficient breaks K M = M w^2.
    assert np.max(abs(((1.01 * g) * w[:, None, :]) @ (1.01 * g).mT - np.eye(N))) > 0.01
    residual = np.max(abs(K @ M - M * w[:, None, :] ** 2))
    assert residual < 1e-9
    K_wrong = np.asarray(ions.stiffness(N, 10.0**xi, coefficient=1.0))
    assert np.max(abs(K_wrong @ M - M * w[:, None, :] ** 2)) > 1.0
    print(
        "max mode residual",
        float(residual),
        "band edges",
        w[:, -1],
        "max |g|",
        abs(g).max((1, 2)),
    )
    c, offset, h = ions.displaced_terms(w, g, 1.0)
    assert_allclose(offset, -N, atol=1e-9, rtol=0)
    assert_allclose(h, -2, atol=1e-10, rtol=0)
    assert_allclose(c[:, 1:], 0, atol=1e-9)
    _, offset_wrong, _ = ions.displaced_terms(w, 1.01 * g, 1.0)
    assert np.min(abs(offset_wrong + N)) > 0.5
    beta = np.array([0.1, 0.01, 0.001])
    transverse = ions.stiffness(N, beta, coefficient=1.0)
    J = np.asarray(ions.exchange(transverse))[:, 23, 24:]
    assert (J < 0).all()
    ratio = J / J[:, :1]
    r = np.arange(1, 25)
    assert np.max(abs(ratio[1] * r**3 - 1)) < 0.1
    print("signed NN", J[:, 0], "r=2 ratios", ratio[:, 1])

    alt = np.asarray(ions.exchange(ions.stiffness(N, beta)))[:, 23, 24:]
    alt = alt / alt[:, :1]
    print("twice transverse coefficient, r=2", alt[:, 1])
    plot(xi, w, g, r, beta, ratio, alt)


@plotting.style()
def plot(xi, w, g, r, beta, ratio, alt):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10.5, 5.6))
    axes = fig.subplots(2, 3)
    dispersion, diagnostic, exchange = axes[0]
    modes = np.arange(1, w.shape[1] + 1)
    ticks = [1, 12, 24, 36, 48]
    for ax, x, f, grid in zip(axes[1], xi, w, g):
        # The second ordinate tests a plotting convention, not a frequency.
        for panel, y in ((dispersion, f), (diagnostic, (f**2 + 1) / 2)):
            (line,) = panel.semilogy(modes, y)
            panel.text(
                49,
                y[-1],
                rf"$\xi={x}$",
                color=line.get_color(),
                va="center",
                fontsize=8,
            )
        im = ax.imshow(
            grid,
            origin="lower",
            extent=(0.5, 48.5, 0.5, 48.5),
            **plotting.signed_colors(),
        )
        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set(
            title=rf"$g_{{in}}$   ·   $\xi={x}$",
            xlabel="Mode $n$",
            ylabel="Site $i$",
            xticks=ticks,
            yticks=ticks,
        )
    for ax in (dispersion, diagnostic):
        ax.set(xlabel="Mode $n$", xticks=ticks, xlim=(1, 59))
    dispersion.set(title="Longitudinal modes   ·   S13", ylabel=r"$\Omega_n/\omega_z$")
    diagnostic.set(title=r"Diagnostic   ·   $I+\beta L$", ylabel="Eigenvalue")
    for b, y, other in zip(beta, ratio, alt):
        (line,) = exchange.semilogy(r, y, "o-", ms=2.5, label=rf"$\beta_\perp={b}$")
        exchange.semilogy(r, other, "--", color=line.get_color())
    exchange.semilogy(
        r, r.astype(float) ** -3, ":", color=plotting.GRAY, label=r"$r^{-3}$"
    )
    exchange.legend(loc="upper right")
    exchange.text(
        0.04,
        0.05,
        r"Dashed: $2\beta_\perp$",
        color=plotting.GRAY,
        transform=exchange.transAxes,
        fontsize=8,
    )
    exchange.set(
        xlabel="Distance $r$",
        ylabel="$J(r)/J(1)$",
        title="Exchange from site 24   ·   S1",
        xticks=[1, 6, 12, 18, 24],
    )
    plotting.savefig(fig, Path(__file__).with_name("free.pdf"))


if __name__ == "__main__":
    with jax.enable_x64():
        reproduce()
        check_states()
