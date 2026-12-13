"""N=48 open ion chain. Run directly; see README.md for units."""

from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from numpy.testing import assert_allclose
from scipy.linalg import block_diag

from flowngs import ions


def check_states():
    # Singular parity with finite bordered value and derivative.
    def insertion(a):
        C = jnp.array([[0.5, a, 0.0], [a, 0.5, 0.15], [0.0, 0.15, 0.5]])
        return ions.string_hopping(C)[0, 2]

    assert_allclose(jax.value_and_grad(insertion)(0.2), [0.06, 0.30])
    v = jnp.array([0.5, jnp.sqrt(0.5), 0.5])
    C = jnp.outer(v, v)
    assert_allclose(
        ions.string_hopping(jnp.stack([C, jnp.eye(3) - C]))[:, 0, 2], [0.25, 0.25]
    )

    # Independent Gaussian parity generating function at nonsingular overlap.
    rng = np.random.default_rng(42)
    Q = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    C = (Q * np.linspace(0.08, 0.89, 6)) @ Q.T
    actual = np.asarray(ions.string_hopping(jnp.array(C)))
    expected = C.copy()
    for i, j in zip(*np.triu_indices(6, 1)):
        sign = np.ones(6)
        sign[i + 1 : j] = -1
        A = np.eye(6) + (sign[:, None] - 1) * C
        expected[i, j] = expected[j, i] = (
            np.linalg.det(A) * (C @ np.linalg.inv(A))[i, j]
        )
    assert_allclose(actual, expected, atol=2e-15)
    print("string max error", np.max(abs(actual - expected)))

    K = 1.6 * jnp.eye(4) + 0.25 * ions.stiffness(4, 0.5) - 0.25 * jnp.eye(4)
    w, M, _ = ions.modes(K)
    vacuum = block_diag((M / w) @ M.T, (M * w) @ M.T)
    n = jnp.array([1.0, 0.0, 1.0, 0.0])
    C = jnp.diag(n)
    lam = -0.84 * jnp.linalg.inv(K)
    z = jnp.zeros(4)
    E = ions.energy(K, ions.dipolar(4), 0.42, C, lam, z, vacuum) - w.sum() / 2
    assert_allclose(E, -0.7439494523, atol=1e-10, rtol=0)
    assert_allclose(ions.phonons(w, M, C, lam, z, vacuum)[1], 0, atol=1e-14)
    assert_allclose(
        ions.structure_factor(C, jnp.array([0.0, jnp.pi])), [0.0, 4.0], atol=1e-14
    )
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
    residual = np.max(abs(K @ M - M * w[:, None, :] ** 2))
    assert residual < 1e-9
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
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.7), layout="constrained")
    dispersion, diagnostic, exchange = axes[0]
    for a, x, f, grid in zip(axes[1], xi, w, g):
        dispersion.semilogy(np.arange(1, N + 1), f, label=rf"$\xi={x}$")
        # Test a possible plotting convention, not a physical frequency.
        diagnostic.semilogy(np.arange(1, N + 1), (f**2 + 1) / 2)
        scale = np.max(abs(grid))
        im = a.imshow(
            grid,
            origin="lower",
            extent=(0.5, 48.5, 0.5, 48.5),
            cmap="RdBu_r",
            vmin=-scale,
            vmax=scale,
        )
        fig.colorbar(im, ax=a, shrink=0.8)
        a.set(title=rf"$g_{{in}},\quad \xi={x}$", xlabel="mode n", ylabel="site i")
    dispersion.set(xlabel="mode n", ylabel=r"$\Omega_n/\omega_z$", title="1(b) · S13")
    dispersion.legend()
    diagnostic.set(xlabel="mode n", ylabel="eigenvalue", title="Diagnostic: I + β L")
    for b, y, other in zip(beta, ratio, alt):
        exchange.semilogy(r, y, "o-", ms=3, label=rf"$\beta_\perp={b}$")
        exchange.semilogy(r, other, "--", color=exchange.lines[-1].get_color())
    exchange.semilogy(r, r.astype(float) ** -3, "k--", label=r"$r^{-3}$")
    exchange.legend(fontsize=8)
    exchange.set(xlabel="distance r", ylabel="J(r)/J(1)", title="S1 · site 24")
    fig.savefig(Path(__file__).with_name("free.pdf"), metadata={"CreationDate": None})


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    reproduce()
    check_states()
