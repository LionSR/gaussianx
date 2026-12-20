"""Independent checks of signs, branches, derivatives, limits and a short quench."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import expm
from numpy.testing import assert_allclose as close

from gaussianx import dynamics
from gaussianx.gaussian import bosons
from gaussianx.models import polaron as llp


def site_energy(d, G, k, g, ssh):
    # Integrate ψ*(x)ψ_shifted(x) in the position representation, with
    # ψ~exp[-(x-d)^T A (x-d)/4 + i p^T (x-d)/2]. e^{iQ} shifts left.
    n = len(d) // 2
    v = np.fft.ifft(np.eye(n), norm="ortho", axis=0)
    U = np.block([[v.real, -v.imag], [v.imag, v.real]])
    x, p = np.split(U @ d, 2)
    cov = U @ G @ U.T
    X = cov[:n, :n]
    A = np.linalg.solve(X, np.eye(n) - 1j * cov[:n, n:])
    B = np.roll(A, (-1, -1), axis=(0, 1))
    y, r = np.roll(x, -1), np.roll(p, -1)
    C = (A.conj() + B) / 2
    b = (A.conj() @ x + B @ y + 1j * (r - p)) / 2
    m = np.linalg.solve(C, b)
    exponent = b @ m / 2 - (x @ A.conj() @ x + y @ B @ y) / 4 + 0.5j * (p @ x - r @ y)
    logdet = np.log(np.linalg.eigvals(C)).sum() + np.linalg.slogdet(X)[1]
    overlap = np.exp(exponent - logdet / 2 - 1j * k)
    phonons = 0.5 * (d @ d + G.trace() - 2 * n) / 4
    bond = -1 + g * (m[0] - m[-1]) if ssh else -1
    return phonons + 2 * (overlap * bond).real + (0 if ssh else g * x[0])


def checks():
    n, k, g = 6, 1.12, 0.47
    I = np.eye(2 * n)
    z = np.zeros(2 * n)
    E = jax.jit(llp.energy)
    fields = jax.jit(llp.fields)
    for ssh in [False, True]:
        value, h, H = fields(z, I, k, 0.0, ssh)
        close(value, -2 * np.cos(k))
        close(llp.residue(z, I), 1)
        close(h, 0, atol=1e-14)
        close(bosons.imaginary_time_rhs(I, H), 0, atol=1e-14)
    for sign in (-1, 1):
        d = np.r_[np.full(n, -4 * sign * g / np.sqrt(n)), np.zeros(n)]
        value, h, H = fields(d, I, k, sign * g, False, 0.5, 0.0)
        close(value, -2 * g * g)
        close(llp.residue(d, I), np.exp(-4 * g * g))
        close(llp.cloud(d, I)[0], -4 * sign * g * I[0], atol=1e-14)
        close(h, 0, atol=1e-14)
        close(H, 0.5 * I, atol=1e-14)
    rng = np.random.default_rng(42)
    d, a = rng.normal(size=(2, 2 * n)) * 0.25
    B, L = rng.normal(size=(2, 2 * n, 2 * n)) * 0.12
    B += B.T
    sigma = np.roll(I, n, axis=1)
    sigma[n:] *= -1
    S = expm(sigma @ (L + L.T))
    G = S @ S.T
    for ssh in [True, False]:
        value, h, H = fields(d, G, k, g, ssh)
        close(value, site_energy(d, G, k, g, ssh), atol=1e-12)

        def perturbed(t, ssh=ssh):
            return E(d + t * a, G + t * B, k, g, ssh)

        dt = 1e-5
        close(
            (perturbed(dt) - perturbed(-dt)) / (2 * dt),
            h @ a / 2 + (H * B).sum() / 4,
            atol=1e-9,
        )
        # Dense real chart with nontrivial squeezing.
        params = rng.normal(size=n * (n + 3) // 2) * 0.24
        state = llp.stationary_state(params, ssh)
        close(
            llp.stationary_energy(params, k, g, ssh), E(*state, k, g, ssh), atol=1e-11
        )
    # sum of phases passes π: naive sqrt(det) gives the opposite sign.
    f = np.exp(2j * np.pi / 32)
    C = np.ones(32)
    C[1:8] = 100
    Z = np.zeros(64)
    G = np.diag(np.r_[C, 1 / C])
    logterms = [
        np.log(1 + (c + 1 / c - 2) * (1 - f ** (2 * i)) / 4) for i, c in enumerate(C)
    ]
    phase = sum(logterms)
    assert abs(phase.imag) > np.pi
    expected = -2 * np.exp(-phase / 2).real
    close(E(Z, G, 0.0, 0.0, False, 0.0), expected, atol=1e-13)
    print(
        "Passed free, atomic, site overlap, fields, pure chart and determinant phase checks."
    )


def quench():
    """Figs. 6–7 short-time pilot: vacuum injection, g=1. No scalar phase."""
    n = 8
    initial = jnp.zeros(2 * n), jnp.eye(2 * n)
    sigma = jnp.roll(initial[1], n, axis=1).at[n:].multiply(-1)

    def rhs(state, k, ssh):
        d, G = state
        _, h, H = llp.fields(d, G, k, 1.0, ssh)
        return sigma @ h, bosons.real_time_rhs(G, H)

    @functools.partial(jax.jit, static_argnames=("ssh", "steps"))
    def evolve(k, ssh, steps):
        dts = jnp.full((1, steps), 0.5 / steps)
        step = lambda state, dt: dynamics.rk4_step(rhs, state, dt, k, ssh)  # noqa: E731
        return dynamics.record_steps(step, initial, dts, lambda state: ())[0]

    E = jax.jit(llp.energy)
    for ssh, k in [(False, 0.0), (False, np.pi / 2), (True, 0.0), (True, 0.88)]:
        samples = []
        for steps in [20, 40]:
            d, G = evolve(k, ssh, steps)
            drift = float(abs(E(d, G, k, 1.0, ssh) + 2 * np.cos(k)))
            purity = float(bosons.purity_defect(G))
            mean, cov = llp.cloud(d, G)
            samples.append(np.r_[mean, np.diag(cov)[:n]])
        diff = np.max(abs(samples[0] - samples[1]))
        print(
            f"N=8 t=.5 {ssh=} k={k:.4g} ΔE={drift:.2g} purity error={purity:.2g} step diff={diff:.2g} max var(x)={max(samples[-1][-n:]):.6f}"
        )
        assert max(drift, purity, diff) < 2e-5


if __name__ == "__main__":
    with jax.enable_x64():
        checks()
        quench()
