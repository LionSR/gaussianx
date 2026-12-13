"""One 50×50 anchor, two stationary branches. No temperature scan."""

from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from benchmarks.temperature import cuts
from flowngs import two_sublattice as two
from flowngs.response import implicit_jvp


@jax.jit
def tangent(x, model, T, nu):
    def residual(y, target):
        s, mu = y
        return two.constrained_residual(s, model, T, mu, target, coordinate="filling")

    return implicit_jvp(residual, x, nu, 1.0)


@jax.jit
def support(x, model, T):
    s, mu = x
    ref = two._reference(s, model.omega_b, T)
    _, A, _ = two._fields(s, model, mu, ref.rho, ref.F, ref.P)
    return jnp.linalg.eigvalsh(A).min(), jnp.linalg.eigvalsh(s.K_p).min()


def probe(solve, model, z, center, h):
    # Use the original solver for both sides, starting from the same center.
    (lo, a), (hi, b) = (solve(z, model, cuts.T0, cuts.NU + d) for d in (-h, h))
    for key in ("rho_s", "Delta_0", "Delta_pi"):
        np.testing.assert_allclose([a[key], b[key]], center[key], rtol=0, atol=0.01)
    return (hi - lo) / (2 * h), max(a["residual"], b["residual"])


def measure(repeats, f, *args):
    jax.block_until_ready(f(*args))
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        result = jax.block_until_ready(f(*args))
        samples.append(perf_counter() - start)
    return result, 1000 * np.median(samples)


def main():
    T, nu = cuts.T0, cuts.NU
    model, solve, (_, mixed, sc) = next(cuts.anchors())
    _, unpack = ravel_pytree((two.initial_state(model, 0.0), 0.0))
    print(jax.default_backend(), jax.__version__, model.hopping.shape, model.g, T, nu)
    for name, z in (("mixed", mixed), ("SC", sc)):
        s, mu = unpack(z)
        if name == "SC":
            # Restore exchange symmetry of the root only. Recheck stationarity.
            s = jax.tree.map(lambda a: (a + a[..., ::-1, ::-1]) / 2, s)
        x = s, mu
        z = np.asarray(ravel_pytree(x)[0])
        _, center = solve(z, model, T, nu)
        a, k = support(x, model, T)
        if not (center["nfev"] == 1 and a > 1e-3 and k > 1e-3):
            raise RuntimeError(f"Invalid center or support: {center}, {a=}, {k=}")
        orders = [center[key] for key in ("rho_s", "Delta_0", "Delta_pi")]
        expected = [0.214, 1.657, -0.326] if name == "mixed" else [0, 2.002, 0]
        np.testing.assert_allclose(orders, expected, atol=1e-3)

        (dx, err, ok), ms = measure(7, tangent, x, model, T, nu)
        if not ok:
            raise RuntimeError(f"{name} response failed: {err=}")
        (fd, raw), fd_ms = measure(3, probe, solve, model, z, center, cuts.H)
        fine, raw_half = probe(solve, model, z, center, cuts.H / 2)
        extrapolated = (4 * fine - fd) / 3
        v = np.asarray(ravel_pytree(dx)[0])
        rel = np.linalg.norm(v - extrapolated) / np.linalg.norm(v)
        np.testing.assert_allclose(v[-1], extrapolated[-1], rtol=1e-7)
        if not rel < 1e-6:
            raise RuntimeError(f"{name} tangent disagrees with probes: {rel=}")
        print(
            f"{name} μ={mu:.10f} raw={center['residual']:.3g} minA={a:.6g} minK={k:.6g} "
            f"dμ/dν={dx[1]:.12g} relres={err:.3g} {ms:.1f}ms "
            f"FD({cuts.H})={fd[-1]:.12g} {fd_ms:.1f}ms "
            f"FD(h/2)={fine[-1]:.12g} raw={max(raw, raw_half):.3g} "
            f"extrapolated={extrapolated[-1]:.12g} relvec={rel:.3g}"
        )


if __name__ == "__main__":
    with jax.enable_x64():
        main()
