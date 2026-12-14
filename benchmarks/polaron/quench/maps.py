"""Vacuum-injection maps of 1707.05902v1 Figs. 6–7: conditional phonon moments."""

from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import tyro

from flowngs import driver, operator, vqs
from flowngs.models import polaron as llp

CASES = {
    "fig6_k0": operator.Polaron(0.0, 1.0),
    "fig6_khalfpi": operator.Polaron(np.pi / 2, 1.0),
    "fig7_k0": operator.Polaron(0.0, 1.0, ssh=True),
    "fig7_k088": operator.Polaron(0.88, 1.0, ssh=True),
}


class Samples(NamedTuple):
    """Site profiles at d=0,…,N−1 around the electron and scalar monitors."""

    x: jax.Array
    p: jax.Array
    var_x: jax.Array
    C: jax.Array
    energy: jax.Array
    purity: jax.Array
    least_eigenvalue: jax.Array


def measure(ket, H, initial):
    state = ket.state
    n = state.Delta_R.size // 2
    G = state.Gamma_b
    mean, cov = llp.cloud(state.Delta_R, G)
    sigma = jnp.kron(jnp.array([[0, 1], [-1, 0]]), jnp.eye(n))
    return Samples(
        mean[:n],
        mean[n:],
        jnp.diag(cov)[:n],
        initial.overlap(ket),
        state.expect(H),
        jnp.max(abs(G @ sigma @ G - sigma)),
        jnp.linalg.eigvalsh(G)[0],
    )


def evolve(H, n: int, duration: float, spacing: float, step: float) -> Samples:
    """RK4 from the phonon vacuum, sampled every `spacing` including both ends."""
    stride, count = round(spacing / step), round(duration / spacing)
    run = driver.RealTime(H, vqs.BosonKet(vqs.BosonGaussian.vacuum(n)), dt=step)
    _, samples = run.trajectory(count * stride, measure, stride=stride)
    return Samples(*map(np.asarray, samples))


def controls(n=8, duration=30.0, spacing=0.25, step=0.005):
    """Zero coupling stays in the vacuum; the atomic limit is one displaced oscillator.

    For t₀ = 0, ẋ = ω p and ṗ = −ω x − 2g on the electron site give
    x₀ = −(2g/ω)(1 − cos ωt), p₀ = −(2g/ω) sin ωt at unit variance.
    """
    t = spacing * np.arange(round(duration / spacing) + 1)
    free = evolve(operator.Polaron(0.88, 0.0), n, duration, spacing, step)
    assert max(abs(free.x).max(), abs(free.p).max(), abs(free.var_x - 1).max()) < 1e-12
    H = operator.Polaron(0.88, 1.0, t0=0.0)
    y = evolve(H, n, duration, spacing, step)
    amplitude = -2 * H.g / H.omega
    exact_x = np.zeros((len(t), n))
    exact_p = np.zeros((len(t), n))
    exact_x[:, 0] = amplitude * (1 - np.cos(H.omega * t))
    exact_p[:, 0] = amplitude * np.sin(H.omega * t)
    error = max(
        abs(y.x - exact_x).max(), abs(y.p - exact_p).max(), abs(y.var_x - 1).max()
    )
    print(f"controls: zero coupling exact, atomic max error {error:.2g}")
    assert error < 1e-8


def main(
    output: Path,
    case: str | None = None,
    n: int = 50,
    duration: float = 100.0,
    spacing: float = 0.25,
    steps: tuple[float, ...] = (0.005, 0.0025),
):
    """Write one compressed archive per case and RK4 step.

    Args:
        output: Directory for `<case>_N<n>_h<step>.npz`.
        case: One of the four published panels rows; all when omitted.
        n: Number of sites (the paper uses 50).
        duration: Final time in units of 1/t0 (the paper shows 100).
        spacing: Sampling interval of the stored maps.
        steps: RK4 steps, each run separately for the refinement control.
    """
    controls()
    output.mkdir(parents=True, exist_ok=True)
    for name, H in CASES.items() if case is None else [(case, CASES[case])]:
        for step in steps:
            y = evolve(H, n, duration, spacing, step)
            drift = abs(y.energy - y.energy[0]).max()
            print(
                f"{name} N={n} h={step:g}: drift={drift:.3g} "
                f"purity={y.purity.max():.3g} min eig={y.least_eigenvalue.min():.3g} "
                f"var_x in [{y.var_x.min():.4f}, {y.var_x.max():.4f}]",
                flush=True,
            )
            np.savez_compressed(
                output / f"{name}_N{n}_h{step:g}.npz",
                t=spacing * np.arange(len(y.energy)),
                **y._asdict(),
                **{key: np.asarray(value) for key, value in H._asdict().items()},
            )


if __name__ == "__main__":
    with jax.enable_x64():
        tyro.cli(main)
