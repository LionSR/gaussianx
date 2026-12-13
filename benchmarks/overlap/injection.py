"""Short phase-resolved LLP injection and free-oscillator check, no Fock cutoff."""

import argparse
import csv
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from flowngs import driver, operator, vqs


def measure(ket, H, start):
    """Record scalars only, not a time series of dense covariances."""
    G = ket.state.Gamma_b
    sigma = jnp.kron(jnp.array([[0, 1], [-1, 0]]), jnp.eye(G.shape[-1] // 2))
    return (
        start.overlap(ket),
        ket.phase,
        ket.state.expect(H),
        jnp.max(abs(G @ sigma @ G - sigma)),
    )


def trajectory(initial, H, duration, steps):
    start = vqs.BosonKet(vqs.BosonGaussian(*initial), jnp.asarray(0.0))
    evolution = driver.RealTime(H, start, dt=duration / steps)
    _, observed = evolution.trajectory(steps, measure, stride=steps // 10)
    return jax.device_get(observed)


def check(name, initial, H, duration, steps, exact=None):
    coarse, *_ = trajectory(initial, H, duration, steps // 2)
    C, phase, E, purity = trajectory(initial, H, duration, steps)
    t = np.linspace(0, duration, len(C))
    drift = abs(E - E[0])
    diff = abs(C - coarse)
    print(
        f"{name}: C({duration:.5g})={C[-1]:.10f}, max Δstep={max(diff):.2g}, "
        f"ΔE={float(drift.max()):.2g}, purity={float(purity.max()):.2g}"
    )
    assert max(diff.max(), drift.max(), purity.max()) < 2e-6
    assert abs(C).max() < 1 + 1e-8
    if exact is not None:
        error = abs(C - exact(t)).max()
        print(f"  max complex amplitude error={error:.2g}")
        assert error < 1e-7
    return [
        (name, *row)
        for row in zip(t, phase, C.real, C.imag, drift, purity, diff, strict=True)
    ]


def run():
    r = 0.55
    squeezed = jnp.zeros(2), jnp.diag(jnp.exp(jnp.array([-2 * r, 2 * r])))

    def free(t):
        return np.exp(-0.5j * t) / np.sqrt(
            np.cosh(r) ** 2 - np.exp(-2j * t) * np.sinh(r) ** 2
        )

    rows = check(
        "oscillator", squeezed, operator.Harmonic(jnp.eye(2)), 2 * np.pi, 640, free
    )
    vacuum = jnp.zeros(16), jnp.eye(16)

    def inject(name, k, g, ssh=False, t0=1.0, exact=None):
        H = operator.Polaron(k, g, ssh, 0.5, t0)
        return check(name, vacuum, H, 1.0, 160, exact)

    inject("bare", 0.0, 0.0, exact=lambda t: np.exp(2j * t))
    inject(
        "atomic",
        0.0,
        1.0,
        t0=0.0,
        exact=lambda t: np.exp(4 * (np.expm1(-0.5j * t) + 0.5j * t)),
    )
    rows += inject("Holstein", 0.0, 1.0)
    rows += inject("SSH", 0.88, 1.0, ssh=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate injection.csv")
    args = parser.parse_args()
    with jax.enable_x64():
        rows = run()
    if args.write:
        with Path(__file__).with_suffix(".csv").open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(
                [
                    "case",
                    "t",
                    "phase",
                    "Re_C",
                    "Im_C",
                    "energy_drift",
                    "purity_defect",
                    "step_diff",
                ]
            )
            writer.writerows(rows)
