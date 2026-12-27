"""Fixed and adaptive evolution at the same physical observation times."""

from functools import partial
from typing import NamedTuple

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np

from gaussianx import driver, operator, vqs
from gaussianx.experiment import timed
from gaussianx.gaussian import bosons


class Samples(NamedTuple):
    C: jax.Array
    energy: jax.Array
    purity: jax.Array
    least_eigenvalue: jax.Array


def measure(ket, H, initial):
    covariance = ket.state.Gamma_b
    least = jnp.linalg.eigvalsh(covariance)[0]
    return Samples(initial.overlap(ket), ket.state.expect(H), bosons.purity_defect(covariance), least)


def observe(t, ket, args):
    H, initial = args
    return measure(ket, H, initial)


def main():
    H = operator.Polaron(0.88, 1.0, ssh=True)
    initial = vqs.BosonKet(vqs.BosonGaussian.vacuum(8))
    run = driver.RealTime(H, initial, dt=0.005)
    ts = jnp.linspace(0.0, 10.0, 501)

    def adaptive(solver, tol):
        return run.diffeqsolve(
            solver,
            t1=10.0,
            stepsize_controller=dfx.PIDController(rtol=tol, atol=tol / 100),
            saveat=dfx.SaveAt(ts=ts, fn=observe),
            max_steps=32768,
        )

    reference = jax.device_get(adaptive(dfx.Dopri8(), 1e-12).ys)

    def report(method, n, bad, t, y):
        y = jax.device_get(y)
        assert y.C.shape == ts.shape and y.least_eigenvalue.min() > 0
        error = np.max(abs(y.C - reference.C))
        drift = np.max(abs(y.energy - y.energy[0]))
        defect = y.purity.max()
        assert np.isfinite([error, drift, defect]).all()
        print(
            f"{method:15} {n:5} {bad:4} {t:7.1f} {error:.3g} {drift:.3g} {defect:.3g}"
        )
        return error

    print("method           steps  rej      ms   max|ΔC|  ΔE  purity defect")
    for stride in (4, 8):
        n = 500 * stride
        fixed = driver.RealTime(H, initial, dt=0.02 / stride)
        (_, y), t = timed(3, partial(fixed.trajectory, stride=stride), n, measure)
        assert report(f"RK4 {fixed.dt}", n, 0, t, y) < 3e-6
    for solver, tol in [
        (dfx.Tsit5(), 1e-8),
        (dfx.Tsit5(), 1e-10),
        (dfx.Dopri8(), 1e-10),
    ]:
        sol, t = timed(3, adaptive, solver, tol)
        n, bad = (
            int(sol.stats[k]) for k in ("num_accepted_steps", "num_rejected_steps")
        )
        err = report(f"{type(solver).__name__} {tol:.0e}", n, bad, t, sol.ys)
        assert err < 50 * tol


if __name__ == "__main__":
    with jax.enable_x64():
        main()
