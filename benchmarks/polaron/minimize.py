"""Time the compiled L-BFGS minimizer and its Newton certificate on six vacuum probes."""

import jax
import numpy as np
import optax
import optimistix as optx
import tyro

from benchmarks.polaron import ground
from gaussianx import operator
from gaussianx.experiment import timed
from gaussianx.models import polaron as llp

# Model, g, k. The last sector has two chart minima.
PROBES = (
    (False, 1.0, 0.88),
    (True, 1.0, 0.0),
    (True, 1.0, 0.88),
    (True, 2.0, 0.0),
    (True, 2.0, 0.88),
    (True, 1.0, 3 * np.pi / 4),
)


def probe(H, n):
    """Is the L-BFGS end point inside the Newton basin of a chart minimum at the same energy?

    A positive-definite Hessian, a coordinate shift below 1e-4, an unchanged
    energy and a polished gradient below 1e-11 need no comparison of energies.
    """
    sector = H.k, H.g, H.ssh
    found, ms = timed(3, ground.minimize, llp.stationary_seed(n), *sector)
    (x, curvature, shift, _), newton_ms = timed(1, ground.polish, found.value, *sector)
    value, grad = llp.stationary_value_and_grad(x, *sector)
    rough = llp.stationary_diagnostics(found.value, H)
    d = jax.device_get(llp.stationary_diagnostics(x, H))
    certified = (
        curvature > 0
        and shift < 1e-4
        and abs(value - found.objective) < 1e-10
        and abs(grad).max() < 1e-11
        and ground.physical(d, value, 1e-9)
    )
    print(
        f"{'SSH' if H.ssh else 'Holstein'} g={H.g:g} k={H.k:.6g} "
        f"{'OK' if certified else 'FAILED'} {ms:7.1f} ms {found.steps:4d} searches "
        f"{'gtol' if found.converged else 'plateau'} E={d.energy:.14g} "
        f"grad={found.residual:.3g} rhs={rough.rhs_max:.3g} | Newton "
        f"{newton_ms:7.1f} ms shift={shift:.2g} hessian={curvature:.4g} "
        f"rhs={d.rhs_max:.2g}",
        flush=True,
    )
    return bool(certified)


def main(n: int = 50):
    """Print one row per probe; exit nonzero unless every end point is certified.

    Args:
        n: Ring size.
    """
    print(jax.devices(), jax.__version__, optax.__version__, optx.__version__)
    certified = [probe(operator.Polaron(k, g, ssh), n) for ssh, g, k in PROBES]
    if not all(certified):
        raise SystemExit("Not all end points were certified. See the individual rows.")


if __name__ == "__main__":
    with jax.enable_x64():
        tyro.cli(main)
