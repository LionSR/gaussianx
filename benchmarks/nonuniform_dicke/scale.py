"""CPU scaling of one 0.125 ms clustered Dicke pulse, not a complete echo.

Each shape starts from the same -x preparation and oscillator vacuum. Cold
means first synchronized evolve call (including shape-specific compilation),
not interpreter startup, imports or state preparation. Warm calls reuse the
compiled kernel and the identical input. There is no bond to split for M=1.
The linear coupling grid is a workload, not a four-cluster calibration.
"""

import csv
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import quimb.tensor  # Load the optional dependency outside the timed region.

from gaussianx.experiment import Config, cache_or_run, run_cli
from gaussianx.tn import ClusteredDicke

HERE = Path(__file__).resolve().parent
CASES = ((60, 1), (60, 2), (60, 3), (60, 4), (30, 2), (120, 2), (200, 2))


class Sweep(Config):
    repeats: int = 7
    keep_runs: bool = False


class Pulse(Config):
    ions: int
    clusters: int
    repeats: int
    steps: int = 12
    bond: int = 12
    duration_ms: float = 0.125


def measure(cfg: Pulse):
    m = cfg.clusters
    n = cfg.ions // m
    # Interpolate between the M=2 endpoints. Use their midpoint for M=1.
    grid = jnp.linspace(1.0, -1.0, m) if m > 1 else jnp.zeros(1)
    g = 2 * jnp.pi * (0.16 + 0.07 * grid) / jnp.sqrt(cfg.ions)
    f = g * jnp.exp(-1j * jnp.pi * 0.056 * grid)
    model = ClusteredDicke((n,) * m, f, -jnp.pi, 0.18 * jnp.pi, n * f.sum())
    initial = model.product_state(phase=jnp.pi)
    jax.block_until_ready((model, initial))
    times = []
    for _ in range(cfg.repeats + 1):
        start = perf_counter()
        out = model.evolve(initial, cfg.duration_ms, steps=cfg.steps, max_bond=cfg.bond)
        jax.block_until_ready(out)
        times.append(1000 * (perf_counter() - start))

    if out.spin.dtype != jnp.complex128 or out.spin.device.platform != "cpu":
        raise RuntimeError("Expected complex128 on CPU")
    np.testing.assert_allclose(np.linalg.norm(out.spin), 1.0, atol=1e-10, rtol=0)
    if not abs(out.zeta) < 1 or not np.isfinite(out.affine).all():
        raise ArithmeticError("Invalid Gaussian state")
    return {"cold_ms": times[0], "warm_median_ms": median(times[1:])}, {
        "warm_ms": np.array(times[1:])
    }


def main(cfg: Sweep):
    if cfg.repeats < 1:
        raise ValueError("repeats must be positive")
    rows = []
    # Timings must never be reused from an earlier process or another machine.
    with (
        TemporaryDirectory(dir=HERE) as tmp,
        jax.enable_x64(),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        for ions, clusters in CASES:
            pulse = Pulse(ions=ions, clusters=clusters, repeats=cfg.repeats)
            result = cache_or_run(
                pulse,
                lambda _: measure(pulse),
                root=HERE / "runs" if cfg.keep_runs else Path(tmp),
                slug="scale",
                force=True,
            )
            rows.append(
                dict(
                    ions=ions,
                    clusters=clusters,
                    center_dim=(ions // clusters + 1) ** clusters,
                    steps=pulse.steps,
                    bond_cap=pulse.bond,
                    duration_ms=pulse.duration_ms,
                    repeats=cfg.repeats,
                    **result.metrics,
                    run=result.id,
                )
            )
            print(rows[-1], flush=True)
    with (HERE / "scaling.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    run_cli(Sweep, main)
