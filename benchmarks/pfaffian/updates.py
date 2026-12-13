"""Compare batched lrux hop ratios and inverse updates against full Fermix.

One spinless particle per pair of adjacent modes. A hop within one pair
preserves sorted creation order. We need nonsingular occupied minors with
representable nonzero amplitudes; no regularization or node derivatives.
"""

from importlib.metadata import version
from statistics import median
from time import perf_counter

import fermix
import jax
import lrux
import numpy as np
from numpy.testing import assert_allclose


def hops(n: int, dtype, *, pairing: bool, batch: int = 8):
    """Gather old/new (B,n,n) minors, (B,n) row changes and (B,) row indices.

    For even n, fixed skew F gives Thouless coefficients Pf(F[I,I]); fixed
    orbital columns X give Slater coefficients det(X[I,:]). Normalizations
    cancel. Use transpose, not adjoint, even for complex128. The new minor
    is gathered independently, not reconstructed from the low-rank factors.
    """
    rng = np.random.default_rng(2026 + n)
    occupied = 2 * np.arange(n) + rng.integers(2, size=(batch, n))
    slot = rng.integers(n, size=batch, dtype=np.int32)
    rows = np.arange(batch)
    moved = occupied.copy()
    moved[rows, slot] ^= 1

    table = rng.standard_normal((2 * n, 2 * n if pairing else n))
    if dtype == np.complex128:
        table = (table + 1j * rng.standard_normal(table.shape)) / np.sqrt(2)
    table /= np.sqrt(n)
    if pairing:
        table = (table - table.T) / np.sqrt(2)
        old = table[occupied[:, :, None], occupied[:, None, :]]
        new = table[moved[:, :, None], moved[:, None, :]]
    else:
        old, new = table[occupied], table[moved]
    delta = new[rows, slot] - old[rows, slot]
    return old, new, delta, slot


def timed(fn, *args):
    """Warm once, then return the result and median synchronous ms per batch."""
    result = jax.block_until_ready(fn(*args))
    times = []
    with jax.transfer_guard("disallow"):
        for _ in range(9):
            start = perf_counter()
            jax.block_until_ready(fn(*args))
            times.append(1000 * (perf_counter() - start))
    return result, median(times)


def compare(n: int, dtype, *, pairing: bool) -> None:
    """Check f(A')/f(A) and A'^{-1} on independent walkers, then report costs.

    For d the changed row minus its old value and e the selected unit vector,
    A' = A + e d^T for det; additionally subtract d e^T for Pf. lrux takes
    a single inverse (n,n), so map over the batch with static return_update.
    """
    value = fermix.pf if pairing else fermix.det

    def hop(inv, d, i, update):
        if pairing:
            return lrux.pf_lru(inv, (d, i), return_update=update)
        return lrux.det_lru(inv, d, i, return_update=update)

    batched = jax.jit(jax.vmap(hop, in_axes=(0, 0, 0, None)), static_argnums=3)
    setup = jax.jit(lambda a: value(a, return_inv=True))
    full = jax.jit(lambda a, base: value(a) / base)
    old, new, d, i = jax.block_until_ready(
        jax.device_put(hops(n, dtype, pairing=pairing))
    )
    (base, inv), setup_ms = timed(setup, old)
    cached = jax.jit(value)(old).block_until_ready()
    expected, full_ms = timed(full, new, cached)
    ratio, ratio_ms = timed(batched, inv, d, i, False)
    (accepted, updated), update_ms = timed(batched, inv, d, i, True)

    # Check signed / complex ratios (not their squares) and both inverses.
    assert_allclose(jax.device_get(base), jax.device_get(cached), rtol=1e-10)
    ref, ratios = jax.device_get((expected, (ratio, accepted)))
    matrices, inverses = jax.device_get(((old, new), (inv, updated)))
    err = np.max(np.abs((np.stack(ratios) - ref) / ref))
    residual = np.max(np.abs(np.stack(matrices) @ np.stack(inverses) - np.eye(n)))
    assert_allclose([err, residual], 0, atol=1e-10)
    saving = full_ms - ratio_ms
    # Charge all of setup against a baseline with its old value already cached.
    count = int(setup_ms / saving) + 1 if saving > 0 else "-"
    print(
        f"{value.__name__:3} {dtype.__name__:10} {n:3} {setup_ms:9.4f} {full_ms:9.4f}"
        f" {ratio_ms:9.4f} {update_ms:9.4f} {count:>4} {err:9.2e} {residual:9.2e}",
        flush=True,
    )


def main() -> None:
    """Run double precision hop checks and timings; see UPDATES.md for setup."""
    jax.config.update("jax_enable_x64", True)
    print(*(f"{p}={version(p)}" for p in ("lrux", "fermix", "jax", "numpy")))
    print("device:", jax.devices()[0], "| ms per batch of eight")
    print(
        "op  dtype        n     setup      full     ratio    update  min   rel.err   inv.res"
    )
    for pairing in (True, False):
        for dtype in (np.float64, np.complex128):
            for n in (4, 8, 16, 32, 64):
                compare(n, dtype, pairing=pairing)


if __name__ == "__main__":
    main()
