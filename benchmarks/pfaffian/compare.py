"""Compare installed Fermix with CPU PFAPACK on dense skew batches and a node.

Run as a script with x64. PFAPACK is a benchmark-only oracle, never a JAX
callback. All transposes are ordinary transposes, even for complex matrices.
"""

import argparse
from importlib.metadata import version
from statistics import median
from time import perf_counter

import fermix
import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose


def skew_batch(n: int, *, complex_entries: bool) -> np.ndarray:
    """Return eight (n,n) skew matrices for even n >= 2, in double precision.

    Four Gaussian draws A = (X - X.T)/scale have E|A_ij|² = 1/n off the
    diagonal. Swapping indices 0 and 1 on both axes gives four sign reversals.
    """
    rng = np.random.default_rng(2026 + n)
    x = rng.standard_normal((4, n, n))
    if complex_entries:
        x = x + 1j * rng.standard_normal(x.shape)
    a = (x - x.mT) / np.sqrt((4 if complex_entries else 2) * n)
    p = np.arange(n)
    p[:2] = [1, 0]
    return np.concatenate((a, a[:, p][:, :, p]))


def pfapack_batch(a: np.ndarray, *, pfaffian) -> np.ndarray:
    """Evaluate PFAPACK method P one host matrix at a time, (B,n,n) -> (B,).

    Use pfapack.pfaffian.pfaffian or pfapack.ctypes.pfaffian on C-contiguous
    skew inputs of even order. Require doubles: the Python LTL routine in
    PFAPACK 1.1.1 casts complex64 to real, losing the phase.
    """
    if a.dtype not in (np.float64, np.complex128):
        raise TypeError("PFAPACK oracle requires float64 or complex128")
    return np.array([pfaffian(matrix, method="P") for matrix in a])


@jax.jit
def skew_gradient(a: jax.Array) -> jax.Array:
    """Differentiate Pf(U - U.T) at U = A/2, returning (B,n,n) for skew A.

    Each upper U_ij independently varies the pair (A_ij, A_ji) by (1,-1).
    For nonsingular A the derivative is Pf(A) (A^-1)_ji, without conjugation.
    The batch sum has disjoint inputs; the complex derivative is holomorphic.
    """

    def total(u):
        return fermix.pf(u - u.mT).sum()

    return jax.grad(total, holomorphic=jnp.iscomplexobj(a))(a / 2)


def _time_ms(call, *, repeats=9):
    """Return median wall ms for a synchronous batch call after one warm-up."""
    call()
    times = []
    for _ in range(repeats):
        start = perf_counter()
        call()
        times.append(1000 * (perf_counter() - start))
    return median(times)


batch_pf = jax.jit(fermix.pf)
batch_slogpf = jax.jit(fermix.slogpf)


def compare(a: np.ndarray, *, oracle, native=None) -> None:
    """Check a nonsingular skew_batch against scalar CPU oracles and time Pf only.

    Pass the Python PFAPACK function as oracle and optionally the ctypes
    version as native. Report maximum relative Pf error, absolute unit-phase
    and log-modulus errors and worst relative Frobenius gradient error across
    the eight inputs. Assumes representable, nonzero Pfaffians.
    """
    ref = pfapack_batch(a, pfaffian=oracle)
    assert_allclose(ref[4:], -ref[:4], atol=0, rtol=1e-10)
    x = jax.device_put(a).block_until_ready()
    with jax.transfer_guard("disallow"):
        ms = _time_ms(lambda: batch_pf(x).block_until_ready())
    py_ms = _time_ms(lambda: pfapack_batch(a, pfaffian=oracle))
    native_ms = "-"
    if native is not None:
        other = pfapack_batch(a, pfaffian=native)
        assert_allclose(other, ref, atol=0, rtol=1e-10)
        native_ms = f"{_time_ms(lambda: pfapack_batch(a, pfaffian=native)):.3f}"

    value, (phase, logabs), grad = jax.device_get(
        (batch_pf(x), batch_slogpf(x), skew_gradient(x))
    )
    expected = ref[:, None, None] * np.linalg.inv(a).mT
    norm = np.linalg.matrix_norm
    errors = [
        np.max(np.abs(value - ref) / np.abs(ref)),
        np.max(np.abs(phase - ref / np.abs(ref))),
        np.max(np.abs(logabs - np.log(np.abs(ref)))),
        np.max(norm(grad - expected) / norm(expected)),
    ]
    print(
        f"{a.dtype.name:10} {a.shape[-1]:3} {ms:8.3f} {py_ms:8.3f} {native_ms:>8}",
        *(f"{error:9.2e}" for error in errors),
    )
    assert_allclose(errors, 0, atol=1e-10)


def check_sparse(*, oracle) -> None:
    """Report the rank-six exception for an 8x8 real skew A(x) with Pf = x.

    The matching (02)(14)(35)(67) has two crossings. Even at x=0 the raw
    polynomial has derivative +1, unlike log|Pf| which is undefined there.
    """

    def matrix(x):
        a = jnp.zeros((8, 8)).at[0, 2].set(x)
        a = a.at[1, 4].set(1.0).at[3, 5].set(1.0).at[6, 7].set(1.0)
        return a - a.T

    def pf(x):
        return fermix.pf(matrix(x))

    xs = np.array([-1.0, 0.0, 1.0, -1e-5, 1e-5])
    a = jax.vmap(matrix)(jax.device_put(xs))
    ref = pfapack_batch(jax.device_get(a), pfaffian=oracle)
    values = jax.device_get(batch_pf(a))
    assert_allclose(ref, xs, atol=0, rtol=1e-12)
    assert_allclose(values, xs, atol=0, rtol=1e-12)
    fd = (values[-1] - values[-2]) / 2e-5
    derivative = jax.jit(jax.grad(pf))
    node, near = jax.device_get((derivative(0.0), derivative(1e-8)))
    assert_allclose([fd, near], 1, atol=1e-12, rtol=0)
    print(f"sparse Pf(-1,0,1)={values[:3]}, FD={fd}, grad(1e-8)={near}, grad(0)={node}")
    if node == 0:
        print("KNOWN FAILURE at sparse node: expected grad(0)=+1")
    else:
        assert_allclose(node, 1, atol=1e-12, rtol=0)


def main() -> None:
    """Run the x64 comparison; --native additionally requires PFAPACK's shared library."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native", action="store_true", help="also time pfapack.ctypes"
    )
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    from pfapack.pfaffian import pfaffian

    native = None
    if args.native:
        from pfapack.ctypes import pfaffian as native

    print(*(f"{p}={version(p)}" for p in ("fermix", "pfapack", "jax", "numpy")))
    probe = np.array([[[0, 1 + 2j], [-1 - 2j, 0]]], dtype=np.complex128)
    print("JAX device:", jax.device_put(probe).device, "| PFAPACK: host CPU")
    for fn in (pfaffian, native):
        if fn is not None:
            assert_allclose(pfapack_batch(probe, pfaffian=fn), [1 + 2j])
    print(
        "dtype        n  JAX(ms)   Py(ms)  lib(ms)    rel_pf     phase    logabs      grad"
    )
    for complex_entries in (False, True):
        for n in (8, 32, 64, 128):
            a = skew_batch(n, complex_entries=complex_entries)
            compare(a, oracle=pfaffian, native=native)
    check_sparse(oracle=pfaffian)


if __name__ == "__main__":
    main()
