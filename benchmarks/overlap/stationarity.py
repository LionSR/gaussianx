"""Four-time positivity check, before any Fourier transform or broadening."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import toeplitz

from flowngs import driver, operator, vqs


def state_at(ket, H, start):
    return ket


@jax.jit
def matrices(path):
    """Four actual kets vs a stationary extension of the return amplitude."""
    pair = jax.vmap(vqs.BosonKet.overlap, in_axes=(None, 0))
    gram = jax.vmap(pair, in_axes=(0, None))(path, path)
    return gram, toeplitz(gram[0].conj(), gram[0])


def probe(H, initial, stride):
    run = driver.RealTime(H, vqs.BosonKet(initial), dt=0.08 / stride)
    _, path = run.trajectory(3 * stride, state_at, stride=stride)
    gram, lag = jax.device_get(matrices(path))
    np.testing.assert_allclose(gram, gram.conj().T, atol=2e-12)
    np.testing.assert_allclose(np.diag(gram), 1, atol=2e-12)
    assert np.linalg.eigvalsh(gram)[0] >= -2e-12
    v = np.array([1.0, -3.0, 3.0, -1.0])
    scores = np.array([v @ (abs(M) ** 2) @ v for M in (gram, lag)])
    return scores, np.max(abs(gram - lag))


def main():
    H = operator.Harmonic(jnp.kron(jnp.eye(2), jnp.array([[1.0, 0.4], [0.4, 1.0]])))
    state = vqs.BosonGaussian(
        jnp.zeros(4), jnp.diag(jnp.exp(jnp.array([-1.1, 0.0, 1.1, 0.0])))
    )
    ref, defect = probe(H, state, 32)
    assert ref.min() > 0 and defect < 1.0e-9
    print("passive: Gram and lag scores, stationarity defect", ref, defect)
    for n in (8, 50):
        H = operator.Polaron(0.88, 1.0, ssh=True)
        state = vqs.BosonGaussian.vacuum(n)
        coarse, _ = probe(H, state, 16)
        fine, defect = probe(H, state, 32)
        print(
            f"N={n}: Gram and lag scores, stationarity defect",
            fine,
            defect,
            "refinement",
            max(abs(fine - coarse)),
        )
        np.testing.assert_allclose(fine, coarse, atol=1.0e-6, rtol=0.0)
        assert fine[0] > 0 > fine[1]


if __name__ == "__main__":
    with jax.enable_x64():
        main()
