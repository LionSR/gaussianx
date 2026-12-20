"""Generalized spin coherent states (Chart B Schur solver) on a 6-spin QSK sample."""

import jax
import jax.numpy as jnp
import numpy as np

import gaussianx as ng


def _exact_qsk_ground_energy(J_zz: np.ndarray, g: float) -> float:
    """Exact 2^N ground-state energy of H = -1/2 sum J_ij Z_i Z_j - g sum X_i."""
    N = J_zz.shape[0]
    dim = 1 << N
    idx = np.arange(dim)
    spins = 1.0 - 2.0 * ((idx[:, None] >> np.arange(N)) & 1)  # ±1 eigenvalues of σ_z
    diag = -0.5 * np.einsum("si,ij,sj->s", spins, J_zz, spins)
    H = np.diag(diag)
    for site in range(N):
        H[idx, idx ^ (1 << site)] -= g
    return float(np.linalg.eigvalsh(H)[0])


def main():
    N, g = 6, 1.0
    J_zz, _ = ng.models.qsk.sample_qsk_couplings(jax.random.PRNGKey(7), N)
    H = ng.operator.SpinHamiltonian.transverse_ising(J_zz, g=g)

    # 1. Product spin coherent ground state (SU(2)^{⊗N})
    m0 = jnp.broadcast_to(jnp.array([0.8, 0.1, 0.6]), (N, 3))
    m0 = m0 / jnp.linalg.norm(m0, axis=-1, keepdims=True)
    phi0 = ng.models.qsk.bloch_to_spinors(m0)
    prod = ng.models.qsk.optimize_product_spin(H, phi0, max_steps=200, tol=1e-9)

    # 2. Cartan-entangled GCS ground state in Chart B via Schur natural gradient
    w0 = jnp.broadcast_to(jnp.eye(2, dtype=jnp.complex128), (N, 2, 2))
    M0 = 0.05 * J_zz
    st0 = ng.models.qsk.ChartBState(prod.value, w0, M0)
    gcs = ng.models.qsk.optimize_chart_b(H, st0, max_steps=200, tol=1e-8)

    # 3. Exact 2^N diagonalization benchmark & exact half-chain Rényi-2 entropy
    E_exact = _exact_qsk_ground_energy(np.asarray(J_zz), g)
    s2 = float(
        ng.observable.entanglement.renyi2_entropy(
            gcs.value.phi, gcs.value.M, tuple(range(N // 2))
        )
    )
    print(
        f"N={N} QSK (g={g}): E_prod = {float(prod.objective):.6f}, "
        f"E_GCS = {float(gcs.objective):.6f}, E_exact = {E_exact:.6f}"
    )
    print(f"Half-chain Cartan Rényi-2 entropy = {s2:.6f} nats")
    assert float(gcs.objective) < float(prod.objective) - 1e-3
    assert float(gcs.objective) >= E_exact - 1e-10
    assert s2 > 0.0


if __name__ == "__main__":
    with jax.enable_x64():
        main()
