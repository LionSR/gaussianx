"""Generalized coherent state of the quantum Sherrington-Kirkpatrick model on six spins."""

import jax
import jax.numpy as jnp

import gaussianx as ng


def main():
    N, g = 6, 1.0
    qsk = ng.models.qsk
    J, _ = qsk.sample_qsk_couplings(jax.random.PRNGKey(7), N)
    H = ng.operator.SpinHamiltonian.transverse_ising(J, g=g)

    # Product state of lowest energy
    m = jnp.broadcast_to(jnp.array([0.8, 0.0, 0.6]), (N, 3))
    product = qsk.optimize_product_spin(H, qsk.bloch_to_spinors(m), max_steps=1000).checked()

    # The same state dressed by phases on every pair of spins, minimized with the natural gradient
    start = qsk.ChartBState.from_product(product.value, g / (1 + g**2) * J)
    dressed = qsk.optimize_chart_b(H, start).checked()

    exact, _ = ng.fock.ground_state(ng.fock.compile_operator(H, ng.fock.SpinFock(N)))
    entropy = ng.observable.entanglement.renyi2_entropy(dressed.value.phi, dressed.value.M, range(N // 2))
    print(f"energy of the product state {product.objective:.6f}, dressed {dressed.objective:.6f}, exact {exact:.6f}")
    print(f"Renyi-2 entropy of half of the spins {entropy:.6f}")


if __name__ == "__main__":
    with jax.enable_x64():
        main()
