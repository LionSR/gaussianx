r"""The same trace from spin configurations, energy windows and a Markov chain.

Consider four spins with $H=-\sum_i Z_i Z_{i+1}-0.6\sum_i X_i$.
The seeds are the 16 product states in the $Z$ basis. We compute the
energy per spin at $\beta=0.7$ in three ways and check one energy window
using a real-time return amplitude. Exact diagonalization supplies a
small reference here. The samplers require only an evaluator for one seed.
"""

import jax
import jax.numpy as jnp
import numpy as np

import gaussianx as ng
from gaussianx.observable import sampling, thermal


def main():
    n, beta = 4, 0.7
    H = ng.operator.SpinHamiltonian.tfim_chain(n, g=0.6)
    h = ng.fock.to_dense(H, ng.fock.SpinFock(n))
    energies, vectors = ng.fock.eigh(h)
    log_f = thermal.log_boltzmann(energies, beta)
    seeds = jnp.arange(2**n)

    def evaluate(index):
        log_weight, ket = thermal.filter_amplitudes(vectors[index].conj(), log_f)
        energy = jnp.dot(jnp.abs(ket)**2, energies) / n
        return log_weight, energy[None]

    def flip(key, index):
        site = jax.random.randint(key, (), 0, n)
        return index ^ (1 << site), 0.0

    exact = thermal.sum_trace(evaluate, seeds)
    chains = sampling.metropolis(jax.random.key(42), seeds, evaluate, flip, burn=100, half=1000)
    if not chains.finite.all():
        raise ArithmeticError("Nonfinite chain.")
    samples = np.asarray(chains.mean).mean(axis=1)[:, 0]
    error = samples.std(ddof=1) / np.sqrt(len(samples))
    rhat = sampling.split_rhat(np.asarray(chains.mean), np.asarray(chains.variance), 1000)

    # Eq. (37) integrates the numerator and denominator separately.
    window = thermal.CosineFilter(width=0.4, scale=12.0)
    grid = ng.quadrature.QuadratureGrid.gauss_legendre(160, -9.6, 9.6)
    window.check_range((energies[0], energies[-1]), grid.domain)
    windows = thermal.weighted_trace(
        window.log_weights(energies, grid.nodes), energies[:, None] / n, axis=-1,
    )
    integrated = thermal.integrate_windows(windows, grid.nodes, grid.weights, beta)
    np.testing.assert_allclose(integrated.moments, exact.moments, atol=1e-10, rtol=0)

    # For one seed, compare a Fourier sum of amplitudes with its spectral weight.
    rule = window.fourier(cutoff=3.0)
    ket = jnp.eye(2**n)[0]
    signals = ng.fock.evolve(h, ket, rule.times, lambda state: jnp.vdot(ket, state))
    center = -4.0
    direct = jnp.dot(jnp.abs(vectors[0])**2, jnp.exp(window.log_weights(energies, center)))
    difference = abs(rule.apply(signals, center) - direct)
    assert difference <= rule.discarded_mass + 1e-12
    print(f"Energy per spin at beta = {beta:g}")
    print(f"  Seed sum         {float(exact.moments[0]): .9f}")
    print(f"  Window integral  {float(integrated.moments[0]): .9f}")
    print(f"  Metropolis       {samples.mean(): .6f} ± {error:.6f}  (split R-hat {rhat[0]:.4f})")
    print(f"Fourier error at E = {center:g} is {float(difference):.3g}")


if __name__ == "__main__":
    with jax.enable_x64():
        main()
