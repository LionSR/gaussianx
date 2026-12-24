"""Zero-density limit of the tangent spaces of Gaussian and coherent states (arXiv:2306.09075).

Without a condensate the tangent space of the Gaussian states at the vacuum is the space of one and two bosons, so
that the linearized flow of an impurity Hamiltonian is exact there. The tangent space of the coherent states holds
one boson and misses the pairs. Used by `repro_2306_part1.py` and `bench_fig5_beyond_bogoliubov_full.py`.
"""

import math

import jax.numpy as jnp
import numpy as np

from gaussianx import fock
from gaussianx.observable import tangent
from gaussianx.operator import BosePolaronRecoil
from gaussianx.vqs import BosonGaussian, Coherent


def recoil_hamiltonian() -> BosePolaronRecoil:
    """Light impurity (M = m/2) on five momenta, with bound and scattering states of one boson."""
    k, M = np.array([-1.35, -0.55, 0.15, 0.85, 1.55]), 0.5
    u = np.exp(-0.35 * k**2)
    u /= np.linalg.norm(u)
    return BosePolaronRecoil(
        omega=jnp.asarray(0.5 * k**2 * (1.0 + 1.0 / M) + 0.25),
        V=jnp.asarray(0.08 * np.diag(np.cos(k)) - 2.4 * np.outer(u, u)),
        W=jnp.asarray(np.outer(k, k) / M),
    )


def _random_state(seed: int, n: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    state = rng.normal(size=n) + 1j * rng.normal(size=n)
    return state / np.linalg.norm(state)


def verify_zero_density_tangent_equivalence(H: BosePolaronRecoil, times: np.ndarray) -> dict:
    r"""Survival amplitudes $\langle s | e^{-i(H - E_0)t} | s \rangle$, exact and in both tangent spaces.

    The states are a random state of one boson (`"1"`), one of a pair (`"2"`) and their superposition (`"mix"`).
    `amplitudes` holds arrays over `times` with the keys `"ed_1"` (exact), `"g_1"` (Gaussian) and `"c_1"` (coherent),
    `pair_weights` the squared norms of the projected pair state for `"g"` and `"c"`, and `max_error` the largest
    deviation of the Gaussian energies and amplitudes from the exact ones.
    """
    modes = len(H.omega)
    rows, cols = np.triu_indices(modes)
    one, pair = _random_state(202405, modes), _random_state(202406, len(rows))
    exact = np.asarray(fock.to_dense(H, fock.BosonFock(modes, 2, total_cutoff=True)))
    exact = exact[1:, 1:] - exact[0, 0] * np.eye(modes + len(rows))

    xi = np.zeros((modes, modes), dtype=complex)
    xi[rows, cols] = xi[cols, rows] = np.where(rows == cols, math.sqrt(2.0), 1.0) * pair
    d = 2.0 * jnp.concatenate([one.real, one.imag])
    dG = 2.0 * jnp.block([[xi.real, xi.imag], [xi.imag, -xi.real]])
    gaussian = tangent.linearize(H, BosonGaussian.vacuum(modes))
    coherent = tangent.linearize(H, Coherent(jnp.zeros(2 * modes)))

    amplitudes, pair_weights, energies = {}, {}, {}
    for name, a, b in (("1", 1.0, 0.0), ("2", 0.0, 1.0), ("mix", math.sqrt(0.5), math.sqrt(0.5))):
        spectra = {
            "ed": fock.spectral_weights(exact, np.concatenate([a * one, b * pair])),
            "g": gaussian.spectral_weights(BosonGaussian(a * d, b * dG)),
            "c": coherent.spectral_weights(Coherent(a * d)),
        }
        for method, (levels, weights) in spectra.items():
            amplitudes[f"{method}_{name}"] = np.exp(-1j * np.outer(times, levels)) @ np.asarray(weights)
            energies[method] = np.asarray(levels)
            if name == "2":
                pair_weights[method] = float(jnp.sum(weights))
    errors = [np.max(np.abs(amplitudes[f"g_{name}"] - amplitudes[f"ed_{name}"])) for name in ("1", "2", "mix")]
    errors.append(np.max(np.abs(energies["g"] - np.repeat(energies["ed"], 2))))
    return {"amplitudes": amplitudes, "pair_weights": pair_weights, "max_error": float(max(errors))}
