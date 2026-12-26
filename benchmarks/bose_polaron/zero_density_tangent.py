r"""Tangent spaces of Gaussian and coherent states without a condensate, a check for `arXiv:2306.09075`.

At $n_0 = 0$ the tangent space of the Gaussian states at the vacuum is the space of one and two bosons, so that the
linearized flow of an impurity Hamiltonian is exact there. The tangent space of the coherent states holds one boson
and misses the pairs. Run from the repository root, for a few seconds::

    python benchmarks/bose_polaron/zero_density_tangent.py

It writes `fig5_zero_density_tangent.csv` and draws its figure. In the names of the columns, `ed` stands for the exact
evolution, `g` for the Gaussian and `c` for the coherent states, and `1`, `2`, `mix` for one boson, a pair and their
superposition.
"""

import math
from pathlib import Path

import jax
import jax.numpy as jnp
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gaussianx import fock, plotting
from gaussianx.experiment import write_data
from gaussianx.observable import tangent
from gaussianx.operator import BosePolaronRecoil
from gaussianx.plotting import BLUE, GRAY, RUST, TEAL
from gaussianx.vqs import BosonGaussian, Coherent

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "docs/assets/benchmarks/christianen_bose_polaron"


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


def survival_amplitudes() -> pd.DataFrame:
    """Absolute values of the amplitudes and of their errors, and the weights of the pair in both tangent spaces."""
    times = np.linspace(0.0, 10.0, 161)
    found = verify_zero_density_tangent_equivalence(recoil_hamiltonian(), times)
    amplitudes, table = found["amplitudes"], {"t": times}
    for state in ("1", "2", "mix"):
        table |= {f"abs_{method}_{state}": np.abs(amplitudes[f"{method}_{state}"]) for method in ("ed", "g", "c")}
    for method, state in (("g", "1"), ("g", "2"), ("g", "mix"), ("c", "2"), ("c", "mix")):
        error = amplitudes[f"{method}_{state}"] - amplitudes[f"ed_{state}"]
        table[f"err_{method}_{state}"] = np.abs(error)
    weights = {f"pair_weight_{method}": weight for method, weight in found["pair_weights"].items() if method != "ed"}
    return pd.DataFrame(table).assign(**weights, max_gaussian_err=found["max_error"])


@plotting.style()
def draw(table: pd.DataFrame) -> Figure:
    """Survival amplitudes of one boson and of a pair, and the errors of both tangent spaces."""
    fig, axes = plt.subplots(2, 1, figsize=(6.2, 4.6), sharex=True, height_ratios=(3, 2), layout="constrained")
    for state, name, color, marker in (("1", "one boson", BLUE, "o"), ("2", "pair", RUST, "^")):
        axes[0].plot(table["t"], table[f"abs_ed_{state}"], color=color, label=f"exact, {name}")
        few = table[::6]
        axes[0].plot(few["t"], few[f"abs_g_{state}"], marker, color=color, ms=4, label=f"Gaussian, {name}")
        axes[1].plot(table["t"], table[f"err_g_{state}"].clip(1e-16), color=color, label=f"Gaussian, {name}")
    axes[0].plot(table["t"], table["abs_c_2"], color=GRAY, ls="--", label="coherent, pair")
    axes[1].plot(table["t"], table["err_c_2"], color=TEAL, ls="--", label="coherent, pair")
    axes[0].set(xlim=(0.0, 10.0), ylim=(-0.05, 1.45), ylabel="survival amplitude")
    axes[1].set(yscale="log", ylim=(1e-16, 10.0), xlabel="time", ylabel="error")
    axes[0].legend(loc="upper center", ncols=3)
    axes[1].legend(loc="center right", ncols=3)
    for ax in axes:
        plotting.box_spines(ax)
    return fig


if __name__ == "__main__":
    with jax.enable_x64():
        amplitudes = survival_amplitudes()
    write_data(HERE / "fig5_zero_density_tangent.csv", amplitudes)
    name = "zero_density_tangent"
    plotting.savefig(draw(amplitudes), HERE / f"fig_{name}.pdf", webp=ASSETS / f"repro_{name}.webp", close=True)
