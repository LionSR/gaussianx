"""1707.05902 Fig. 13: pair field, displacement and phonon variance maps.

g = 5, ω_b = 10, T = 0. The superconductor is solved at μ = −5.3 and the
checkerboard at μ = −5, as in the caption. Momenta are 2πn/L on (−π, π].
"""

from pathlib import Path

import jax
import numpy as np
import pandas as pd
import tyro

from flowngs.models import holstein
from flowngs.models.holstein import two_sublattice as two

HERE = Path(__file__).parent
OMEGA, G, T = 10.0, 5.0, 0.0
PHASES = {
    "SC": (-5.3, {"pairing": 1.0}),
    "CDW": (-5.0, {"pairing": 0.0, "staggered": 1.0}),
}


def centred(values):
    """Reorder an FFT-ordered map to ascending momenta on (−π, π]."""
    shifts = [n // 2 - 1 for n in values.shape]
    return np.roll(np.asarray(values), shifts, axis=range(values.ndim))


def momenta(size):
    return 2 * np.pi * np.arange(-size // 2 + 1, size // 2 + 1) / size


def unfolded(blocks):
    """The (k, k) and (k, k+Q) parts of Bloch blocks on ascending momenta."""
    return map(centred, two.zone(blocks))


def long(name, size, axis, values):
    x, y = np.meshgrid(axis, axis, indexing="ij")
    return pd.DataFrame(
        {
            "map": name,
            "L": size,
            "x": x.ravel(),
            "y": y.ravel(),
            "value": values.ravel(),
        }
    )


def solve(size):
    """Maps, their ranges and the scalar candidates for Δ on one lattice."""
    model = holstein.nearest_neighbor((size, size), OMEGA, G)
    maps, ranges, scalars = [], [], []

    def record(name, mu, axis, uniform, staggered=None):
        maps.append(long(name, size, axis, uniform))
        ranges.append(
            {
                "map": name,
                "L": size,
                "mu": mu,
                "min": uniform.min(),
                "max": uniform.max(),
                # Largest (k, k+Q) element: zero for one-site translation symmetry.
                "staggered": None if staggered is None else abs(staggered).max(),
            }
        )

    for phase, (mu, seed) in PHASES.items():
        state, _, residual = two.solve(model, T, mu, tol=1e-12, max_steps=20000, **seed)
        obs = two.observables(state, model, T, mu)
        gap = two.correction(state, model, T, mu)[2]
        X, _ = two.phonon_variances(state, model, T)
        k = momenta(size)
        record(f"X_q {phase}", mu, k, *unfolded(X))
        record(f"lambda_q {phase}", mu, k, *unfolded(state.lam))
        if phase == "SC":
            record("Delta_k", mu, k, *unfolded(state.Delta))
            nu = float(obs["filling"])
            scalars.append(
                {
                    "L": size,
                    "mu": mu,
                    "residual": residual,
                    "filling": nu,
                    # Candidates for the plotted Δ: V_ii F_ii, which is the zone
                    # average of Δ_k; min E_k; the bare F_ii; ⟨c_j↓ c_j↑⟩.
                    "onsite_gap": float(obs["Delta_0"]),
                    "quasiparticle_gap": float(gap),
                    "anomalous_density": float(obs["doublon"] - nu**2) ** 0.5,
                    "pair_amplitude": float(abs(obs["pair"][0])),
                }
            )
        else:
            sites = np.arange(1, size + 1)
            parity = np.add.outer(sites, sites) % 2
            record("d_j", mu, sites, np.asarray(obs["displacement"])[parity])
    return pd.concat(maps), pd.DataFrame(ranges), pd.DataFrame(scalars)


def main(sizes: tuple[int, ...] = (10, 20, 50)):
    """Write maps.csv for the first size, and ranges.csv and gaps.csv for all.

    Args:
        sizes: Even lattice lengths; the first is the published one.
    """
    jax.config.update("jax_enable_x64", True)
    maps, ranges, scalars = zip(*map(solve, sizes), strict=True)
    for name, table in (
        ("maps.csv", maps[0]),
        ("ranges.csv", pd.concat(ranges)),
        ("gaps.csv", pd.concat(scalars)),
    ):
        table.to_csv(HERE / name, index=False, lineterminator="\n")
    print(pd.concat(ranges).to_string(index=False))
    print(pd.concat(scalars).T.to_string())


if __name__ == "__main__":
    tyro.cli(main)
