"""Minimization from one start, and the data of Figs. 1, 3, S1, S2, S4 and S5 of `arXiv:2108.13730v2`."""

from collections.abc import Sequence

import jax.numpy as jnp
import numpy as np
import pandas as pd
import solve
import xarray as xr

from gaussianx.experiment import Config, Run
from gaussianx.gaussian import bosons
from gaussianx.models import ions

MOMENTA = np.linspace(0.0, 2 * np.pi, 4001)
# Panel, ξ, F_z and the printed phonon numbers n_c and n_s of the DMRG states of Fig. 3, at 48 sites and ν = 1/4.
PANELS = (
    ("a", 2.1, 1.6, 0.64, 0.51),
    ("b", -2.1, 0.6, 0.093, 0.52),
    ("c", -2.1, 1.2, 0.65, 0.75),
    ("d", -2.1, 1.5, 2.06, 0.5),
)


class Minimum(Config):
    """Stationary state reached from one spacing of `solve.start`. The spins may then pair at the same mean number."""

    N: int
    N_e: int
    xi: float
    F_z: float
    spacing: int
    paired: bool = False

    def compute(self, run: Run) -> tuple[dict, dict]:
        H = solve.model(self.N, self.xi, self.F_z)
        found = solve.minimize(H, solve.start(H, self.N_e, self.spacing))
        if self.paired:
            found = solve.minimize_paired(H, solve.paired(found.value), self.N_e)
        metrics = {
            "energy": float(found.objective),
            "residual": float(found.residual),
            "converged": bool(found.converged),
            "steps": int(found.steps),
        }
        return metrics, solve.observables(H, found.value)


def minima(N: int, N_e: int, xi: float, F_z: float, *, paired: bool = False) -> list[Minimum]:
    """The runs of one point, one for each spacing of the spins at the start."""
    return [Minimum(N=N, N_e=N_e, xi=xi, F_z=F_z, spacing=d, paired=paired) for d in range(1, N // N_e + 1)]


def lowest(runs: Sequence[Run]) -> tuple[dict, dict]:
    """Settings, energy per 2N, convergence and phonon numbers of the run of lowest energy, and its arrays."""
    run = min(runs, key=lambda run: run.metrics["energy"])
    config, arrays, metrics = run.config, run.load_arrays(), run.metrics
    n = arrays["density"]
    row = {
        **{key: getattr(config, key) for key in ("N", "N_e", "xi", "F_z", "paired", "spacing")},
        "energy_per_2N": metrics["energy"] / (2 * config.N),
        **{key: metrics[key] for key in ("residual", "converged")},
        "n_c": float(arrays["n_c"]),
        "n_s": float(arrays["n_s"]),
        "number_variance": float(np.sum(arrays["pairs"] - np.outer(n, n))),
    }
    return row, arrays


def panels(points: Sequence[Sequence[Run]]) -> pd.DataFrame:
    """Energies and phonon numbers of Fig. S4 with the printed phonon numbers of the DMRG states of Fig. 3."""
    printed = pd.DataFrame(PANELS, columns=["panel", "xi", "F_z", "n_c_DMRG", "n_s_DMRG"])
    return printed.merge(pd.DataFrame([lowest(runs)[0] for runs in points]), on=["xi", "F_z"], validate="one_to_many")


def textures(points: Sequence[Sequence[Run]]) -> xr.Dataset:
    """Densities and correlators Π of Figs. 3 and S4 for Slater and paired states."""
    found = [lowest(runs)[1] for runs in points]
    labels, xi, F_z, *_ = zip(*PANELS)
    shape = (len(labels), 2)
    return xr.Dataset(
        {
            "density": (("panel", "paired", "site"), np.stack([a["density"] for a in found]).reshape(*shape, -1)),
            "Pi": (("panel", "paired", "ion", "site"), np.stack([a["Pi"] for a in found]).reshape(*shape, 48, 48)),
        },
        {"panel": list(labels), "paired": [0, 1], "xi": ("panel", list(xi)), "F_z": ("panel", list(F_z))},
    )


def structure(points: Sequence[Sequence[Run]]) -> xr.Dataset:
    """Real part of the structure factor S44 divided by four, the scale of Fig. S5."""
    curves, rows = [], []
    for row, arrays in map(lowest, points):
        n, N = arrays["density"], row["N"]
        shifted = arrays["pairs"] - np.add.outer(n, n) / 2 + 0.25  # ⟨(n_i − 1/2)(n_j − 1/2)⟩
        distance = np.subtract.outer(np.arange(N), np.arange(N))
        weights = np.array([shifted[abs(distance) == d].sum() for d in range(N)]) / N
        curves.append(weights @ np.cos(np.outer(np.arange(N), MOMENTA)))
        rows.append(row)
    settings = {key: ("panel", [row[key] for row in rows]) for key in ("N_e", "xi", "F_z", "residual")}
    return xr.Dataset({"S": (("panel", "q"), np.stack(curves))}, {"panel": list("abc"), "q": MOMENTA, **settings})


def modes() -> xr.Dataset:
    r"""Frequencies and couplings $g_{in}$ of the normal modes (S7, S13) for Figs. 1 and S2."""
    xi, N = (3.0, 0.0, -0.9, -3.0), 48
    found = [bosons.harmonic_modes(ions.stiffness(N, 10.0**x, coefficient=1.0), jnp.eye(N)) for x in xi]
    omega, S_x, _ = map(np.stack, zip(*found))
    g = S_x * np.where(S_x[:, :1] < 0, -1, 1)  # the sign of a mode is arbitrary: the first site moves to positive x
    return xr.Dataset(
        {"omega": (("xi", "mode"), omega), "g": (("xi", "site", "mode"), g)},
        {"xi": list(xi), "mode": np.arange(1, N + 1), "site": np.arange(1, N + 1)},
    )


def exchange() -> pd.DataFrame:
    """Decay of the transverse exchange from site 24 (S8) for one and two times the printed stiffness, as in Fig. S1."""
    rows = []
    for coefficient in (1.0, 2.0):
        for beta in (0.1, 0.01, 0.001):
            J = np.asarray(ions.exchange(ions.stiffness(48, beta, coefficient=coefficient)))[23, 24:]
            rows += [(coefficient, beta, r, ratio) for r, ratio in enumerate(J / J[0], start=1)]
    return pd.DataFrame(rows, columns=["coefficient", "beta", "distance", "ratio"])
