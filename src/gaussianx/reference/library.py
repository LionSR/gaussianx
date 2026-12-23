r"""Results of the reference library: one directory per method, one run per problem.

```text
<library>/<method>/<slug>-<digest>/
    config.json     # the Problem
    metrics.json    # lowest energy, dimension, source, date, cost
    arrays.nc       # NetCDF4 arrays named in FIELDS, with their meaning as attributes
```

A result of a problem has the same directory name under every method. Its arrays have one of
two leading axes:

- `level`: energies with their `multiplicity`, conserved numbers and observables. The complete
  list gives the Gibbs state at every temperature and chemical potential. A ground state by a
  method that does not count states is one level without `multiplicity`. Levels estimated from
  random vectors have real multiplicities and the index of their vector in `sample`.
- `beta`: a table against the inverse temperature, for methods without levels. The standard
  error of an array `name` is `name_err`.

An observable of two sites has one value for each class of symmetry-related pairs. The matrix
`pair_class` gives the class of each pair and `position` the coordinates of each site.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import jax
import numpy as np

from ..experiment import Run, data_root, records, replace, write_arrays
from ..fock import renyi2_weights
from .problem import Problem, Sector

FIELDS = {
    "energy": "total energy",
    "multiplicity": "number of states with this energy",
    "sample": "index of the random vector that the level comes from, -1 for an exact level",
    "n_dn": "number of down fermions",
    "n_up": "number of up fermions",
    "n": "number of fermions",
    "sz": "total S^z",
    "beta": "inverse temperature",
    "free_energy": "-ln(Z) / beta",
    "entropy": "von Neumann entropy in nats",
    "renyi2": "Renyi-2 entropy -ln tr(rho^2) in nats",
    "heat_capacity": "derivative of the energy by the temperature",
    "double_occupancy": "<n_up n_dn> averaged over the sites",
    "x": "<sigma^x> averaged over the sites",
    "z": "<sigma^z> averaged over the sites",
    "one_body": "real part of <c^dagger_i c_j>, summed over the spins",
    "nn": "<n_i n_j>, n summed over the spins",
    "szsz": "<S^z_i S^z_j>, S = sigma / 2",
    "sxsx": "<S^x_i S^x_j>, S = sigma / 2",
    "xx": "<sigma^x_i sigma^x_j>",
    "yy": "<sigma^y_i sigma^y_j>",
    "zz": "<sigma^z_i sigma^z_j>",
    "sx2": "<(sum_i S^x_i)^2>",
    "sz2": "<(sum_i S^z_i)^2>",
    "sx2_staggered": "<(sum_i (-1)^(x+y) S^x_i)^2>",
    "sz2_staggered": "<(sum_i (-1)^(x+y) S^z_i)^2>",
    "z2": "<(sum_i sigma^z_i)^2>",
    "z2_staggered": "<(sum_i (-1)^(x+y) sigma^z_i)^2>",
}
# Observables of two sites.
PAIRS = ("one_body", "nn", "szsz", "sxsx", "xx", "yy", "zz")
# Moments that follow from an observable of two sites, each with its staggered form.
MOMENTS = {"szsz": "sz2", "sxsx": "sx2", "zz": "z2"}
# Levels closer than this, relative to the largest energy, are one level.
TIED = 1e-10


def library_root() -> Path:
    """The library: `$GAUSSIANX_DATA/reference`, or `~/.cache/gaussianx/reference` without the variable."""
    if os.environ.get("GAUSSIANX_DATA"):
        return data_root("reference")
    return Path.home() / ".cache" / "gaussianx" / "reference"


def merge_levels(levels: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Sort levels by energy and unite equal ones: add their multiplicities and average all other arrays.

    The averages over a whole degenerate level do not depend on the basis chosen inside it, so
    the result is the same for every choice of symmetry blocks.
    """
    order = np.argsort(levels["energy"], kind="stable")
    energy, count = levels["energy"][order], levels["multiplicity"][order]
    start = np.flatnonzero(np.diff(energy, prepend=-np.inf) > TIED * max(1.0, np.abs(energy).max()))
    total = np.add.reduceat(count, start)
    out = {}
    for name, values in levels.items():
        shape = (-1,) + (1,) * (values.ndim - 1)
        out[name] = np.add.reduceat(values[order] * count.reshape(shape), start) / total.reshape(shape)
    return out | {"multiplicity": total}


@jax.jit
def _renyi2_weights(gap: jax.Array, beta: jax.Array, count: jax.Array) -> jax.Array:
    """`fock.renyi2_weights` for one temperature after another, which needs less memory than `jax.vmap`."""
    return jax.lax.map(lambda b: renyi2_weights(gap, b, count), beta)


@dataclass(frozen=True)
class Result:
    """Stored result of a `Problem`: the arrays named in `FIELDS`, and the cost and provenance in `metrics`."""

    problem: Problem
    method: str
    arrays: dict[str, np.ndarray]
    metrics: dict[str, Any] = field(repr=False)
    run: Run = field(repr=False)

    @property
    def energy(self) -> float:
        """Lowest total energy stored: the ground-state energy, unless the result is a table."""
        return float(self.arrays["energy"].min())

    @property
    def degeneracy(self) -> int:
        """Number of ground states in the sector."""
        if "multiplicity" not in self.arrays:
            raise ValueError(f"{self.run.path.name} by {self.method} does not count states.")
        energy = self.arrays["energy"]
        tied = energy - energy.min() <= TIED * max(1.0, np.abs(energy).max())
        return round(self.arrays["multiplicity"][tied].sum())

    def on_sites(self, name: str) -> np.ndarray:
        """An observable of two sites as matrices, shape `(..., n_sites, n_sites)`."""
        return self.arrays[name][..., self.arrays["pair_class"]]

    def _spectrum(self, mu: float) -> tuple[np.ndarray, float, np.ndarray]:
        r"""Excitation energies of $H - \mu Q$, its lowest energy and the multiplicities."""
        model, count = self.problem.model, self.arrays.get("multiplicity")
        if count is None or round(count.sum()) != self.problem.dimension:
            raise ValueError(f"{self.run.path.name} by {self.method} does not hold every level of the sector.")
        if mu and not model.numbers:
            raise ValueError(f"{type(model).__name__} conserves no number that `mu` could couple to.")
        energy = self.arrays["energy"] - mu * sum(self.arrays[k] for k in model.numbers)
        gap = energy - energy.min()
        gap[gap <= TIED * max(1.0, np.abs(energy).max())] = 0.0
        return gap, float(energy.min()), count

    def _averages(self, weights: np.ndarray) -> dict[str, np.ndarray]:
        """Means of the stored arrays over the levels, observables of two sites as matrices with their moments."""
        names = FIELDS.keys() & self.arrays.keys() - {"multiplicity", "sample"}
        means = {k: np.tensordot(weights, self.arrays[k], axes=1) for k in names}
        means = {k: v[..., self.arrays["pair_class"]] if k in PAIRS else v for k, v in means.items()}
        sign = (-1.0) ** self.arrays["position"].sum(axis=1)
        for pair, moment in MOMENTS.items():
            if pair in means:
                means[moment] = means[pair].sum(axis=(-2, -1))
                means[f"{moment}_staggered"] = np.einsum("...ij,i,j->...", means[pair], sign, sign)
        return means

    def _with_errors(
        self, average: Callable[[np.ndarray], dict[str, np.ndarray]], count: np.ndarray
    ) -> dict[str, np.ndarray]:
        """`average(count)`, with jackknife errors over the random vectors if the levels come from samples."""
        out = average(count)
        if (sample := self.arrays.get("sample")) is None:
            return out
        n = sample.max() + 1  # 0 if every level is exact
        left_out = [average(np.where(sample < 0, 1.0, (sample != s) * n / (n - 1)) * count) for s in range(n)] or [out]
        with np.errstate(invalid="ignore"):  # the free energy at beta = 0 is infinite
            errors = {k: np.sqrt(len(left_out) - 1) * np.std([x[k] for x in left_out], axis=0) for k in out if k != "beta"}
        return out | {f"{k}_err": v for k, v in errors.items()}

    def thermal(self, beta: float | Sequence[float], *, mu: float = 0.0) -> dict[str, np.ndarray]:
        r"""Averages in the Gibbs state $e^{-\beta (H - \mu Q)} / Z$, computed from the stored levels.

        `beta` may be `inf`, and its shape comes first in every array returned. $Q$ is the number
        of fermions, or the total $S^z$ of a `Heisenberg` model, for which `mu` is the magnetic field.
        `free_energy` is $-\beta^{-1} \ln Z$ and `heat_capacity` is $\beta^2 \mathrm{cov}(H, H - \mu Q)$.
        Levels from random vectors add the standard error `name_err` of every array.
        """
        gap, lowest, count = self._spectrum(mu)
        beta = np.asarray(beta, float)
        with np.errstate(invalid="ignore"):  # inf * 0 of the ground states, which `where` replaces
            boltzmann = np.exp(np.where(gap == 0, 0.0, -beta[..., None] * gap))

        @np.errstate(divide="ignore", invalid="ignore")  # beta = 0 and beta = inf
        def average(count: np.ndarray) -> dict[str, np.ndarray]:
            weights = boltzmann * count
            z = weights.sum(axis=-1)
            weights /= z[..., None]
            out = {"beta": beta} | self._averages(weights)
            excitation = weights @ gap
            covariance = weights @ (self.arrays["energy"] * gap) - out["energy"] * excitation
            out["free_energy"] = lowest - np.log(z) / beta
            out["entropy"] = np.log(z) + np.where(excitation > 0, beta * excitation, 0.0)
            out["heat_capacity"] = np.where(np.isinf(beta), 0.0, beta**2 * covariance)
            out["renyi2"] = np.log(z) - np.log((weights * boltzmann).sum(axis=-1))
            return out

        return self._with_errors(average, count)

    def renyi2(self, beta: float | Sequence[float], *, mu: float = 0.0) -> dict[str, np.ndarray]:
        r"""Averages in the state that minimizes $\beta \langle H - \mu Q \rangle - S_2$, computed from the stored levels.

        Its spectrum is `fock.renyi2_weights`, and `free_energy` is $\langle H - \mu Q \rangle - S_2 / \beta$.
        """
        from scipy.special import entr

        gap, lowest, count = self._spectrum(mu)
        beta = np.asarray(beta, float)

        def average(count: np.ndarray) -> dict[str, np.ndarray]:
            with jax.enable_x64():
                p = np.asarray(_renyi2_weights(gap, beta.ravel(), count))
            p = p.reshape(*beta.shape, -1)
            out = {"beta": beta} | self._averages(count * p)
            out["renyi2"] = -np.log((count * p**2).sum(axis=-1))
            out["entropy"] = (count * entr(p)).sum(axis=-1)
            with np.errstate(divide="ignore"):
                out["free_energy"] = lowest + (count * p) @ gap - out["renyi2"] / beta
            return out

        return self._with_errors(average, count)


def _read(run: Run, problem: Problem, method: str) -> Result | None:
    """The part of a complete run that answers `problem`, or `None` for a table of another problem."""
    arrays = run.load_arrays()
    if run.load_config(Problem) != problem:
        if "multiplicity" not in arrays:
            return None
        rows = np.ones(len(arrays["energy"]), bool)
        for k in problem.model.numbers:
            if (value := getattr(problem.sector, k)) is not None:
                rows &= arrays[k] == value
        sites = {k: arrays.pop(k) for k in ("pair_class", "position") if k in arrays}
        levels = {k: v[rows] for k, v in arrays.items()}
        if problem.target == "ground":
            levels.pop("sample", None)  # the lowest states do not come from random vectors
            levels = {k: v[:1] for k, v in merge_levels(levels).items()}
        arrays = sites | levels
    return Result(problem=problem, method=method, arrays=arrays, metrics=run.metrics, run=run)


def lookup(problem: Problem, method: str = "ed", *, root: str | Path | None = None) -> Result | None:
    """The stored result of `problem` by `method`, or `None`.

    All levels of the sector, or of the whole Hilbert space, also answer the question about the
    ground state and about any smaller sector.
    """
    folder = (library_root() if root is None else Path(root)) / method
    larger = (replace(problem, target="thermal"), replace(problem, target="thermal", sector=Sector()))
    for candidate in dict.fromkeys((problem, *larger)):
        run = Run.of(candidate, folder)
        if run.complete and (result := _read(run, problem, method)) is not None:
            return result
    return None


def save(
    problem: Problem,
    arrays: Mapping[str, Any],
    *,
    method: str,
    source: str,
    file: str | Path | None = None,
    root: str | Path | None = None,
    **metrics: Any,
) -> Result:
    """Store the result of `problem` by `method`, replacing an earlier one.

    `arrays` needs `energy`, and may hold any other array of `FIELDS`. A table also needs `beta`,
    and levels need their `multiplicity`, except for a single ground state. The levels of a
    `thermal` problem must be complete. Levels need the conserved numbers of the model, except for
    those that the sector fixes. `source` says where the numbers come from: a program with its
    settings, or a publication. Give the original `file` of imported data to record its name and
    SHA-256. Further keywords are stored in `metrics.json`.
    """
    import xarray as xr

    arrays = {k: np.asarray(v) for k, v in arrays.items()}
    if unknown := {k.removesuffix("_err") for k in arrays} - set(FIELDS):
        raise ValueError(f"Unknown arrays {sorted(unknown)}. Use the names in reference.FIELDS, or add one there.")
    table, counted = "beta" in arrays, "multiplicity" in arrays
    if "energy" not in arrays or (table and counted):
        raise ValueError("Expected `energy` with `multiplicity` for levels, or with `beta` for a table.")
    if not (table or counted) and (problem.target == "thermal" or arrays["energy"].shape != (1,)):
        raise ValueError("Only a single ground state may come without `multiplicity` or `beta`.")
    if counted and problem.target == "thermal" and round(arrays["multiplicity"].sum()) != problem.dimension:
        raise ValueError(f"The levels hold {arrays['multiplicity'].sum():g} of {problem.dimension} states.")
    axis = "beta" if table else "level"
    for k in problem.model.numbers:
        if (fixed := getattr(problem.sector, k)) is not None:
            arrays[k] = np.full(len(arrays["energy"]), fixed)
        elif axis == "level" and k not in arrays:
            raise ValueError(f"Levels of every sector need the conserved number `{k}`.")
    lattice = problem.lattice
    data = {}
    for k, v in arrays.items():
        name = k.removesuffix("_err")
        text = FIELDS[name] if k == name else f"standard error of {name}"
        data[k] = ((axis, "pair") if name in PAIRS else (axis,), v, {"long_name": text})
    data["pair_class"] = (("site", "site_2"), lattice.pair_classes(), {"long_name": "index along `pair` of each pair of sites"})
    data["position"] = (("site", "axis"), lattice.positions, {"long_name": "integer coordinates of the sites"})
    dataset = xr.Dataset(data, attrs={"title": f"{problem.slug} by {method}", "source": source, "units": "hbar = k_B = 1"})

    run = Run.of(problem, (library_root() if root is None else Path(root)) / method)
    run.metrics_path.unlink(missing_ok=True)  # incomplete until the new arrays are written
    run.record(problem)
    write_arrays(run.arrays_path, dataset)
    metrics = {"energy": float(arrays["energy"].min()), "dimension": problem.dimension, "source": source} | metrics
    if file is not None:
        metrics |= {"file": Path(file).name, "sha256": hashlib.sha256(Path(file).read_bytes()).hexdigest()}
    run.save_metrics(metrics | {"date": datetime.now(UTC).isoformat(timespec="seconds")})
    return _read(run, problem, method)


def catalog(root: str | Path | None = None) -> list[dict[str, Any]]:
    """One flat record for every stored result, with its method, the fields of its problem and its metrics."""
    root = library_root() if root is None else Path(root)
    return [{"method": folder.name} | row for folder in sorted(root.glob("*/")) for row in records(root=folder)]


__all__ = ["FIELDS", "PAIRS", "Result", "catalog", "library_root", "lookup", "merge_levels", "save"]
