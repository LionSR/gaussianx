"""Spectral data for the square lattice in arXiv:1205.5113v1."""

import numpy as np
import xarray as xr

from gaussianx.experiment import read_arrays, write_arrays


def _write(path, fields, coords, description):
    dataset = xr.Dataset(
        fields,
        coords=coords,
        attrs=dict(
            source="arXiv:1205.5113v1",
            description=description,
            conventions="Hopping t = 1. Lattice spacing a = 1. Periodic square lattice.",
        ),
    )
    for key in dataset.variables:
        unit = "t"
        if key in ("kx", "ky") or key.endswith(("_ticks", "_path_s")):
            unit = "1/a"
        elif key.endswith("_spec"):
            unit = "1/t"
        elif key == "vertex" or key.startswith("rank"):
            unit = "1"
        dataset[key].attrs["units"] = unit
    write_arrays(path, dataset)


def frequencies(path, values):
    """The dimension of the tangent block can depend on the stationary state."""
    k = 2 * np.pi * np.arange(31) / 31
    coords = dict(kx=k, ky=k)
    fields = {}
    for key, data in values.items():
        dims = ("kx", "ky")
        if data.ndim == 3:
            rank = f"rank{data.shape[-1]}"
            coords[rank] = np.arange(1, data.shape[-1] + 1)
            dims += (rank,)
        fields[key] = (dims, data)
    description = (
        "Frequencies in increasing order. Names give the response convention, "
        "interaction u and chemical potential mu in the notation of the comparison. "
        "The reversed branch changes the sign of the variation of the mean field."
        if len(coords) > 2
        else "Attractive Hubbard model. Half of the quasiparticle energy E(k) "
        "in the unshifted BCS convention. The names give u and mu."
    )
    _write(path, fields, coords, description)


def collective(path, **values):
    """Use cumulative distance along the momentum path on each finite lattice."""
    coords = {"vertex": ["Gamma", "X", "M", "Gamma_return"]}
    fields = {}
    for key, data in values.items():
        phase = key.split("_", 1)[0]
        if key.endswith(("_path_s", "_w_grid")):
            coords[key] = data
            continue
        dims = (phase + "_path_s",)
        if key.endswith("_spec"):
            dims += (phase + "_w_grid",)
        if key.endswith("_ticks"):
            dims = ("vertex",)
        fields[key] = (dims, data)
    _write(
        path,
        fields,
        coords,
        "Collective modes (coll), two-quasiparticle thresholds (edge) and spectral "
        "weights (spec). The path joins the nearest allowed points to Gamma, X, M, Gamma. "
        "BCS uses 31 by 31 sites and AFM uses 32 by 32 sites. heis16 is the spin-wave "
        "dispersion at exchange 4t^2/U with U/t = 16.",
    )


def load(path):
    return {key: v.values for key, v in read_arrays(path).variables.items()}
