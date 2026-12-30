"""Distances of our curves and flux maps from the published ones of `arXiv:1805.05190` in `data/`."""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

from gaussianx.experiment import read_arrays

DATA = Path(__file__).with_name("data")


def published() -> pd.DataFrame:
    """The columns figure, curve, x and y."""
    return pd.read_csv(DATA / "published.csv")


def spread(differences) -> dict:
    """The number of differences, their root mean square and their largest magnitude."""
    values = np.asarray(differences)
    return {"points": values.size, "rms": np.sqrt(np.mean(values**2)), "largest": np.max(np.abs(values))}


def compare_curves(ours: pd.DataFrame) -> pd.DataFrame:
    """Differences at the published abscissas, in the units of the axes: Fig. 1(a) shows the logarithm of base 10."""
    rows = []
    for (figure, curve), points in published().groupby(["figure", "curve"], sort=False):
        own = ours[(ours["figure"] == figure) & (ours["curve"] == curve)].sort_values("x")
        if len(own):
            scale = np.log10 if figure == "1a" else np.asarray
            differences = np.interp(points["x"], own["x"], scale(own["y"])) - scale(points["y"])
            rows.append({"figure": figure, "curve": curve, **spread(differences)})
    return pd.DataFrame(rows)


def averaged(times, values, centers) -> np.ndarray:
    """Averages of a curve around the times `centers`, with the weight cos^2 on a window of the width 0.2.

    They do not contain the oscillation of C2 in Fig. 6 with a period of 0.1 or less.
    """
    window = np.linspace(-0.1, 0.1, 201)
    weights = np.cos(np.pi * window / 0.2) ** 2
    return np.interp(np.add.outer(centers, window), times, values) @ (weights / weights.sum())


def compare_in_time(times, ours, published_times, values, windows) -> list[dict]:
    """Differences of an evolution in windows of the time, with time on the first axis of `ours` and `values`.

    The published time axes start late. The time of our state at their origin is fitted in the first window. Every
    row holds the ends `from` and `to` of a window, this time as `origin`, and the `spread`. Published times for which
    we have no state after the shift do not count.
    """
    evolution = CubicSpline(times, ours)

    def differences(late, start, stop):
        inside = (published_times >= start) & (published_times <= stop)
        inside &= (published_times + late >= times[0]) & (published_times + late <= times[-1])
        return evolution(published_times[inside] + late) - values[inside]

    def misfit(late):
        return spread(differences(late, *windows[0]))["rms"]

    late = minimize_scalar(misfit, bounds=(-0.05, 0.15), method="bounded").x
    return [{"from": a, "to": b, "origin": late, **spread(differences(late, a, b))} for a, b in windows]


def compare_maps(flux: xr.DataArray, windows) -> pd.DataFrame:
    """Differences of the electric flux from the color maps, over time and link."""
    maps = read_arrays(DATA / "published_flux.nc")["flux"]
    rows = []
    for panel in flux["panel"].values:
        ours, theirs = flux.sel(panel=panel), maps.sel(panel=panel)
        found = compare_in_time(ours["time"].values, ours.values, theirs["time"].values, theirs.values, windows)
        rows += [{"figure": panel, "curve": "flux", **row} for row in found]
    return pd.DataFrame(rows)
