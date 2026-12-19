"""Thermal spin correlations of the doped Fermi-Hubbard model from sampled Gaussian states.

Applies the thermal sampling of Cruz, Cirac & Wild (arXiv:2611.19313, Secs. IV and V) to the square-lattice
Hubbard model at U/t = 6.5 and compares with exact diagonalization on the 8-site tilted cluster and with the
spin correlations measured by Chalopin et al. (arXiv:2412.17801, Fig. 2a).

    .venv/bin/python benchmarks/hubbard_thermal/run_hubbard_thermal.py --suite exact
    .venv/bin/python benchmarks/hubbard_thermal/run_hubbard_thermal.py --suite experiment
    .venv/bin/python benchmarks/hubbard_thermal/run_hubbard_thermal.py --suite plot

`--shard I N` runs the points of residue class I modulo N. All energies are per site in units of t.
"""

from __future__ import annotations

import argparse
import csv
import itertools
from pathlib import Path
import time
import zlib

import jax
import numpy as np

from gaussianx.experiment import Config, records, sweep
from gaussianx.lattice import PeriodicLattice
from gaussianx.models.hubbard_beyond_mf import (
    HubbardThermalSpec,
    igasampling_hubbard,
    subspace_sampling_hubbard,
)
from gaussianx.plotting import savepdf, style

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
U_OVER_T = 6.5
EXACT_T = (0.25, 0.5, 1.0)
EXPERIMENT_T = (0.27, 0.41, 0.55)
EXPERIMENT_DOPING = (0.0, 7.5, 15.0)


class Point(Config):
    """One sampled thermal state: `method` is `tdvp` (single Gaussian per sample) or `subspace`."""

    method: str
    lattice: str
    n_particles: int
    T: float
    U: float = U_OVER_T
    chains: int = 16
    burnin_sweeps: int = 30
    sweeps: int = 200

    @property
    def seed(self) -> int:
        return zlib.crc32(f"{self.method}-{self.lattice}-{self.n_particles}-{self.T:.3f}".encode()) % 2**31


def lattice_of(name: str) -> PeriodicLattice:
    if name == "tilted8":
        return PeriodicLattice.tilted_8()
    lx, ly = map(int, name.split("x"))
    return PeriodicLattice.square(lx, ly)


def compute(cfg: Point, run) -> tuple[dict, dict]:
    """Sample one point; a sweep is one proposal per site and chain."""
    spec = HubbardThermalSpec(lattice_of(cfg.lattice), U=cfg.U, n_particles=cfg.n_particles)
    sampler = {"tdvp": igasampling_hubbard, "subspace": subspace_sampling_hubbard}[cfg.method]
    L = spec.n_sites
    t0 = time.perf_counter()
    r = sampler(
        spec, 1.0 / cfg.T, n_chains=cfg.chains, n_burnin=cfg.burnin_sweeps * L, n_samples=cfg.sweeps * L, seed=cfg.seed
    )
    metrics = {
        "seed": cfg.seed,
        "accept": r["accept_rate"],
        "wall_s": time.perf_counter() - t0,
        "energy": float(r["energy"]),
        "energy_err": float(r["energy_err"]),
        "double_occupancy": float(r["double_occupancy"]),
        "double_occupancy_err": float(r["double_occupancy_err"]),
    }
    if "dim" in r:
        metrics["dim"] = r["dim"]
    arrays = {
        "shells": np.asarray(r["shells"]),
        "spin_corr": np.asarray(r["spin_corr"]),
        "spin_corr_err": np.asarray(r["spin_corr_err"]),
    }
    return metrics, arrays


def exact_grid() -> list[Point]:
    return [
        Point(method=m, lattice="tilted8", n_particles=n, T=T, chains=c, sweeps=s)
        for (m, c, s), n, T in itertools.product((("tdvp", 32, 400), ("subspace", 8, 60)), (8, 6), EXACT_T)
    ]


def experiment_grid() -> list[Point]:
    grid = [
        Point(method=m, lattice="4x4", n_particles=n, T=T, chains=c, burnin_sweeps=b, sweeps=s)
        for (m, c, b, s), n, T in itertools.product(
            (("tdvp", 32, 30, 300), ("subspace", 8, 10, 40)), (16, 15, 14, 13), EXPERIMENT_T
        )
    ]
    grid += [
        Point(method="tdvp", lattice="6x6", n_particles=n, T=T, chains=8, burnin_sweeps=20, sweeps=80)
        for n, T in itertools.product((36, 34, 32, 30), EXPERIMENT_T)
    ]
    return grid


# ---------------------------------------------------------------------------
# Exact canonical ensemble on small clusters
# ---------------------------------------------------------------------------


def _hop_matrix(hopping: np.ndarray, states: list[int]) -> np.ndarray:
    """One-body operator in the basis of bit strings `states` of one spin species."""
    L = hopping.shape[0]
    index = {s: k for k, s in enumerate(states)}
    H = np.zeros((len(states), len(states)))
    for k, s in enumerate(states):
        for j, i in itertools.product(range(L), repeat=2):
            if i == j or hopping[i, j] == 0 or not (s >> j) & 1 or (s >> i) & 1:
                continue
            lo, hi = min(i, j), max(i, j)
            between = bin(s & (((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1))).count("1")
            H[index[s ^ (1 << j) ^ (1 << i)], k] += hopping[i, j] * (-1) ** between
    return H


def exact_canonical(spec: HubbardThermalSpec, temperatures) -> dict[str, np.ndarray]:
    """Energy and double occupancy per site and shell-averaged <S_i.S_j> = 3 <S^z_i S^z_j> at fixed particle number."""
    L, N = spec.n_sites, spec.n_particles
    hopping = np.asarray(spec.hopping)
    weights = np.asarray(spec.shell_weights)
    sectors = []
    for n_up in range(max(0, N - L), min(L, N) + 1):
        basis = [
            [sum(1 << i for i in c) for c in itertools.combinations(range(L), n)] for n in (n_up, N - n_up)
        ]
        occ = [np.array([[(s >> i) & 1 for i in range(L)] for s in b], dtype=float) for b in basis]
        n_u = np.repeat(occ[0], len(basis[1]), axis=0)
        n_d = np.tile(occ[1], (len(basis[0]), 1))
        H = np.kron(_hop_matrix(hopping, basis[0]), np.eye(len(basis[1])))
        H += np.kron(np.eye(len(basis[0])), _hop_matrix(hopping, basis[1]))
        doubles = (n_u * n_d).sum(axis=1)
        H[np.diag_indices_from(H)] += spec.U * doubles
        w, V = np.linalg.eigh(H)
        sz = 0.5 * (n_u - n_d)
        szsz = np.einsum("xi,rij,xj->rx", sz, weights, sz)
        sectors.append((w, (doubles / L) @ V**2, szsz @ V**2))
    e0 = min(w.min() for w, _, _ in sectors)
    out = {"energy": [], "double_occupancy": [], "spin_corr": []}
    for T in temperatures:
        boltz = [np.exp(-(w - e0) / T) for w, _, _ in sectors]
        Z = sum(b.sum() for b in boltz)
        out["energy"].append(sum((b * s[0]).sum() for b, s in zip(boltz, sectors)) / Z / L)
        out["double_occupancy"].append(sum((b * s[1]).sum() for b, s in zip(boltz, sectors)) / Z)
        out["spin_corr"].append(3.0 * sum((s[2] * b).sum(axis=1) for b, s in zip(boltz, sectors)) / Z)
    return {k: np.asarray(v) for k, v in out.items()}


# ---------------------------------------------------------------------------
# Tables and figures
# ---------------------------------------------------------------------------


def _rows(runs_) -> list[dict]:
    rows = []
    for run, rec in zip(runs_, records(runs_)):
        arr = run.load_arrays()
        for d2, c, err in zip(arr["shells"], arr["spin_corr"], arr["spin_corr_err"]):
            L = lattice_of(rec["lattice"]).n_sites
            rows.append(
                {
                    "method": rec["method"],
                    "lattice": rec["lattice"],
                    "n_particles": rec["n_particles"],
                    "doping_percent": 100.0 * (1.0 - rec["n_particles"] / L),
                    "T": rec["T"],
                    "d2": int(d2),
                    # C = 4 <S^z S^z> = (4/3) <S.S>, the normalization of arXiv:2412.17801
                    "C": 4.0 / 3.0 * float(c),
                    "C_err": 4.0 / 3.0 * float(err),
                    "energy": rec["energy"],
                    "energy_err": rec["energy_err"],
                    "double_occupancy": rec["double_occupancy"],
                    "accept": rec["accept"],
                }
            )
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()})


def _read_csv(path: Path) -> list[dict]:
    def parse(v):
        try:
            return float(v)
        except ValueError:
            return v

    with open(path, newline="") as f:
        return [{k: parse(v) for k, v in row.items()} for row in csv.DictReader(f)]


def export_exact(runs_) -> None:
    rows = _rows(runs_)
    for n in (8, 6):
        spec = HubbardThermalSpec(lattice_of("tilted8"), U=U_OVER_T, n_particles=n)
        ed = exact_canonical(spec, EXACT_T)
        for k, T in enumerate(EXACT_T):
            for s, d2 in enumerate(spec.shells):
                rows.append(
                    {
                        "method": "exact",
                        "lattice": "tilted8",
                        "n_particles": n,
                        "doping_percent": 100.0 * (1.0 - n / 8),
                        "T": T,
                        "d2": d2,
                        "C": 4.0 / 3.0 * float(ed["spin_corr"][k, s]),
                        "C_err": 0.0,
                        "energy": float(ed["energy"][k]),
                        "energy_err": 0.0,
                        "double_occupancy": float(ed["double_occupancy"][k]),
                        "accept": 1.0,
                    }
                )
    _write_csv(HERE / "exact_tilted8.csv", rows)


def _interpolate_doping(rows: list[dict], method: str, lattice: str, T: float, doping: float) -> dict[int, tuple]:
    """Linear interpolation in doping between the two nearest simulated particle numbers, per shell."""
    pts = [r for r in rows if r["method"] == method and r["lattice"] == lattice and abs(r["T"] - T) < 1e-9]
    dopings = sorted({r["doping_percent"] for r in pts})
    if not dopings or doping > dopings[-1] + 1e-9:
        return {}
    hi = next(d for d in dopings if d >= doping - 1e-9)
    lo = max((d for d in dopings if d <= doping + 1e-9), default=hi)
    w = 0.0 if hi == lo else (doping - lo) / (hi - lo)
    out = {}
    for d2 in sorted({int(r["d2"]) for r in pts}):
        a = next(r for r in pts if r["doping_percent"] == lo and int(r["d2"]) == d2)
        b = next(r for r in pts if r["doping_percent"] == hi and int(r["d2"]) == d2)
        out[d2] = ((1 - w) * a["C"] + w * b["C"], np.hypot((1 - w) * a["C_err"], w * b["C_err"]))
    return out


def plot() -> None:
    import matplotlib.pyplot as plt

    colors = {"exact": "#191919", "tdvp": "#257de0", "subspace": "#f47230", "experiment": "#191919", "dqmc": "#8a8a8a"}
    labels = {"tdvp": "Gaussian sampling", "subspace": "subspace correction"}

    exact_path, exp_path = HERE / "exact_tilted8.csv", HERE / "hubbard_thermal.csv"
    with style():
        if exact_path.exists():
            rows = _read_csv(exact_path)
            fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True)
            for ax, n in zip(axes, (8, 6)):
                for method in ("exact", "tdvp", "subspace"):
                    pts = sorted(
                        (r for r in rows if r["method"] == method and r["n_particles"] == n and r["d2"] == 1),
                        key=lambda r: r["T"],
                    )
                    ax.errorbar(
                        [r["T"] for r in pts], [-r["C"] for r in pts], [r["C_err"] for r in pts],
                        marker="o", ms=3.5, lw=1.0, color=colors[method], label=labels.get(method, "exact"),
                    )
                ax.set_xlabel("$T/t$")
                ax.set_title(f"8 sites, $N_e = {n}$", fontsize=9)
            axes[0].set_ylabel(r"$-C(1) = -4\langle S^z_i S^z_j\rangle_{\rm nn}$")
            axes[0].legend(frameon=False)
            fig.tight_layout()
            savepdf(fig, HERE / "fig_exact_tilted8.pdf")
            plt.close(fig)

        if exp_path.exists():
            rows = _read_csv(exp_path)
            ref = _read_csv(HERE / "chalopin_2024_fig2a.csv")
            fig, axes = plt.subplots(3, 3, figsize=(7.2, 6.0), sharex=True)
            for (a, T), (b, doping) in itertools.product(enumerate(EXPERIMENT_T), enumerate(EXPERIMENT_DOPING)):
                ax = axes[a, b]
                sel = [r for r in ref if abs(r["T"] - T) < 1e-9 and abs(r["doping_percent"] - doping) < 1e-9]
                for series, kw in (("dqmc", {"lw": 1.0}), ("experiment", {"marker": "o", "ms": 3.5, "ls": "none"})):
                    pts = sorted((r for r in sel if r["series"] == series), key=lambda r: r["d2"])
                    if pts:
                        err = [r["C_err"] or 0.0 for r in pts] if series == "experiment" else None
                        ax.errorbar(
                            [np.sqrt(r["d2"]) for r in pts], [r["C"] for r in pts], err,
                            color=colors[series], label=series if series == "dqmc" else "experiment", **kw,
                        )
                for method, lattice, marker in (("tdvp", "6x6", "s"), ("tdvp", "4x4", "^"), ("subspace", "4x4", "D")):
                    c = _interpolate_doping(rows, method, lattice, T, doping)
                    if c:
                        d2 = np.array(sorted(c))
                        ax.errorbar(
                            np.sqrt(d2), [(-1) ** k * c[k][0] for k in d2], [c[k][1] for k in d2],
                            marker=marker, ms=3.5, lw=0.8, color=colors[method], mfc="none" if lattice == "4x4" else None,
                            label=labels[method] + ", $" + lattice.replace("x", r"\times ") + "$",
                        )
                ax.set_yscale("symlog", linthresh=0.01)
                ax.set_xlim(0.8, 4.4)
                ax.set_title(f"$T/t \\approx {T}$, $\\delta = {doping:g}\\%$", fontsize=8)
                if a == 2:
                    ax.set_xlabel("$|\\mathbf{d}|$")
                if b == 0:
                    ax.set_ylabel(r"$(-1)^{|\mathbf{d}|^2} C(\mathbf{d})$")
            axes[0, 0].legend(frameon=False, fontsize=6)
            fig.tight_layout()
            savepdf(fig, HERE / "fig_chalopin_2024_fig2a.pdf")
            plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite", choices=("exact", "experiment", "plot"), default="plot")
    parser.add_argument("--shard", type=int, nargs=2, metavar=("I", "N"), default=None)
    args = parser.parse_args()
    shard = tuple(args.shard) if args.shard else None
    with jax.enable_x64():
        if args.suite == "exact":
            done = sweep(exact_grid(), compute, root=RUNS, shard=shard)
            if shard is None:
                export_exact(done)
        elif args.suite == "experiment":
            done = sweep(experiment_grid(), compute, root=RUNS, shard=shard)
            if shard is None:
                _write_csv(HERE / "hubbard_thermal.csv", _rows(done))
    if args.suite == "plot" or shard is None:
        plot()


if __name__ == "__main__":
    main()
