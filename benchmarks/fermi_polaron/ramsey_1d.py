"""Ramsey overlap and absorption spectra of the 1D Fermi polaron (arXiv:2008.02416, Fig. 3(c-f)).

Each `Point` (fermion number, total momentum, time step, momentum cutoff) is one cached
trajectory under `runs/`. `--point i` computes point `i` of `POINTS`, so a job array covers
the list without duplicated work; `--summarize` reads the cached runs and writes

- `data_2008/fig3_ramsey.json`: residues, plasmon-magnon gap, spectral peaks and errors per point,
- `data_2008/fig3_ramsey_traces.csv` and `data_2008/fig3_ramsey_spectra.csv`: the published-size
  point ($N = 251$) exactly as plotted by `reproduce_1d_figures.py`.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.experiment import Config, Run, cache_or_run, run_cli, write_rows
from gaussianx.models import fermi_polaron as fp

OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR / "data_2008"
RUNS_DIR = OUT_DIR / "runs"
OMEGA = np.linspace(-0.5, 4.0, 1126)  # omega t_F, relative to the ground-state frequency
ETA = {0.0: 0.008, 1.0: 0.02}  # Lorentzian damping (E_F) of A_omega for Q = 0 and Q = k_F


class Point(Config):
    """One Ramsey trajectory: gamma = 5, M = m (Fig. 1 parameters) and T = 140 t_F."""

    N: int = 251
    q_over_kF: float = 0.0
    dt_tF: float = 0.05
    lam_mult: float = 5.0
    T_tF: float = 140.0
    gamma: float = 5.0
    M: float = 1.0

    @property
    def slug(self) -> str:
        return f"ramsey-N{self.N}-Q{self.q_over_kF:g}-dt{self.dt_tF:g}-lam{self.lam_mult:g}"


TARGET = Point()
POINTS = [
    *(Point(N=n, q_over_kF=q) for n in (151, 201, 251) for q in (0.0, 1.0)),
    *(Point(dt_tF=0.025, q_over_kF=q) for q in (0.0, 1.0)),
    *(Point(lam_mult=10.0, q_over_kF=q) for q in (0.0, 1.0)),
]


class Cli(Config):
    """Compute one or all Ramsey points, or summarize the cached runs."""

    point: int | None = None
    """Index into POINTS to compute; omit to compute every point."""
    summarize: bool = False
    """Write the data_2008 tables from the cached runs instead of computing."""


def compute(p: Point) -> Run:
    def body(run: Run):
        start = time.perf_counter()
        with jax.enable_x64():
            H0 = fp.FermiPolaron1D.ring(N=p.N, gamma=p.gamma, M=p.M, lam_mult=p.lam_mult)
            H = H0.with_Q(p.q_over_kF * H0.k_F)
            sol0 = fp.solve_1d_polaron(H0, tol=1e-10)
            sol = sol0 if p.q_over_kF == 0.0 else fp.solve_1d_polaron(H, X_init=sol0.X, tol=1e-10)
            X_fs = H0.fermi_sea_orbitals()
            n_steps = round(p.T_tF / p.dt_tF)
            ram = fp.evolve_1d_ramsey(H, X_fs, p.dt_tF * H0.t_F, n_steps, order=2, n_fp=6)
            E_ref = float(H.with_g(0.0).energy_orbitals(X_fs))
        metrics = {
            "residue": sol.residue,
            "residual": sol.residual,
            "iters": sol.iters,
            "w_gs": (sol.energy - E_ref) / H0.E_F,
            "w_pm": 1.0 - (sol.energy - sol0.energy) / H0.E_F,
            "energy_drift": ram.energy_drift,
            "unitarity_error": ram.unitarity_error,
            "modes": H0.n_modes,
            "seconds": time.perf_counter() - start,
        }
        return metrics, {"S": ram.S}

    return cache_or_run(p, body, root=RUNS_DIR)


def peaks(A: np.ndarray) -> list[tuple[float, float]]:
    """Local maxima (omega t_F, height) of a spectrum on `OMEGA`, highest first."""
    i = np.flatnonzero((A[1:-1] > A[:-2]) & (A[1:-1] >= A[2:])) + 1
    return sorted(((float(OMEGA[j]), float(A[j])) for j in i), key=lambda x: -x[1])


@dataclass
class Trajectory:
    point: Point
    metrics: dict
    S: np.ndarray

    @property
    def spectrum(self) -> np.ndarray:
        with jax.enable_x64():
            omega = jnp.asarray(OMEGA + self.metrics["w_gs"])
            eta = ETA[self.point.q_over_kF]
            _, A = fp.ramsey_spectrum(jnp.asarray(self.S), self.point.dt_tF, eta=eta, omega_grid=omega)
        return np.asarray(A)


def label(p: Point) -> str:
    return p.slug.removeprefix("ramsey-")


def load(p: Point) -> Trajectory:
    run = Run.of(p, root=RUNS_DIR)
    return Trajectory(p, run.metrics, run.load_arrays()["S"])


def summarize() -> None:
    rows, traces, spectra = {}, {}, {}
    for p in POINTS:
        tr = load(p)
        traces[p], spectra[p] = tr.S, tr.spectrum
        found = peaks(spectra[p])
        row = {"N": p.N, "Q_over_kF": p.q_over_kF, "dt_tF": p.dt_tF, "lambda_over_kF": p.lam_mult}
        row |= {k: tr.metrics[k] for k in ("residue", "residual", "w_gs", "energy_drift", "unitarity_error", "modes", "seconds")}
        row["abs_S_end"] = float(abs(tr.S[-1]))
        if p.q_over_kF == 0.0:
            row["peak"] = dict(zip(("omega", "height"), found[0]))
        else:
            # Threshold peak near the ground-state frequency and the broad collective peak.
            low = [x for x in found if x[0] < 0.35]
            high = [x for x in found if 0.35 <= x[0] < 1.5]
            row["w_pm"] = tr.metrics["w_pm"]
            row["threshold_peak"] = dict(zip(("omega", "height"), low[0]))
            row["collective_peak"] = dict(zip(("omega", "height"), high[0]))
        rows[label(p)] = row
    q0, qk = Point(q_over_kF=0.0), Point(q_over_kF=1.0)
    summary = {
        "target": {
            "N": TARGET.N,
            "T_tF": TARGET.T_tF,
            "Q0": label(q0),
            "QkF": label(qk),
        },
        "eta": {"Q0": ETA[0.0], "QkF": ETA[1.0]},
        "points": rows,
    }
    DATA_DIR.mkdir(exist_ok=True)
    (DATA_DIR / "fig3_ramsey.json").write_text(json.dumps(summary, indent=1) + "\n")
    S0, Sk = traces[q0], traces[qk]
    t = np.arange(len(S0)) * TARGET.dt_tF
    write_rows(
        DATA_DIR / "fig3_ramsey_traces.csv",
        ([f"{x:.3f}", f"{a.real:.7f}", f"{a.imag:.7f}", f"{b.real:.7f}", f"{b.imag:.7f}"] for x, a, b in zip(t, S0, Sk)),
        ["t_tF", "re_S_Q0", "im_S_Q0", "re_S_QkF", "im_S_QkF"],
        lineterminator="\n",
    )
    A0, Ak = spectra[q0], spectra[qk]
    write_rows(
        DATA_DIR / "fig3_ramsey_spectra.csv",
        ([f"{w:.4f}", f"{a:.6f}", f"{b:.6f}"] for w, a, b in zip(OMEGA, A0, Ak)),
        ["omega_tF", "A_Q0", "A_QkF"],
        lineterminator="\n",
    )
    print(json.dumps(rows, indent=1))


def main(cli: Cli) -> None:
    if cli.summarize:
        summarize()
        return
    for p in POINTS if cli.point is None else [POINTS[cli.point]]:
        run = compute(p)
        print(p.slug, json.dumps(run.metrics), flush=True)


if __name__ == "__main__":
    run_cli(Cli, main, prog="ramsey_1d.py")
