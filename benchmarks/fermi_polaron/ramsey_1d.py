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
from gaussianx.observable import spectra

OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR / "data_2008"
RUNS_DIR = OUT_DIR / "runs"
OMEGA = np.linspace(-0.5, 4.0, 1126)  # omega t_F, relative to the ground-state frequency
TOL, MAX_ITER = 1e-10, 4000  # ground-state solver tolerance and iteration cap
ETA = 0.008  # Lorentzian damping of A_omega in units of E_F; the paper does not state its window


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
    sensitivity: bool = False
    """Re-solve the published-size Q = k_F ground state from perturbed and cold starts."""
    force: bool = False
    """Recompute points that are already complete, e.g. after raising MAX_ITER."""


def compute(p: Point, force: bool = False) -> Run:
    def body(run: Run):
        start = time.perf_counter()
        with jax.enable_x64():
            H0 = fp.FermiPolaron1D.ring(N=p.N, gamma=p.gamma, M=p.M, lam_mult=p.lam_mult)
            H = H0.with_Q(p.q_over_kF * H0.k_F)
            sol0 = fp.solve_1d_polaron(H0, tol=TOL, max_iter=MAX_ITER)
            sol = sol0 if p.q_over_kF == 0.0 else fp.solve_1d_polaron(H, X_init=sol0.X, tol=TOL, max_iter=MAX_ITER)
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

    return cache_or_run(p, body, root=RUNS_DIR, force=force)


def sensitivity() -> None:
    """Residue and energy of the N = 251, Q = k_F ground state from three starts."""
    with jax.enable_x64():
        H0 = fp.FermiPolaron1D.ring(N=TARGET.N, gamma=TARGET.gamma, M=TARGET.M, lam_mult=TARGET.lam_mult)
        H = H0.with_Q(H0.k_F)
        X0 = fp.solve_1d_polaron(H0, tol=TOL, max_iter=MAX_ITER).X
        noise = 1e-12 * jax.random.normal(jax.random.key(0), X0.shape, dtype=X0.dtype)
        starts = {"warm": X0, "warm_perturbed": X0 + noise, "fermi_sea": None}
        out = {}
        for name, X in starts.items():
            sol = fp.solve_1d_polaron(H, X_init=X, tol=TOL, max_iter=4 * MAX_ITER)  # a cold start needs more
            out[name] = {"residue": sol.residue, "energy_over_EF": sol.energy / H0.E_F, "residual": sol.residual, "iters": sol.iters}
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / "fig3_sensitivity.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1), f"wrote {path}", sep="\n")


def peaks(A: np.ndarray) -> list[tuple[float, float]]:
    """Local maxima (omega t_F, height) of a spectrum on `OMEGA`, highest first."""
    i = np.flatnonzero((A[1:-1] > A[:-2]) & (A[1:-1] >= A[2:])) + 1
    return sorted(((float(OMEGA[j]), float(A[j])) for j in i), key=lambda x: -x[1])


@dataclass
class Trajectory:
    point: Point
    metrics: dict
    S: np.ndarray

    def spectrum(self, eta: float = ETA) -> np.ndarray:
        with jax.enable_x64():
            omega = jnp.asarray(OMEGA + self.metrics["w_gs"])
            _, A = spectra.absorption(jnp.asarray(self.S), self.point.dt_tF, eta=eta, omega_grid=omega)
        return np.asarray(A)

    def peaks(self, eta: float = ETA) -> dict:
        """Quasiparticle peak at Q = 0; threshold and broad collective peaks at Q = k_F."""
        found = peaks(self.spectrum(eta))
        if self.point.q_over_kF == 0.0:
            named = {"peak": found[0]}
        else:
            named = {
                "threshold_peak": next(x for x in found if x[0] < 0.35),
                "collective_peak": next(x for x in found if 0.35 <= x[0] < 1.5),
            }
        return {k: dict(zip(("omega", "height"), v)) for k, v in named.items()}


def label(p: Point) -> str:
    return p.slug.removeprefix("ramsey-")


def load(p: Point) -> Trajectory:
    run = Run.of(p, root=RUNS_DIR)
    return Trajectory(p, run.metrics, run.load_arrays()["S"])


def summarize() -> None:
    rows, traces, spectra = {}, {}, {}
    for p in POINTS:
        if not Run.of(p, root=RUNS_DIR).complete:
            print(f"{label(p)}: not computed yet, left out")
            continue
        tr = load(p)
        traces[p], spectra[p] = tr.S, tr.spectrum()
        row = {"N": p.N, "Q_over_kF": p.q_over_kF, "dt_tF": p.dt_tF, "lambda_over_kF": p.lam_mult}
        row |= {k: tr.metrics[k] for k in ("residue", "residual", "w_gs", "energy_drift", "unitarity_error", "modes", "seconds")}
        row["abs_S_end"] = float(abs(tr.S[-1]))
        # The Q = 0 solve that warm-starts Q = k_F is the Q = 0 point at the same N and cutoff.
        if tr.metrics["residual"] > TOL or tr.metrics["iters"] >= MAX_ITER:
            raise RuntimeError(f"{label(p)}: ground state not converged ({tr.metrics['residual']:.1e}, {tr.metrics['iters']} iterations)")
        if p.q_over_kF != 0.0:
            row["w_pm"] = tr.metrics["w_pm"]
        rows[label(p)] = row | tr.peaks()
    q0, qk = Point(q_over_kF=0.0), Point(q_over_kF=1.0)
    summary = {
        "target": {
            "N": TARGET.N,
            "T_tF": TARGET.T_tF,
            "Q0": label(q0),
            "QkF": label(qk),
        },
        "eta": ETA,
        "points": rows,
        # Peak heights of the published-size spectra for other Lorentzian dampings (E_F)
        "window": {f"{eta:g}": {label(p): load(p).peaks(eta) for p in (q0, qk)} for eta in (0.0, 0.004, ETA)},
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
    print(json.dumps(rows, indent=1), f"wrote {DATA_DIR}/fig3_ramsey*.{{json,csv}}", sep="\n")


def main(cli: Cli) -> None:
    if cli.summarize:
        summarize()
        return
    if cli.sensitivity:
        sensitivity()
        return
    for p in POINTS if cli.point is None else [POINTS[cli.point]]:
        run = compute(p, force=cli.force)
        print(p.slug, json.dumps(run.metrics), f"wrote {run.path}", sep="\n", flush=True)


if __name__ == "__main__":
    run_cli(Cli, main, prog="ramsey_1d.py")
