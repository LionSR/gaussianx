"""Half-filled 4 x 4 Hubbard–Holstein NGSED, solved in every QuSpin symmetry sector.

Fig. 2 point of arXiv:1910.01792 (u = 10, lambda = 2, omega = 5 t, g = sqrt(lambda omega)) on
the published cluster. The alternating NGSED solve (`solve_ngsed_ground`) runs with
`QuSpinEDBackend` restricted to one sector of translations, inversion and spin flip
(`lattice_sectors`), so each sector has its own self-consistent phonons. The lowest sector
is then re-solved from its saved phonons and its observables are evaluated in the full space.

Stages (every result is a small JSON file in `--out`, one per sector):

    --list            print the sectors
    --dimension I     build the basis of sector I and save its dimension
    --solve I         alternating NGSED restricted to sector I
    --summary         check that the dimensions add up to C(16,8)^2, rank the sectors, write the table
    --winner          total spin and full-space observables of the lowest sector

At half filling the ground state has even total spin (Lieb), so the scan solves the S-even sectors;
the dimensions of all sectors are still checked.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import shutil
import time
from functools import cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.ed import QuSpinEDBackend, lattice_sectors
from gaussianx.experiment import write_rows
from gaussianx.models.ngsed import (
    HubbardHolsteinNGSState,
    PeriodicLattice,
    ngsed_observables,
    solve_ngsed_ground,
)

HERE = Path(__file__).resolve().parent
N_SITES, N_SPIN = 16, 8
MAX_ITER = 120
DEGENERATE = 1e-7  # energy difference below which two sectors count as degenerate


@cache
def lattice() -> PeriodicLattice:
    """The 4 x 4 cluster; built on first use, inside the float64 scope of `main`."""
    return PeriodicLattice.square(4, 4)


def sectors():
    return lattice_sectors(lattice(), N_SPIN, N_SPIN)


def couplings(args) -> dict:
    return dict(U=args.u, omega=args.omega, g=args.g if args.g is not None else math.sqrt(args.lam * args.omega))


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # kB on Linux


def save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1))
    print(f"wrote {path}", flush=True)


def load(out: Path, stage: str) -> dict[int, dict]:
    return {int(p.stem.split("_")[1]): json.loads(p.read_text()) for p in sorted(out.glob(f"{stage}_*.json"))}


def open_sector(i: int) -> tuple[QuSpinEDBackend, dict]:
    """Backend restricted to sector I, with its record (identity, dimension, basis build time)."""
    sector = sectors()[i]
    backend = QuSpinEDBackend(N_SITES, N_SPIN, N_SPIN, sectors=[sector])
    t0 = time.perf_counter()
    dim = backend.sector_operators(sector).dimension
    return backend, dict(
        index=i, sector=sector.name, multiplicity=sector.multiplicity, spin_parity=sector.spin_parity,
        dimension=dim, basis_s=time.perf_counter() - t0,
    )


def dimension(i: int, out: Path) -> None:
    _, record = open_sector(i)
    save(out / f"dim_{i:02d}.json", record | dict(peak_rss_gb=peak_rss_gb()))


def solve(i: int, out: Path, args) -> None:
    t0 = time.perf_counter()
    backend, record = open_sector(i)
    print(f"sector {i} {record['sector']}: dimension {record['dimension']}, basis {record['basis_s']:.0f} s", flush=True)
    state, history = solve_ngsed_ground(
        lattice(), N_SPIN, N_SPIN, **couplings(args), backend=backend, max_iter=MAX_ITER, return_history=True,
        init_lam_frac=args.start,
    )
    save(out / f"solve_{i:02d}.json", record | vars(args) | dict(
        energy=history[-1], iterations=len(history), converged=len(history) < MAX_ITER,
        last_change=abs(history[-1] - history[-2]) if len(history) > 1 else None,
        wall_s=time.perf_counter() - t0, peak_rss_gb=peak_rss_gb(),
    ) | phonons(state))


def phonons(state) -> dict:
    return {k: np.asarray(getattr(state, k)).tolist() for k in ("u_q", "v_q", "Gamma_q", "Delta_R0")}


def star(name: str) -> int:
    """Number of momenta in the star of the sector's momentum under the C4v point group of the square."""
    kx, ky = (float(x) for x in name[name.index("(") + 1 : name.index(")")].split(","))
    images = {((sx * a) % 2, (sy * b) % 2) for a, b in ((kx, ky), (ky, kx)) for sx in (1, -1) for sy in (1, -1)}
    return len(images)


def ranked(out: Path) -> list[dict]:
    return sorted(load(out, "solve").values(), key=lambda r: r["energy"])


def summary(out: Path, dims_dir: Path, u: float) -> None:
    table_path = HERE / "data_1910" / f"fig2_4x4_sectors_u{u:g}.csv"
    winner_path = HERE / "data_1910" / f"fig2_4x4_winner_u{u:g}.json"
    dims = load(dims_dir, "dim")
    listed = sectors()
    if len(dims) != len(listed):
        raise SystemExit(f"{len(dims)} of {len(listed)} sector dimensions in {dims_dir}")
    full = math.comb(N_SITES, N_SPIN) ** 2
    covered = sum(d["multiplicity"] * d["dimension"] for d in dims.values())
    print(f"sum of multiplicity x dimension = {covered:,}; C(16,8)^2 = {full:,}")
    if covered != full:
        raise SystemExit("the sectors do not cover the space")
    rows = ranked(out)
    e0 = rows[0]["energy"]
    solved = {r["index"] for r in rows}
    table = [
        dict(
            sector=r["sector"], dimension=r["dimension"], multiplicity=r["multiplicity"], star=star(r["sector"]),
            energy=f"{r['energy']:.10f}", gap=f"{r['energy'] - e0:.3e}", converged=r["converged"],
            iterations=r["iterations"], last_change=r["last_change"] and f"{r['last_change']:.1e}",
            wall_s=round(r["wall_s"]), peak_rss_gb=round(r["peak_rss_gb"], 1),
        )
        for r in rows
    ] + [dict(sector=d["sector"], dimension=d["dimension"], multiplicity=d["multiplicity"], star=star(d["sector"]))
         for i, d in dims.items() if i not in solved]
    for row in table:
        print("  ".join(str(v) for v in row.values()))
    lowest = [r["sector"] for r in rows if r["energy"] - e0 < DEGENERATE]
    print(f"lowest: {lowest} (within {DEGENERATE:g}); unconverged: {[r['sector'] for r in rows if not r['converged']]}")
    write_rows(table_path, table, columns=list(table[0]))
    print(f"wrote {table_path}")
    if (out / "winner.json").exists():
        shutil.copyfile(out / "winner.json", winner_path)
        print(f"wrote {winner_path}")


def winner(out: Path, args) -> None:
    best = ranked(out)[0]
    sector = sectors()[best["index"]]
    backend, _ = open_sector(best["index"])
    warm = HubbardHolsteinNGSState(
        matter_state=None, **{k: jnp.asarray(best[k]) for k in ("u_q", "v_q", "Gamma_q", "Delta_R0")},
        lattice=lattice(), n_dn=N_SPIN, n_up=N_SPIN,
    )
    t0 = time.perf_counter()
    state, history = solve_ngsed_ground(
        lattice(), N_SPIN, N_SPIN, **couplings(args), backend=backend, init_state=warm, return_history=True
    )
    result = dict(sector=sector.name, multiplicity=sector.multiplicity, energy=history[-1],
                  energy_scan=best["energy"], iterations=len(history), solve_s=time.perf_counter() - t0)
    print(result, flush=True)
    t0 = time.perf_counter()
    try:
        result["total_spin"] = backend.total_spin(state.matter_state)
    except ValueError as err:
        result["total_spin"] = str(err)
    result["total_spin_s"] = time.perf_counter() - t0
    print(result, flush=True)
    t0 = time.perf_counter()
    obs = ngsed_observables(lattice(), state, **couplings(args), backend=backend)
    result |= {k: np.real(np.asarray(v)).tolist() for k, v in obs.items()}
    result |= dict(observables_s=time.perf_counter() - t0, peak_rss_gb=peak_rss_gb())
    save(out / "winner.json", result)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    stage = p.add_mutually_exclusive_group(required=True)
    stage.add_argument("--list", action="store_true")
    stage.add_argument("--dimension", type=int, metavar="I")
    stage.add_argument("--solve", type=int, metavar="I")
    stage.add_argument("--summary", action="store_true")
    stage.add_argument("--winner", action="store_true")
    p.add_argument("--out", type=Path, default=HERE / "data_1910" / "sectors_4x4")
    p.add_argument("--dims", type=Path, help="directory of the dim_*.json files for --summary (default: --out)")
    p.add_argument("--u", type=float, default=10.0)
    p.add_argument("--lam", type=float, default=2.0)
    p.add_argument("--omega", type=float, default=5.0)
    p.add_argument("--g", type=float, help="phonon coupling in place of sqrt(lam omega)")
    p.add_argument("--start", type=float, help="one start at this fraction of the Lang-Firsov displacement (default: two)")
    args = p.parse_args()
    params = argparse.Namespace(u=args.u, lam=args.lam, omega=args.omega, g=args.g, start=args.start)
    with jax.enable_x64():
        if args.list:
            for i, s in enumerate(sectors()):
                print(i, s.name, f"x{s.multiplicity}")
        elif args.dimension is not None:
            dimension(args.dimension, args.out)
        elif args.solve is not None:
            solve(args.solve, args.out, params)
        elif args.summary:
            summary(args.out, args.dims or args.out, args.u)
        else:
            winner(args.out, params)


if __name__ == "__main__":
    main()
