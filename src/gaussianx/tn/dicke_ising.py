r"""DMRG solvers for the Dicke–Ising chain of `models.dicke_ising` (`arXiv:2607.17934`).

- `make_dicke_ising_dmrg_spin_solver`: spin solver of the variational method,
  `models.dicke_ising.solve_dicke_ising_ngs`.
- `solve_dicke_ising_reference_dmrg`: the spins together with one photon site of $n_{\max} + 1$ states.
- `solve_ising_mixed_field_dmrg`: Ising ring in a tilted field, which gives the phase diagram without
  entanglement between spins and photons.
- `make_spin_seed_mps` and `make_spin_boson_seed_mps`: product states to start from. DMRG stays in the
  phase of its start next to a first-order transition, so compare the energies from both sides.

All matrix product operators are real and exact, and the averages of an MPS cost $O(N \chi^3)$. Keyword
options of the solvers go to `solve_dmrg2`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import itertools
from typing import Any

import numpy as np

from ..group import su2
from ..lattice import Lattice
from ..results import SolveResult
from .mpo_builder import _FSMBuilder, build_mpo, product_state_mps
from .observables import MPSTransfer
from .quimb_backend import solve_dmrg2
from .sites import BosonSite, SpinSite

_SX, _SY, _SZ = su2.spin_matrices_np(0.5, pauli=True)[:3]
_SX, _SZ = _SX.real.copy(), _SZ.real.copy()
_ISY = (1j * _SY).real.copy()  # sigma^y sigma^y = -(i sigma^y)(i sigma^y) keeps everything real


def _spin_mpo(n_sites: int, bonds: np.ndarray, coefficients: dict[str, float]) -> Any:
    r"""MPO of the sum of `coefficients` times the operators of `models.dicke_ising.effective_spin_hamiltonian`.

    One channel holds all pairs of $(S^x)^2 = N/4 + \frac{1}{2} \sum_{i<j} \sigma_i^x \sigma_j^x$, so the bond
    dimension is at most 7 on a ring.
    """
    builder = _FSMBuilder([SpinSite(pauli=True)] * n_sites)
    builder.add_constant(coefficients["Sx2"] * n_sites / 4)
    spins = [(k, 1.0, _SX) for k in range(n_sites)]
    builder.add_all_pairs(coefficients["Sx2"] / 2, spins, spins)
    for k in range(n_sites):
        builder.add_local(k, 0.5, coefficients["Sx"] * _SX + coefficients["Sz"] * _SZ)
    for i, j in bonds:
        builder.add_pair(i, j, coefficients["zz"], _SZ, _SZ)
        builder.add_pair(i, j, -coefficients["yy"], _ISY, _ISY)
    return builder.assemble(cutoff=0.0)


def _pair_sum(T: MPSTransfer, op: Any, weights: np.ndarray) -> float:
    r"""$\sum_{i<j} w_i w_j \langle O_i O_j \rangle$."""
    return float(np.real(T.pairs([op], [op], weights=weights[None])[0, 0, 0] @ weights))


def _spin_moments(mps: Any, bonds: np.ndarray) -> dict[str, float]:
    """Averages that `models.dicke_ising.solve_dicke_ising_ngs` needs."""
    N = mps.L
    T = MPSTransfer.from_mps(mps)
    signs = (-1.0) ** np.arange(N)
    sx, sz = np.real(T.local([_SX, _SZ])).sum(axis=1) / 2
    zz, iyiy = (float(sum(np.real(T.product({i: op, j: op})) for i, j in bonds)) for op in (_SZ, _ISY))
    return {
        "Sz": float(sz),
        "Sx": float(sx),
        "Sx2": N / 4 + _pair_sum(T, _SX, np.ones(N)) / 2,
        "zz": zz,
        "yy": -iyiy,
        "ms2_z": (N + 2 * _pair_sum(T, _SZ, signs)) / N**2,
        "ms2_y": (N - 2 * _pair_sum(T, _ISY, signs)) / N**2,
    }


def make_dicke_ising_dmrg_spin_solver(
    n_sites: int, *, pbc: bool = True, seed: int = 42, **options: Any
) -> Callable[[dict[str, float], Any], SolveResult]:
    """Spin solver for `models.dicke_ising.solve_dicke_ising_ngs`, whose spin states are `quimb` MPS.

    Without a start state, call number `k` starts from the random state of `seed + k`.
    """
    bonds = Lattice.rectangular((n_sites,), pbc=pbc).edges()
    seeds = itertools.count(seed)

    def solver(coefficients: dict[str, float], spin: Any = None) -> SolveResult:
        mpo = _spin_mpo(n_sites, bonds, coefficients)
        result = solve_dmrg2(mpo, p0=spin, seed=next(seeds), **options)
        return replace(result, aux=result.aux | _spin_moments(result.value, bonds))

    return solver


def solve_ising_mixed_field_dmrg(
    n_sites: int, J: float, h_x: float, *, eps: float = 1.0, pbc: bool = True, **options: Any
) -> SolveResult:
    r"""Ground state of the Ising chain in a tilted field.

    $$
    H = \frac{\varepsilon}{2} \sum_i \sigma_i^z + h_x \sum_i \sigma_i^x
      - J \sum_{\langle i,j \rangle} \sigma_i^z \sigma_j^z
    $$

    `aux` holds the magnetizations per spin `"mx"` and `"mz"`, $\langle S^\alpha \rangle / N$, the staggered one
    `"ms2"` $= \frac{1}{N^2} \sum_{ij} (-1)^{i-j} \langle \sigma_i^z \sigma_j^z \rangle$, and `"max_bond"`.
    """
    bonds = Lattice.rectangular((n_sites,), pbc=pbc).edges()
    mpo = _spin_mpo(n_sites, bonds, {"Sz": eps, "Sx": 2 * h_x, "Sx2": 0.0, "zz": -J, "yy": 0.0})
    result = solve_dmrg2(mpo, **options)
    moments = _spin_moments(result.value, bonds)
    aux = {"mx": moments["Sx"] / n_sites, "mz": moments["Sz"] / n_sites, "ms2": moments["ms2_z"]}
    return replace(result, aux=result.aux | aux)


def solve_dicke_ising_reference_dmrg(model: Any, *, n_max: int = 60, **options: Any) -> SolveResult:
    """Ground state of a `models.dicke_ising.DickeIsingModel` with at most `n_max` photons.

    The photon site is the first site of the MPS. `aux` holds the observables of
    `models.dicke_ising.solve_dicke_ising_fock_exact` and `"max_bond"`.
    """
    N = model.n_sites
    mpo = build_mpo(model, [BosonSite(n_max), *[SpinSite(pauli=True)] * N], mpo_cutoff=0.0)
    result = solve_dmrg2(mpo, **options)
    T = MPSTransfer.from_mps(result.value)
    on_photons = [None] * N
    spins = [None, *[_SZ] * N]
    number, top = np.arange(n_max + 1.0), np.eye(n_max + 1)[-1]
    photons, tail, sz = np.real(T.local([[number, *on_photons], [top, *on_photons], spins])).sum(axis=1)
    signs = np.concatenate([[0.0], (-1.0) ** np.arange(N)])
    aux = {
        "n_photons": float(photons),
        "mz": float(sz) / (2 * N),
        "ms2": (N + 2 * _pair_sum(T, spins, signs)) / N**2,
        "cutoff_tail": float(tail),
    }
    return replace(result, aux=result.aux | aux)


def _spin_vectors(n_sites: int, kind: str) -> list[np.ndarray]:
    up, down = np.eye(2)
    cells = {"fm": [down], "afm": [up, down], "sx_plus": [(up + down) / np.sqrt(2)]}
    if kind not in cells:
        raise ValueError(f"Unknown spin state {kind!r}; expected one of {sorted(cells)}.")
    return list(itertools.islice(itertools.cycle(cells[kind]), n_sites))


def make_spin_seed_mps(n_sites: int, kind: str = "fm") -> Any:
    """Product state with all spins down (`"fm"`), a Néel state (`"afm"`), or all spins along $+x$ (`"sx_plus"`)."""
    return product_state_mps([SpinSite()] * n_sites, _spin_vectors(n_sites, kind))


def make_spin_boson_seed_mps(n_sites: int, n_max: int, kind: str = "fm", *, alpha: float = 0.0) -> Any:
    r"""The coherent photon state $|\alpha\rangle$ times a spin state of `make_spin_seed_mps`.

    A superradiant state has $\alpha < 0$ for `kind="sx_plus"`, since the coupling favors opposite signs of
    $\langle a \rangle$ and $\langle S^x \rangle$.
    """
    from scipy.special import gammaln, xlogy

    # The amplitudes alpha^n / sqrt(n!) can overflow, their ratios to the largest one cannot.
    n = np.arange(n_max + 1)
    logs = xlogy(n, abs(alpha)) - gammaln(n + 1) / 2
    photons = np.sign(alpha) ** n * np.exp(logs - logs.max())
    sites = [BosonSite(n_max), *[SpinSite()] * n_sites]
    return product_state_mps(sites, [photons, *_spin_vectors(n_sites, kind)])


__all__ = [
    "make_dicke_ising_dmrg_spin_solver",
    "make_spin_boson_seed_mps",
    "make_spin_seed_mps",
    "solve_dicke_ising_reference_dmrg",
    "solve_ising_mixed_field_dmrg",
]
