"""Open chain H = −J Σ Z_i Z_{i+1} − h Σ X_i: Gibbs and Rényi-2 benchmark driver.

Delegates all quadratic-fermion and Rényi-2 physics to `gaussianx.models.ising`,
verifies limits and thermodynamic identities for arbitrary L, and runs 2^L spin-matrix
cross-checks when L <= ED_MAX_L.
"""

from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import pandas as pd
import tyro
from jax import Array, nn
from jax.scipy.special import xlogy

from gaussianx import fock
from gaussianx.models import ising
from gaussianx.operator import SpinHamiltonian

HERE = Path(__file__).parent
CHECKED = (0.5, 1.0, 2.0, 4.0)  # β_R of the unconstrained L-BFGS checks
ED_MAX_L = 10  # largest chain checked against 2^L × 2^L spin matrices


def grid() -> Array:
    """β and β_R: 0 to 8 in steps of 0.1, half-octaves to 64, and ∞."""
    return jnp.r_[jnp.linspace(0, 8, 81), 2 ** jnp.arange(3.5, 6.5, 0.5), jnp.inf]


def spin_matrices(L: int, J: float, h: float) -> dict[str, Array]:
    """H, Σ X/L, the bond average of ZZ and ∏ X on the 2^L spin states (Z basis)."""

    def dense(zz, x):
        """Matrix of −zz Σ Z_i Z_{i+1} − x Σ X_i."""
        chain = SpinHamiltonian.tfim_chain(L, zz, x, periodic=False)
        return fock.to_dense(chain, fock.SpinFock(L))

    return {
        "H": dense(J, h),
        "mx": dense(0.0, -1 / L),
        "zz": dense(-1 / (L - 1), 0.0),
        "parity": jnp.eye(2**L)[::-1],
    }


def _diagonal(vectors: Array, op: Array) -> Array:
    return jnp.einsum("in,ij,jn->n", vectors, op, vectors)


def _mixture(ops, vectors, levels, weights) -> dict[str, Array]:
    """Per-site values of ρ = Σ_n w_n |n⟩⟨n| for weights of shape (B, 2^L)."""
    L = levels.size.bit_length() - 1
    return {
        "energy": weights @ levels / L,
        "mx": weights @ _diagonal(vectors, ops["mx"]),
        "zz": weights @ _diagonal(vectors, ops["zz"]),
        "entropy": -xlogy(weights, weights).sum(-1) / L,
        "renyi2": -jnp.log((weights**2).sum(-1)) / L,
    }


_gibbs_jit = jax.jit(ising.gibbs_observables)
_renyi_jit = jax.jit(ising.renyi2_observables)


def verify(
    L: int,
    J: float,
    h: float,
    ensemble: Literal["both", "gibbs"] = "both",
    ed_max_L: int = ED_MAX_L,
) -> pd.Series:
    """Largest deviations from closed forms, AD identities, and (for small L) 2^L spin matrices."""
    chain = ising.OpenIsingChain(L, J=J, h=h)
    grid_ = grid()
    g = _gibbs_jit(chain, grid_)
    tables = {"gibbs": g}
    if ensemble == "both":
        r = _renyi_jit(chain, grid_)
        tables["renyi"] = r
    else:
        r = None
    worst: dict[str, float] = {}

    def compare(name, table, reference, rows=slice(None)):
        worst[name] = max(
            float(jnp.abs(table[k][rows] - v).max()) for k, v in reference.items()
        )

    # Zero-ED limits and thermodynamic identities (valid for arbitrary L).
    cross = chain.ground_state_covariance()[:L, L:]
    cold = {
        "mx": -jnp.diag(cross).mean(),
        "zz": jnp.diag(cross, k=-1).mean(),
        "renyi2": 0.0,
    }
    cold["energy"] = -h * cold["mx"] - J * (L - 1) / L * cold["zz"]
    hot = {"energy": 0.0, "mx": 0.0, "zz": 0.0, "renyi2": jnp.log(2.0)}
    for name, table in tables.items():
        compare(f"{name}: β=0 against the identity", table, hot, 0)
        compare(f"{name}: β=∞ against the polar factor", table, cold, -1)
    compare("gibbs: entropy at β=0", g, {"entropy": jnp.log(2.0)}, 0)
    compare("gibbs: entropy at β=∞", g, {"entropy": 0.0}, -1)
    if abs(J) == abs(h):
        closed = ising.critical_ground_energy(L, J)
        compare("gibbs: E₀ against J(1 − csc[π/(4L+2)])", g, {"energy": closed}, -1)

    finite = jnp.isfinite(grid_) & (grid_ > 0)
    beta_fin = grid_[finite]
    e_ad = jax.vmap(
        jax.grad(lambda b: b * ising.gibbs_observables(chain, b)["free_energy"])
    )(beta_fin)
    compare("gibbs: e(β) against ∂_β(β f(β))", g, {"energy": e_ad}, finite)

    even = {"energy": ising.even_parity_energy(chain, beta_fin)}
    compare("even parity against the full trace: E/L", g, even, finite)

    if r is not None:
        compare(
            "renyi: energy of the matched Gibbs state",
            r,
            {"energy": _gibbs_jit(chain, r["beta_gibbs"])["energy"]},
        )

    # Full 2^L spin-matrix checks, gated to small L.
    if L <= ed_max_L:
        ops = spin_matrices(L, J, h)
        levels, vectors = jnp.linalg.eigh(ops["H"])
        beta = beta_fin[:, None]
        boltzmann = nn.softmax(-beta * levels, axis=-1)
        compare(
            "gibbs: fermion modes against the spin trace",
            g,
            _mixture(ops, vectors, levels, boltzmann),
            finite,
        )
        projected = boltzmann * (1 + _diagonal(vectors, ops["parity"]))
        compare(
            "even parity: fermion modes against the projected spin trace",
            {"energy": (projected @ levels) / projected.sum(-1) / L},
            even,
        )
        if r is not None:
            weights = nn.relu(L * r["energy"][finite, None] + 2.0 / beta - levels)
            exact = _mixture(
                ops, vectors, levels, weights / weights.sum(-1, keepdims=True)
            )
            del exact["entropy"]
            compare("renyi: fermion modes against (E_c − H)₊ on spins", r, exact, finite)

            checked = jnp.array(CHECKED)
            best = ising.renyi2_lbfgs_free_energy(
                chain, checked, gtol=1e-11, max_steps=5000
            ).checked()
            worst["renyi: largest L-BFGS gradient"] = float(max(best.residual))
            compare(
                "renyi: free energy against L-BFGS over 2^L weights",
                _renyi_jit(chain, checked),
                {"free_energy": best.objective},
            )

    return pd.Series(worst)


RECORDS = {
    "gibbs": (_gibbs_jit, "beta energy mx zz entropy free_energy renyi2"),
    "renyi": (
        _renyi_jit,
        (
            "beta_r energy mx zz renyi2 free_energy support"
            " beta_gibbs mx_gibbs zz_gibbs renyi2_gibbs"
        ),
    ),
}


def main(
    L: int = 8,
    J: float = 1.0,
    h: float = 1.0,
    ensemble: Literal["both", "gibbs"] = "both",
    write: bool = False,
):
    """Tabulate open-chain ensembles on the β grid and check them; --write stores CSVs."""
    chain = ising.OpenIsingChain(L, J=J, h=h)
    selected = ("gibbs", "renyi") if ensemble == "both" else ("gibbs",)
    print(verify(L, J, h, ensemble=ensemble).to_string(float_format="%.3g"))
    for name in selected:
        fn, columns = RECORDS[name]
        # Adding zero leaves no −0 in the record.
        table = (pd.DataFrame(fn(chain, grid())) + 0.0)[columns.split()]
        table = table.assign(L=L, J=J, h=h)
        print(table.iloc[[0, 10, 40, 80, -1]].to_string(index=False))
        if write:
            table.to_csv(
                HERE / f"{name}.csv",
                index=False,
                lineterminator="\n",
                float_format="%.12g",
            )


if __name__ == "__main__":
    with jax.enable_x64():
        tyro.cli(main)
