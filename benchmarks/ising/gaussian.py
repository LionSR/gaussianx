"""Open chain H = −J Σ Z_i Z_{i+1} − h Σ X_i: Gibbs and Rényi-2 ensembles from its modes.

Pauli operators, no boundary bond. With a₁,j = (∏_{l<j} X_l) Z_j and
a₂,j = −(∏_{l<j} X_l) Y_j, H = i a₁ᵀ M a₂ = −Σ_k s_k σ_k for the singular values
s_k of M and mode signs σ_k = ±1. No string closes a bond, so the 2^L sign
patterns are the complete spin spectrum: every trace here is the full spin
trace, over both fermion parities.
"""

from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import pandas as pd
import tyro
from jax import Array, nn
from jax.scipy.special import xlog1py, xlogy

from gaussianx import minimizers, solvers
from gaussianx.gaussian import fermions

HERE = Path(__file__).parent
CHECKED = (0.5, 1.0, 2.0, 4.0)  # β_R of the unconstrained minimizations


def grid() -> Array:
    """β and β_R: 0 to 8 in steps of 0.1, half-octaves to 64, and ∞."""
    return jnp.r_[jnp.linspace(0, 8, 81), 2 ** jnp.arange(3.5, 6.5, 0.5), jnp.inf]


class Chain(NamedTuple):
    M: Array
    u: Array
    s: Array
    vh: Array


def chain(L: int, J: float, h: float) -> Chain:
    M = h * jnp.eye(L) - J * jnp.eye(L, k=-1)
    return Chain(M, *jnp.linalg.svd(M))


def observables(c: Chain, sigma: Array) -> dict[str, Array]:
    """E/L, m_x and the bond average C_zz for mode polarizations ⟨σ_k⟩, shape (..., L)."""
    cross = -(c.u * sigma[..., None, :]) @ c.vh  # ⟨i a₁ a₂ᵀ⟩, linear in ⟨σ⟩
    return {
        "energy": -(sigma @ c.s) / c.s.size,
        "mx": -jnp.diagonal(cross, axis1=-2, axis2=-1).mean(-1),
        "zz": jnp.diagonal(cross, offset=-1, axis1=-2, axis2=-1).mean(-1),
    }


def _energy(c: Chain, beta: Array) -> Array:
    return -(jnp.tanh(beta * c.s) @ c.s) / c.s.size


@jax.jit
def gibbs(c: Chain, beta: Array) -> dict[str, Array]:
    """ρ = e^{−βH}/Z per site for β of shape (B,), including 0 and ∞.

    `free_energy` is e − s/β and `renyi2` is −ln tr ρ²/L of the same state.
    """
    L = c.s.size
    p = nn.sigmoid(-2 * beta[:, None] * c.s)  # weight of σ_k = −1
    out = observables(c, 1 - 2 * p)
    entropy = -(xlogy(p, p) + xlog1py(1 - p, -p)).sum(-1) / L
    return dict(
        beta=beta,
        **out,
        entropy=entropy,
        free_energy=out["energy"] - entropy / beta,
        renyi2=-jnp.log1p(-2 * p * (1 - p)).sum(-1) / L,
    )


def _ratio(a: Array, b: Array) -> Array:
    """a / b with 0 / 0 = 0: the pure and the maximally mixed limits."""
    return jnp.where(a == 0, 0, a / b)


def spectrum(c: Chain) -> tuple[Array, Array]:
    """Sorted excitation energies E − E₀ and their mode signs, shape (2^L, L)."""
    L = c.s.size
    signs = 1 - 2 * (jnp.arange(2**L)[:, None] >> jnp.arange(L) & 1)
    gap = (1 - signs) @ c.s  # exactly zero for the ground state
    order = jnp.argsort(gap)
    return gap[order], signs[order]


def matched(c: Chain, energy: Array) -> Array:
    """Gibbs β of the given energy densities, in [0, ∞]; the search is in 1/(1 + β)."""

    def excess(q, e):
        return _energy(c, (1 - q) / q) - e

    # Rounding must not push an end point outside the Gibbs range.
    energy = jnp.clip(energy, _energy(c, jnp.inf), _energy(c, 0.0))
    q, _, _ = jax.vmap(lambda e: solvers.bracketed(excess, 0.0, 1.0, e, xtol=1e-15))(
        energy
    )
    return (1 - q) / q


@jax.jit
def renyi(c: Chain, beta_r: Array) -> dict[str, Array]:
    """The minimizer of β_R tr(ρH) − S₂(ρ), S₂ = −ln tr ρ², per site for β_R of shape (B,).

    Stationarity gives ρ ∝ (E_c − H)₊ with E_c − tr(ρH) = 2/β_R: not a Gibbs
    state. On the lowest m levels, of mean μ and variance v, the cutoff
    solves a quadratic: E_c − μ = y or v/y with y = T + √(T² − v), T = 1/β_R.
    Every stationary point is one of these 2·2^L candidates, and the lowest
    E − T S₂ among the admissible ones is taken. `free_energy` is
    β_R e − s₂ and `support` is m. At β_R = ∞ a unique ground state is assumed.
    The `_gibbs` columns are the Gibbs state of the same energy density.
    """
    L = c.s.size
    gap, signs = spectrum(c)
    m = jnp.arange(1, gap.size + 1)
    mean = jnp.cumsum(gap) / m
    var = jnp.maximum(jnp.cumsum(gap**2) / m - mean**2, 0)
    T = 1 / beta_r[:, None]
    y = T + jnp.sqrt(T**2 - var)  # NaN: no stationary point on this support
    x = jnp.stack((y, _ratio(var, y)), axis=1)  # E_c − μ, shape (B, 2, 2^L)
    drop = jnp.stack((_ratio(var, y), y), axis=1)  # μ − E
    cutoff = mean + x
    # The second root at v = 0 has E_c on the level itself: no state.
    admissible = (
        (gap <= cutoff)
        & (cutoff <= jnp.append(gap[1:], jnp.inf))
        & jnp.stack((jnp.ones_like(y, bool), x[:, 1] > 0), axis=1)
    )
    entropy = jnp.log(m) - jnp.log1p(_ratio(var, x**2))
    objective = jnp.where(admissible, mean - drop - T[..., None] * entropy, jnp.inf)
    root, k = jnp.divmod(objective.reshape(beta_r.size, -1).argmin(-1), gap.size)
    x = x[jnp.arange(beta_r.size), root, k, None]
    tilt = jnp.where(m <= m[k, None], 1 + _ratio(mean[k, None] - gap, x), 0)
    weights = tilt / m[k, None]
    out = observables(c, weights @ signs)
    renyi2 = -jnp.log((weights**2).sum(-1)) / L
    beta = matched(c, out["energy"])
    reference = gibbs(c, beta)
    return dict(
        beta_r=beta_r,
        **out,
        renyi2=renyi2,
        free_energy=beta_r * out["energy"] - renyi2,
        support=m[k],
        beta_gibbs=beta,
        **{f"{key}_gibbs": reference[key] for key in ("mx", "zz", "renyi2")},
    )


def spin_matrices(L: int, J: float, h: float) -> dict[str, Array]:
    """H, Σ X/L, the bond average of ZZ and ∏ X on the 2^L spin states (Z basis)."""
    states = jnp.arange(2**L)[:, None]
    z = 1 - 2 * (states >> jnp.arange(L) & 1)
    mx = jnp.zeros((2**L, 2**L)).at[states, states ^ (1 << jnp.arange(L))].add(1 / L)
    zz = jnp.diag((z[:, 1:] * z[:, :-1]).mean(-1))
    return {
        "H": -h * L * mx - J * (L - 1) * zz,
        "mx": mx,
        "zz": zz,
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


def _free_energy2(q, beta_r, levels):
    p = q**2 / (q**2).sum()
    return beta_r * (p @ levels) + jnp.log((p**2).sum())


def verify(L: int, J: float, h: float) -> pd.Series:
    """Largest deviations of both tables from closed forms and from 2^L spin matrices."""
    c = chain(L, J, h)
    grid_ = grid()
    tables = {"gibbs": gibbs(c, grid_), "renyi": renyi(c, grid_)}
    g, r = tables.values()
    worst = {}

    def compare(name, table, reference, rows=slice(None)):
        worst[name] = max(
            float(jnp.abs(table[k][rows] - v).max()) for k, v in reference.items()
        )

    # Limits, without the spin matrices.
    cross = fermions.bipartite_ground_state(c.M)[:L, L:]
    cold = {
        "mx": -jnp.diag(cross).mean(),
        "zz": jnp.diag(cross, k=-1).mean(),
        "renyi2": 0,
    }
    cold["energy"] = -h * cold["mx"] - J * (L - 1) / L * cold["zz"]
    hot = {"energy": 0, "mx": 0, "zz": 0, "renyi2": jnp.log(2)}
    for name, table in tables.items():
        compare(f"{name}: β=0 against the identity", table, hot, 0)
        compare(f"{name}: β=∞ against the polar factor", table, cold, -1)
    compare("gibbs: entropy at β=0", g, {"entropy": jnp.log(2)}, 0)
    compare("gibbs: entropy at β=∞", g, {"entropy": 0}, -1)
    if J == h:
        closed = J * (1 - 1 / jnp.sin(jnp.pi / (4 * L + 2))) / L
        compare("gibbs: E₀ against J(1 − csc[π/(4L+2)])", g, {"energy": closed}, -1)

    # Full spin trace on finite β.
    ops = spin_matrices(L, J, h)
    levels, vectors = jnp.linalg.eigh(ops["H"])
    finite = jnp.isfinite(grid_) & (grid_ > 0)
    beta = grid_[finite, None]
    boltzmann = nn.softmax(-beta * levels, axis=-1)
    compare(
        "gibbs: fermion modes against the spin trace",
        g,
        _mixture(ops, vectors, levels, boltzmann),
        finite,
    )
    weights = nn.relu(L * r["energy"][finite, None] + 2 / beta - levels)
    exact = _mixture(ops, vectors, levels, weights / weights.sum(-1, keepdims=True))
    del exact["entropy"]
    compare("renyi: fermion modes against (E_c − H)₊ on spins", r, exact, finite)
    compare(
        "renyi: energy of the matched Gibbs state",
        r,
        {"energy": gibbs(c, r["beta_gibbs"])["energy"]},
    )

    # The Rényi-2 ensemble without its closed form: minimize over all spectra.
    checked = jnp.array(CHECKED)
    best = jax.vmap(
        lambda b: minimizers.lbfgs(
            _free_energy2, jnp.ones(2**L), b, levels, gtol=1e-11, max_steps=5000
        )
    )(checked)
    worst["renyi: largest L-BFGS gradient"] = float(best.gradient.max())
    compare(
        "renyi: free energy against L-BFGS over 2^L weights",
        renyi(c, checked),
        {"free_energy": best.value / L},
    )

    # Fixed parity is another ensemble: Z± = [∏ 2cosh(βs) ± ∏ 2sinh(βs)] / 2.
    def log_even(b):
        x = b * c.s
        return jnp.log(2 * jnp.cosh(x)).sum() + jnp.log1p(jnp.tanh(x).prod())

    even = {"energy": -jax.vmap(jax.grad(log_even))(beta[:, 0]) / L}
    projected = boltzmann * (1 + _diagonal(vectors, ops["parity"]))
    compare(
        "even parity: fermion modes against the projected spin trace",
        {"energy": (projected @ levels) / projected.sum(-1) / L},
        even,
    )
    compare("even parity against the full trace: E/L", g, even, finite)
    return pd.Series(worst)


RECORDS = {
    "gibbs": (gibbs, "beta energy mx zz entropy free_energy renyi2"),
    "renyi": (
        renyi,
        (
            "beta_r energy mx zz renyi2 free_energy support"
            " beta_gibbs mx_gibbs zz_gibbs renyi2_gibbs"
        ),
    ),
}


def main(L: int = 8, J: float = 1.0, h: float = 1.0, write: bool = False):
    """Tabulate both ensembles on the β grid and check them; --write stores the CSVs."""
    c = chain(L, J, h)
    print(verify(L, J, h).to_string(float_format="%.3g"))
    for name, (ensemble, columns) in RECORDS.items():
        # Adding zero leaves no −0 in the record.
        table = (pd.DataFrame(ensemble(c, grid())) + 0.0)[columns.split()]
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
