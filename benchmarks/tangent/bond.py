r"""Excitations of one electron on a bond with one oscillator, from tangent vectors and from exact diagonalization.

    python benchmarks/tangent/bond.py                  # the runs
    python benchmarks/tangent/bond.py --stage collect  # the tables and the figures
    python benchmarks/tangent/bond.py --stage plot     # only the figures

The Hamiltonian is H = −t (c₀†c₁ + h.c.) + ω b†b + g x n₀ with x = b + b† and ω = 1. The variational state is a product
of Gaussian states with a conditional displacement whose control moves. The comparison in Fock space uses dense
matrices only: it shares no Wick contraction, connection or gradient with the variational calculation.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from jax.scipy.linalg import expm
from matplotlib.figure import Figure

from gaussianx import fock, minimizers, operator, plotting, transformations, vqs
from gaussianx.experiment import Config, Run, SweepOptions, make_files, read_data, run_cli
from gaussianx.observable import tangent
from gaussianx.plotting import BLUE, GRAY, RUST

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "docs/assets/benchmarks/shi_2018_ngs"

HOPPINGS = (0.6, 0.2)
LEVELS = 6  # exact excited states in the tables
STEP = 1e-4  # of the numerical derivatives in Fock space


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


def problem(hop: float, g: float) -> tuple[operator.DensityPhonon, vqs.NonGaussian]:
    """The Hamiltonian without the zero-point energy, and a start with half an electron on each site."""
    hopping = jnp.array([[0.0, -hop], [-hop, 0.0]])
    H = operator.DensityPhonon(hopping, jnp.eye(1), jnp.eye(1), jnp.array([[g, 0.0]]), constant=-0.5)
    rho, Z = jnp.full((2, 2), 0.5), jnp.zeros((2, 2))
    electron = vqs.FermionGaussian(jnp.block([[jnp.eye(2) - rho, Z], [Z, rho]]))
    gate = transformations.ConditionalWeyl(jnp.zeros(2), orbital=0)
    return H, vqs.NonGaussian(vqs.ProductGaussian(vqs.BosonGaussian.vacuum(1), electron), gate)


def fock_hamiltonian(H: operator.DensityPhonon, cutoff: int) -> jax.Array:
    """Dense matrix on (site of the electron) ⊗ (level of the oscillator)."""
    return fock.to_dense(H, fock.ProductSpace((fock.FermionFock(2, 1), fock.BosonFock(1, cutoff))))


def fock_ket(state: vqs.NonGaussian, cutoff: int) -> jax.Array:
    """The variational state as a vector, up to a global phase.

    The oscillator is in the ground state of (R − Δ)ᵀ Γ_b⁻¹ (R − Δ) / 4, and the electron in the occupied eigenvector of
    ⟨c†c⟩.
    """
    b, f, w = state.reference.bosons, state.reference.fermions, state.transformation.w
    _, _, x, p = fock.BosonFock(1, cutoff).single_mode_ops()
    R = jnp.stack((x, p)) - b.Delta_R[:, None, None] * jnp.eye(cutoff)
    parent = jnp.einsum("ij,iab,jbc->ac", jnp.linalg.inv(b.Gamma_b), R, R) / 4
    oscillator = jnp.linalg.eigh(parent)[1][:, 0]
    orbital = jnp.linalg.eigh(f.Gamma_f[2:, 2:])[1][:, -1].conj()
    shifted = expm(1j * (w[0] * x + w[1] * p)) @ oscillator
    return jnp.concatenate((orbital[0] * shifted, orbital[1] * oscillator))


fock_kets = jax.jit(jax.vmap(fock_ket, in_axes=(0, None)), static_argnums=1)


def fock_tangent(lin: tangent.Linearization, cutoff: int) -> tuple[jax.Array, jax.Array]:
    """The variational state and its tangent vectors along the columns of `lin.basis`.

    Central differences between kets with a positive overlap with the state. The displaced covariances leave the pure
    states only at second order in the step.
    """
    psi = fock_ket(lin.state, cutoff)
    shifts = STEP * jnp.eye(lin.basis.shape[1])
    displaced = jax.vmap(lambda d: jax.tree.map(jnp.add, lin.state, lin.lift(d)))
    kets = fock_kets(displaced(jnp.concatenate((shifts, -shifts))), cutoff)
    kets *= jnp.exp(-1j * jnp.angle(kets @ psi.conj()))[:, None]
    forward, backward = jnp.split(kets, 2)
    V = (forward - backward).T / (2 * STEP)
    return psi, V - jnp.outer(psi, psi.conj() @ V)


def excitations(hop: float, g: float, cutoff: int) -> dict:
    """All spectra at one coupling."""
    H, start = problem(hop, g)
    found = minimizers.minimize(H, start, tol=1e-11).checked()
    lin = tangent.linearize(H, found.value)
    flow, projected = lin.modes(), lin.projected_modes()
    if not (flow.definite and projected.definite):
        raise RuntimeError(f"The state at t = {hop}, g = {g} is no minimum.")
    fixed_gate = operator.InFrame(H, found.value.transformation)
    frozen = tangent.linearize(fixed_gate, found.value.reference).modes()
    boson, fermion = tangent.quasiparticle_energies(fixed_gate, found.value.reference)

    dense = fock_hamiltonian(H, cutoff)
    levels, kets = jnp.linalg.eigh(dense)
    doubled = jnp.linalg.eigvalsh(fock_hamiltonian(H, 2 * cutoff))
    psi, V = fock_tangent(lin, cutoff)
    E = found.objective
    gram = V.conj().T @ V
    # The eight real directions span four complex dimensions.
    weight, U = jnp.linalg.eigh(gram)
    span = V @ U[:, 4:] / jnp.sqrt(weight[4:])
    shifted = dense - E * jnp.eye(len(dense))
    fock_projected = jnp.linalg.eigvalsh(span.conj().T @ shifted @ span)
    space = jnp.column_stack((psi, span))
    if jnp.any(E + projected.frequencies < levels[1:5] - 1e-9):
        raise RuntimeError("A projected level lies below the exact one.")
    return {
        "g": g,
        "E_variational": E,
        "E_exact": levels[0],
        "energy_variance": jnp.linalg.norm(shifted @ psi) ** 2,
        "fock_energy_error": (psi.conj() @ dense @ psi).real - E,
        "gram_error": jnp.abs(gram - (lin.metric + 1j * lin.symplectic_form) / 2).max(),
        "projected_error": jnp.abs(fock_projected - projected.frequencies).max(),
        "cutoff_error": jnp.abs(doubled[: LEVELS + 1] - levels[: LEVELS + 1]).max(),
        "stationarity": lin.stationarity,
        "leakage": lin.leakage,
        "kahler_defect": lin.kahler_defect,
        "residual": max(flow.residual, projected.residual, frozen.residual),
        "exact": levels[1 : LEVELS + 1] - levels[0],
        "captured": jnp.sum(jnp.abs(space.conj().T @ kets[:, 1 : LEVELS + 1]) ** 2, axis=0),
        "tdvp": flow.frequencies,
        "projected": projected.frequencies,
        "frozen": frozen.frequencies,
        "quasiparticle": jnp.sort(jnp.array([boson[0], 2 * boson[0], fermion.sum()])),
    }


class Bond(Config):
    """Excitations at 21 couplings up to g = 2, with `cutoff` levels of the oscillator."""

    hop: float
    cutoff: int = 80

    def compute(self, run: Run) -> tuple[dict, dict]:
        rows = [excitations(self.hop, g, self.cutoff) for g in np.linspace(0, 2, 22)[1:]]
        return {}, {name: np.stack([row[name] for row in rows]) for name in rows[0]}


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def table(run: Run) -> pd.DataFrame:
    """One row for each coupling, with numbered columns for the levels."""
    columns = {}
    for name, values in run.load_arrays().items():
        columns |= {name: values} if values.ndim == 1 else {f"{name}_{k}": v for k, v in enumerate(values.T, 1)}
    return pd.DataFrame(columns).map(lambda value: float(f"{value:.10g}"))


def spectra(data: pd.DataFrame) -> Figure:
    """Excitation energies, and weights of the exact levels in the span of the state and its tangent vectors."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.3, 2.8))
    looks = {
        "exact": ("exact levels", {"color": GRAY, "lw": 0.8}),
        "tdvp": ("linearized flow", {"color": BLUE, "marker": "o", "ls": "", "mfc": "none"}),
        "quasiparticle": ("quasiparticle sums", {"color": RUST, "marker": "x", "ls": ""}),
    }
    for name, (label, look) in looks.items():
        levels = data.filter(like=f"{name}_")
        left.plot(data["g"], levels, label=[label, *[None] * (levels.shape[1] - 1)], **look)
    left.set(xlabel="$g$", ylabel=r"excitation energy $/\,\omega_b$")
    left.legend(loc="upper left")
    for first, look in ((1, {"color": BLUE}), (3, {"color": RUST}), (5, {"color": GRAY, "ls": "--"})):
        weights = data[[f"captured_{first}", f"captured_{first + 1}"]]
        right.plot(data["g"], weights, label=[f"{first}, {first + 1}", None], **look)
    right.set(xlabel="$g$", ylabel=r"weight in span$\{\Psi,\,$tangent$\}$", ylim=(0, 1.02))
    right.legend(title="levels", loc="center left", alignment="left")
    return fig


FILES = {f"hop{hop}/bond.csv": (Bond(hop=hop), table) for hop in HOPPINGS}


@plotting.style()
def plot() -> None:
    for hop in HOPPINGS:
        name = f"repro_fig14_tangent_hop{hop}".replace(".", "")
        fig = spectra(read_data(HERE / f"hop{hop}/bond.csv"))
        plotting.savefig(fig, HERE / f"hop{hop}/bond.pdf", webp=ASSETS / f"{name}.webp", close=True)


def main(options: SweepOptions) -> None:
    make_files(FILES, HERE, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
