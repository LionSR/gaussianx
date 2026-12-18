"""One electron on a bond with one oscillator: tangent spectra against exact levels.

H = −t (c₀†c₁ + h.c.) + ω b†b + g x n₀ with x = b + b†. The variational state
is a product Gaussian dressed by a moving conditional displacement. The
Fock-space routines below use dense matrices only: they share no Wick
contraction, connection or gradient with the library.
"""

import sys

import jax
import jax.numpy as jnp
import msgspec
import numpy as np
import pandas as pd
from jax.scipy.linalg import expm

from gaussianx import driver, operator, transformations, vqs
from gaussianx.observable import tangent

LEVELS = 6


class Bond(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """The `bond` section of params.yaml."""

    omega: float
    g_max: float
    points: int
    cutoff: int


def problem(hop, g, omega):
    """Hamiltonian without zero-point energy and a half-occupied starting point."""
    t = jnp.array([[0.0, -hop], [-hop, 0.0]])
    I = jnp.eye(1)
    H = operator.DensityPhonon(
        t, omega * I, omega * I, jnp.array([[g, 0.0]]), constant=-omega / 2
    )
    rho = jnp.full((2, 2), 0.5)
    Z = jnp.zeros_like(rho)
    Gamma_f = jnp.block([[jnp.eye(2) - rho, Z], [Z, rho]])
    reference = vqs.ProductGaussian(
        vqs.BosonGaussian.vacuum(1), vqs.FermionGaussian(Gamma_f)
    )
    gate = transformations.ConditionalWeyl(jnp.zeros(2), orbital=0)
    return H, vqs.NonGaussian(reference, gate)


def ladder(cutoff):
    """x = b + b† and p = i(b† − b) on the lowest `cutoff` oscillator levels."""
    b = jnp.diag(jnp.sqrt(jnp.arange(1.0, cutoff)), 1)
    return b + b.T, 1j * (b.T - b)


def fock_hamiltonian(hop, g, omega, cutoff):
    """Dense H on (site of the electron) ⊗ (oscillator level)."""
    x, _ = ladder(cutoff)
    number = jnp.diag(jnp.arange(cutoff, dtype=float))
    site0 = jnp.diag(jnp.array([1.0, 0.0]))
    hopping = -hop * jnp.array([[0.0, 1.0], [1.0, 0.0]])
    return (
        jnp.kron(hopping, jnp.eye(cutoff))
        + omega * jnp.kron(jnp.eye(2), number)
        + g * jnp.kron(site0, x)
    )


def fock_ket(state, cutoff):
    """|Ψ⟩ = U |Gaussian oscillator⟩ ⊗ |orbital⟩, up to a global phase.

    The oscillator factor is the ground state of the parent Hamiltonian
    (R − Δ)ᵀ Γ_b⁻¹ (R − Δ)/4, the orbital the occupied eigenvector of ⟨c†c⟩.
    """
    b, f, w = state.reference.bosons, state.reference.fermions, state.transformation.w
    x, p = ladder(cutoff)
    R = jnp.stack((x, p)) - b.Delta_R[:, None, None] * jnp.eye(cutoff)
    parent = jnp.einsum("ij,iab,jbc->ac", jnp.linalg.inv(b.Gamma_b), R, R) / 4
    oscillator = jnp.linalg.eigh(parent)[1][:, 0]
    orbital = jnp.linalg.eigh(f.Gamma_f[2:, 2:])[1][:, -1].conj()
    shifted = expm(1j * (w[0] * x + w[1] * p)) @ oscillator
    return jnp.concatenate((orbital[0] * shifted, orbital[1] * oscillator))


fock_kets = jax.jit(jax.vmap(fock_ket, in_axes=(0, None)), static_argnums=1)


def fock_tangent(lin, cutoff, step=1e-4):
    """Reference ket and centered tangent vectors along the columns of lin.basis.

    Central differences in the gauge ⟨Ψ₀|Ψ⟩ > 0, all displaced kets in one
    batch. The displaced covariances leave the pure manifold only at second
    order in the step.
    """
    psi = fock_ket(lin.state, cutoff)
    shifts = step * jnp.eye(lin.basis.shape[1])
    displaced = jax.vmap(lambda d: jax.tree.map(jnp.add, lin.state, lin.lift(d)))
    kets = fock_kets(displaced(jnp.concatenate((shifts, -shifts))), cutoff)
    kets *= jnp.exp(-1j * jnp.angle(kets @ psi.conj()))[:, None]
    forward, backward = jnp.split(kets, 2)
    V = (forward - backward).T / (2 * step)
    return psi, V - jnp.outer(psi, psi.conj() @ V)


def point(hop, g, omega, start, cutoff):
    """All spectra at one coupling. Returns the table row and the optimized state."""
    H, initial = problem(hop, g, omega)
    found = driver.GroundState(H, start or initial, dt=0.02).solve(
        tol=1e-11, max_steps=400_000
    )
    lin = tangent.linearize(H, found.state)
    moving, projected = lin.modes(), lin.projected_modes()
    assert moving.definite and projected.definite
    gate, reference = lin.state.transformation, lin.state.reference
    framed = operator.InFrame(H, gate)
    frozen = tangent.linearize(framed, reference).modes()
    boson, fermion = tangent.quasiparticle_energies(framed, reference)
    quasiparticle = jnp.sort(jnp.array([boson[0], 2 * boson[0], fermion.sum()]))

    dense = fock_hamiltonian(hop, g, omega, cutoff)
    levels, kets = jnp.linalg.eigh(dense)
    doubled = jnp.linalg.eigvalsh(fock_hamiltonian(hop, g, omega, 2 * cutoff))
    gaps = levels[1 : LEVELS + 1] - levels[0]
    psi, V = fock_tangent(lin, cutoff)
    E = lin.state.expect(H)
    shifted = dense - E * jnp.eye(len(dense))
    gram = V.conj().T @ V
    # The eight real directions span four complex dimensions.
    weight, U = jnp.linalg.eigh(gram)
    span = V @ U[:, 4:] / jnp.sqrt(weight[4:])
    fock_projected = jnp.linalg.eigvalsh(span.conj().T @ shifted @ span)
    space = jnp.column_stack((psi, span))
    captured = jnp.sum(jnp.abs(space.conj().T @ kets[:, : LEVELS + 1]) ** 2, axis=0)
    # Ritz values of H on span{Ψ, tangent} bound the exact levels in order.
    assert jnp.all(E + projected.frequencies >= levels[1:5] - 1e-9)

    row = {
        "g": g,
        "E_variational": E,
        "E_exact": levels[0],
        "energy_variance": jnp.linalg.norm(shifted @ psi) ** 2,
        "fock_energy_error": (psi.conj() @ dense @ psi).real - E,
        "gram_error": jnp.max(
            jnp.abs(gram - (lin.metric + 1j * lin.symplectic_form) / 2)
        ),
        "projected_error": jnp.max(jnp.abs(fock_projected - projected.frequencies)),
        "cutoff_error": jnp.max(jnp.abs(doubled[: LEVELS + 1] - levels[: LEVELS + 1])),
        "stationarity": lin.stationarity,
        "leakage": lin.leakage,
        "kahler_defect": lin.kahler_defect,
        "residual": max(moving.residual, projected.residual, frozen.residual),
        "ground_weight": captured[0],
    }
    for name, values in (
        ("exact", gaps),
        ("captured", captured[1:]),
        ("tdvp", moving.frequencies),
        ("projected", projected.frequencies),
        ("frozen", frozen.frequencies),
        ("quasiparticle", quasiparticle),
    ):
        row |= {f"{name}_{k + 1}": value for k, value in enumerate(values)}
    return {key: float(value) for key, value in row.items()}, found.state


def scan(hop, p):
    """Follow the optimized state along the couplings, one table row each."""
    rows, state = [], None
    for g in np.linspace(0, p.g_max, p.points + 1)[1:]:
        row, state = point(hop, g, p.omega, state, p.cutoff)
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    hop, params, path = sys.argv[1:]
    with jax.enable_x64():
        frame = scan(float(hop), msgspec.json.decode(params, type=Bond))
    frame.to_csv(path, index=False, lineterminator="\n", float_format="%.10g")
