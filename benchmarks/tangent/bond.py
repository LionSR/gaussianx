"""One electron on a bond with one oscillator: tangent spectra against exact levels.

H = −t (c₀†c₁ + h.c.) + ω b†b + g x n₀ with x = b + b†. The variational state
is a product Gaussian dressed by a moving conditional displacement. The
Fock-space routines below use NumPy and SciPy only: they share no Wick
contraction, connection or gradient with the library.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import tyro
from scipy import linalg

from flowngs import driver, operator, plotting, transformations, vqs
from flowngs.observable import tangent

HERE = Path(__file__).parent
LEVELS = 6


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
    b = np.diag(np.sqrt(np.arange(1.0, cutoff)), 1)
    return b + b.T, 1j * (b.T - b)


def fock_hamiltonian(hop, g, omega, cutoff):
    """Dense H on (site of the electron) ⊗ (oscillator level)."""
    x, _ = ladder(cutoff)
    number = np.diag(np.arange(cutoff, dtype=float))
    site0 = np.diag([1.0, 0.0])
    hopping = -hop * np.array([[0.0, 1.0], [1.0, 0.0]])
    return (
        np.kron(hopping, np.eye(cutoff))
        + omega * np.kron(np.eye(2), number)
        + g * np.kron(site0, x)
    )


def fock_ket(state, cutoff):
    """|Ψ⟩ = U |Gaussian oscillator⟩ ⊗ |orbital⟩, up to a global phase.

    The oscillator factor is the ground state of the parent Hamiltonian
    (R − Δ)ᵀ Γ_b⁻¹ (R − Δ)/4, the orbital the occupied eigenvector of ⟨c†c⟩.
    """
    b, f, w = state.reference.bosons, state.reference.fermions, state.transformation.w
    x, p = ladder(cutoff)
    R = [x - b.Delta_R[0] * np.eye(cutoff), p - b.Delta_R[1] * np.eye(cutoff)]
    A = np.linalg.inv(np.asarray(b.Gamma_b))
    parent = sum(A[i, j] * R[i] @ R[j] for i in range(2) for j in range(2)) / 4
    oscillator = linalg.eigh((parent + parent.conj().T) / 2)[1][:, 0]
    rho = np.asarray(f.Gamma_f)[2:, 2:]
    orbital = linalg.eigh(rho)[1][:, -1].conj()
    shifted = linalg.expm(1j * (w[0] * x + w[1] * p)) @ oscillator
    return np.concatenate((orbital[0] * shifted, orbital[1] * oscillator))


def fock_tangent(lin, cutoff, step=1e-4):
    """Reference ket and centered tangent vectors along the columns of lin.basis.

    Central differences in the gauge ⟨Ψ₀|Ψ⟩ > 0. The displaced covariances
    leave the pure manifold only at second order in the step.
    """
    psi = fock_ket(lin.state, cutoff)

    def displaced(k, sign):
        shift = lin.lift(sign * step * np.eye(lin.basis.shape[1])[k])
        ket = fock_ket(jax.tree.map(jnp.add, lin.state, shift), cutoff)
        return ket * np.exp(-1j * np.angle(psi.conj() @ ket))

    V = np.stack(
        [
            (displaced(k, 1) - displaced(k, -1)) / (2 * step)
            for k in range(lin.basis.shape[1])
        ],
        axis=1,
    )
    return psi, V - np.outer(psi, psi.conj() @ V)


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
    quasiparticle = np.sort([boson[0], 2 * boson[0], fermion.sum()])

    dense = fock_hamiltonian(hop, g, omega, cutoff)
    levels, kets = linalg.eigh(dense)
    doubled = linalg.eigvalsh(fock_hamiltonian(hop, g, omega, 2 * cutoff))
    gaps = levels[1 : LEVELS + 1] - levels[0]
    psi, V = fock_tangent(lin, cutoff)
    E = float(lin.state.expect(H))
    shifted = dense - E * np.eye(len(dense))
    gram = V.conj().T @ V
    # The eight real directions span four complex dimensions.
    weight, U = linalg.eigh(gram)
    span = V @ U[:, 4:] / np.sqrt(weight[4:])
    fock_projected = linalg.eigvalsh(span.conj().T @ shifted @ span)
    space = np.column_stack((psi, span))
    captured = np.sum(np.abs(space.conj().T @ kets[:, : LEVELS + 1]) ** 2, axis=0)
    # Ritz values of H on span{Ψ, tangent} bound the exact levels in order.
    assert np.all(E + projected.frequencies >= levels[1:5] - 1e-9)

    row = {
        "g": g,
        "E_variational": E,
        "E_exact": levels[0],
        "energy_variance": np.linalg.norm(shifted @ psi) ** 2,
        "fock_energy_error": (psi.conj() @ dense @ psi).real - E,
        "gram_error": np.max(
            np.abs(gram - (lin.metric + 1j * lin.symplectic_form) / 2)
        ),
        "projected_error": np.max(np.abs(fock_projected - projected.frequencies)),
        "cutoff_error": np.max(np.abs(doubled[: LEVELS + 1] - levels[: LEVELS + 1])),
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
    return row, found.state


def scan(hop, omega, couplings, cutoff):
    rows, state = [], None
    for g in couplings:
        row, state = point(hop, g, omega, state, cutoff)
        rows.append(row)
    return pd.DataFrame(rows)


@plotting.style()
def plot(frame, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(7.1, 3.0))
    left, right = fig.subplots(1, 2)
    g = frame["g"]
    for k in range(1, LEVELS + 1):
        left.plot(
            g,
            frame[f"exact_{k}"],
            color=plotting.GRAY,
            lw=0.8,
            label="exact levels" if k == 1 else None,
        )
    for name, label, color, marker in (
        ("tdvp", "linearized flow", plotting.BLUE, "o"),
        ("quasiparticle", "quasiparticle sums", plotting.RUST, "x"),
    ):
        columns = frame.filter(regex=rf"^{name}_\d")
        for k, key in enumerate(columns):
            left.plot(
                g,
                frame[key],
                marker,
                color=color,
                mfc="none",
                label=label if k == 0 else None,
            )
    left.set(xlabel="$g$", ylabel=r"excitation energy $/\,\omega_b$")
    left.legend(loc="upper left")
    for levels, label, color, ls in (
        ((1, 2), "exact levels 1, 2", plotting.BLUE, "-"),
        ((3, 4), "levels 3, 4", plotting.RUST, "-"),
        (range(5, LEVELS + 1), f"levels 5, {LEVELS}", plotting.GRAY, "--"),
    ):
        for k in levels:
            right.plot(
                g,
                frame[f"captured_{k}"],
                color=color,
                ls=ls,
                label=label if k == levels[0] else None,
            )
    right.legend(loc="lower left")
    right.set(
        xlabel="$g$",
        ylabel=r"weight in span$\{\Psi,\,$tangent$\}$",
        ylim=(0, 1.02),
    )
    plotting.savepdf(fig, path)


def main(
    hop: float = 0.6,
    omega: float = 1.0,
    g_max: float = 2.0,
    points: int = 21,
    cutoff: int = 80,
    output: Path = HERE,
    exact: bool = True,
):
    """Tabulate tangent spectra of the dressed bond against exact diagonalization.

    Args:
        hop: Hopping amplitude t.
        omega: Oscillator frequency.
        g_max: Largest coupling; the scan starts at g_max / points.
        points: Number of couplings.
        cutoff: Oscillator levels kept; the exact levels are compared at twice this.
        output: Directory for bond.csv and bond.pdf.
        exact: Diagonalize in Fock space. Run this on a compute node; with
            --no-exact only redraw the figure from an existing bond.csv.
    """
    with jax.enable_x64():
        path = output / "bond.csv"
        if exact:
            output.mkdir(parents=True, exist_ok=True)
            couplings = np.linspace(0, g_max, points + 1)[1:]
            frame = scan(hop, omega, couplings, cutoff)
            frame.to_csv(path, index=False, lineterminator="\n", float_format="%.10g")
        plot(pd.read_csv(path), output / "bond.pdf")


if __name__ == "__main__":
    tyro.cli(main)
