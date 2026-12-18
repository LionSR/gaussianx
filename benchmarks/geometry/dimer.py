"""Excitations and linear response of a Holstein dimer, arXiv:2004.01015 Sec. IV.B-C.

H = −t (c₀†c₁ + h.c.) + ω b†b + g x (n₀ − n₁). The mean field breaks the Z₂ symmetry
above g_c = √(ω t / 2).
"""

import sys

import jax
import jax.numpy as jnp
import msgspec
import numpy as np
import pandas as pd

from gaussianx import driver, operator, vqs
from gaussianx.observable import tangent


class Response(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    g: float
    eta: float
    kick: float
    dt: float
    t_end: float


class Dimer(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """The `dimer` section of params.yaml."""

    hop: float
    omega: float
    cutoff: int
    couplings: tuple[float, ...]
    response: Response


def hamiltonian(p, g):
    hopping = jnp.array([[0.0, -p.hop], [-p.hop, 0.0]])
    one = jnp.eye(1)
    coupling = jnp.array([[g, -g]])
    return operator.DensityPhonon(
        hopping, p.omega * one, p.omega * one, coupling, constant=-p.omega / 2
    )


def ground_state(p, g):
    """Relax from the mean-field solution, the symmetric one below g_c."""
    cosine = min(p.omega * p.hop / (2 * g * g), 1.0) if g else 1.0
    sine = np.sqrt(1 - cosine**2)
    orbital = jnp.sqrt(jnp.array([1 + sine, 1 - sine]) / 2)
    rho = jnp.outer(orbital, orbital)
    Gamma_f = jax.scipy.linalg.block_diag(jnp.eye(2) - rho, rho)
    bosons = vqs.BosonGaussian(jnp.array([-2 * g / p.omega * sine, 0.0]), jnp.eye(2))
    start = vqs.ProductGaussian(bosons, vqs.FermionGaussian(Gamma_f))
    flow = driver.GroundState(hamiltonian(p, g), start, dt=0.04)
    return flow.solve(tol=1e-12, max_steps=100_000).state


def fock_levels(p, g, cutoff):
    """Dense diagonalization on (site of the electron) ⊗ (oscillator level)."""
    b = np.diag(np.sqrt(np.arange(1.0, cutoff)), 1)
    sites, levels = np.eye(2), np.eye(cutoff)
    H = -p.hop * np.kron(sites[::-1], levels) + p.omega * np.kron(sites, b.T @ b)
    return np.linalg.eigvalsh(H + g * np.kron(np.diag([1.0, -1.0]), b + b.T))


def spectrum(p, g):
    """One table row: excitation energies in three approximations and from diagonalization."""
    H, state = hamiltonian(p, g), ground_state(p, g)
    lin = tangent.linearize(H, state)
    flow, projected = lin.modes(), lin.projected_modes()
    boson, fermion = tangent.quasiparticle_energies(H, state)
    levels = fock_levels(p, g, p.cutoff)
    E = H.energy(state)
    ritz = np.asarray(projected.frequencies.real)
    row = {
        "g": g,
        "x_eq": state.bosons.Delta_R[0],
        "E_var": E,
        "E_exact": levels[0],
        "kahler_defect": lin.kahler_defect,
        "stationarity": lin.stationarity,
        "leakage": lin.leakage,
        "hessian_asymmetry": lin.hessian_asymmetry,
        "mode_residual": max(flow.residual, projected.residual),
        "cutoff_error": np.abs(levels[:6] - fock_levels(p, g, p.cutoff + 20)[:6]).max(),
        # Negative values beyond rounding would violate the Ritz bound.
        "ritz_margin_min": np.min(E + ritz - levels[1 : 1 + len(ritz)]),
    }
    quasiparticles = sorted([float(boson[0]), 2 * float(boson[0]), float(fermion.sum())])
    for k in range(3):
        row[f"tdvp_{k + 1}"] = flow.frequencies[k].real
        row[f"proj_{k + 1}"] = ritz[k]
        row[f"qp_{k + 1}"] = quasiparticles[k]
    row |= {f"exact_{k}": levels[k] - levels[0] for k in range(1, 5)}
    return {key: float(value) for key, value in row.items()}


def position(state):
    """The derivative of ⟨x⟩ with respect to the variational parameters."""
    return vqs.ProductGaussian(
        vqs.BosonGaussian(jnp.array([1.0, 0.0]), jnp.zeros((2, 2))),
        vqs.FermionGaussian(jnp.zeros_like(state.fermions.Gamma_f)),
    )


class Kick:
    """The perturbation x, as a Hamiltonian."""

    sector = "mixed"

    def energy(self, state):
        return state.bosons.Delta_R[0]


def response(p):
    """−Im χ_xx / π from the tangent space and from the motion after a weak kick."""
    r = p.response
    H = hamiltonian(p, r.g)
    lin = tangent.linearize(H, ground_state(p, r.g))
    w = jnp.linspace(0.0, 2.2, 441)
    x = position(lin.state)
    chi = lin.susceptibility(x, x, w + 1j * r.eta)

    direction = lin.state.real_time_rhs(Kick())
    kicked = jax.tree.map(lambda y, dy: y + r.kick * dy, lin.state, direction)
    n = round(r.t_end / r.dt)
    _, motion = driver.RealTime(H, kicked, dt=r.dt).trajectory(n, lambda s, H, _: s.bosons.Delta_R[0])
    motion = (motion - lin.state.bosons.Delta_R[0]) / r.kick
    t = jnp.arange(n + 1) * r.dt
    transform = jax.vmap(lambda z: jnp.trapezoid(jnp.exp(1j * z * t) * motion, t))
    return pd.DataFrame(
        {
            "w": np.asarray(w),
            "A_tangent": np.asarray(-chi.imag / np.pi),
            "A_kick": np.asarray(-transform(w + 1j * r.eta).imag / np.pi),
        }
    )


if __name__ == "__main__":
    params, modes_path, response_path = sys.argv[1:]
    p = msgspec.json.decode(params, type=Dimer)
    with jax.enable_x64():
        modes = pd.DataFrame([spectrum(p, g) for g in p.couplings])
        absorption = response(p)
    modes.to_csv(modes_path, index=False, lineterminator="\n", float_format="%.10g")
    absorption.to_csv(response_path, index=False, lineterminator="\n", float_format="%.12g")
