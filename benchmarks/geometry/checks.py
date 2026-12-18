"""Independent checks of the variational principles: errors quoted in README.md.

The Fock-space reference uses kets, finite differences and matrix exponentials only,
no formula of `gaussianx.geometry`.
"""

import json
import sys

import jax
import jax.numpy as jnp
import msgspec
import numpy as np
import pandas as pd
from scipy.linalg import expm

from gaussianx.geometry import TangentGeometry, project_flow
from gaussianx.observable import tangent

import dimer
import manifold
from trajectories import schrodinger_error, velocity


def worst(a, b):
    return np.abs(np.asarray(a) - np.asarray(b)).max()


def fock_space(p, zt=(0.8, -0.5), levels=16, step=1e-6, t=1.5):
    """Geometry, forces and evolution of panel (a) in a truncated two-mode Fock space."""
    r, phi = p.panels["a"].r, p.panels["a"].phi
    T = manifold.example20_embedding(r)
    h0 = manifold.mixing(p.eps, phi)
    H = manifold.Quadratic.of(h0)
    state = manifold.CoherentPlane.of(zt, T)

    b = np.diag(np.sqrt(np.arange(1.0, levels)), 1)
    a = [np.kron(b, np.eye(levels)), np.kron(np.eye(levels), b)]
    q = [(x + x.T) / np.sqrt(2) for x in a]
    k = [1j * (x.T - x) / np.sqrt(2) for x in a]
    H_fock = sum(h0[i, j] * a[i].T @ a[j] for i in range(2) for j in range(2))
    N_fock = sum(x.T @ x for x in a)

    def ket(zt):
        z = T @ zt
        return expm(1j * (z[2] * q[0] + z[3] * q[1] - z[0] * k[0] - z[1] * k[1]))[:, 0]

    zt = np.array(zt)
    psi = ket(zt)
    d = np.stack([(ket(zt + e) - ket(zt - e)) / (2 * step) for e in step * np.eye(2)], axis=1)
    V = d - np.outer(psi, psi.conj() @ d)
    force = 2 * V.conj().T @ (H_fock @ psi)
    E = (psi.conj() @ H_fock @ psi).real
    residual = H_fock @ psi - E * psi

    def error(principle, conserve=False):
        v = velocity(H, state, principle, conserve)
        exact = np.linalg.norm(V @ v + 1j * residual)
        return abs(exact - schrodinger_error(H, state, v))

    start = np.array([1.0, 0.0])
    moved = expm(-1j * t * H_fock) @ ket(start)
    K = manifold.symplectic(2) @ np.asarray(H.h)
    quadratures = np.tensordot(manifold.readout(T), np.stack([*q, *k]), axes=1)
    geometry = state.tangent_geometry()
    return {
        "gram": worst(2 * V.conj().T @ V, geometry.metric + 1j * geometry.symplectic),
        "berry_connection": worst((psi.conj() @ d).imag, state.berry_connection()),
        "energy": abs(E - H.energy(state)),
        "energy_boson_gaussian": abs(
            H.to_harmonic().energy(state.to_boson_gaussian()) - H.energy(state)
        ),
        "particle_number": abs((psi.conj() @ N_fock @ psi).real - state.particle_number()),
        "energy_gradient": worst(force.real, jax.grad(lambda s: H.energy(s))(state).zt),
        "imaginary_force": worst(force.imag, state.imaginary_force(H)),
        "schrodinger_error": max(
            error("lagrangian"), error("mclachlan"), error("mclachlan", conserve=True)
        ),
        "evolution": worst(
            [(moved.conj() @ x @ moved).real for x in quadratures],
            manifold.readout(T) @ expm(t * K) @ T @ start,
        ),
    }


def coordinate_invariance(p, seed=7):
    """The velocity of each principle in randomly mixed coordinates, mapped back."""
    state = manifold.CoherentPlane.of(p.start, manifold.partial_kahler_embedding(p.r))
    H = manifold.Quadratic.of(p.h0)
    M = jnp.asarray(2.5 * np.eye(4) + np.random.default_rng(seed).normal(size=(4, 4)))
    geometry = state.tangent_geometry()
    mixed = TangentGeometry(M.T @ geometry.metric @ M, M.T @ geometry.symplectic @ M)
    dE, force = jax.grad(lambda s: H.energy(s))(state).zt, state.imaginary_force(H)
    errors = {}
    for principle in ("lagrangian", "mclachlan", "kahlerized"):
        f = force if principle == "mclachlan" else None
        v = project_flow(geometry, dE, principle=principle, f_im=f)
        f = None if f is None else M.T @ f
        errors[f"gl4_{principle}"] = worst(
            M @ project_flow(mixed, M.T @ dE, principle=principle, f_im=f), v
        )
    return errors


def sum_rule(p):
    """The first moment of the response to x, which equals ω exactly."""
    g = p.response.g
    lin = tangent.linearize(dimer.hamiltonian(p, g), dimer.ground_state(p, g))
    modes = lin.modes()
    weights = lin.response_weights(modes, dimer.position(lin.state))
    return {"f_sum_rule": abs(jnp.sum(modes.frequencies.real * weights) - p.omega)}


if __name__ == "__main__":
    params, path = sys.argv[1:]
    params = json.loads(params)
    with jax.enable_x64():
        errors = (
            fock_space(msgspec.convert(params["example20"], manifold.Example20))
            | coordinate_invariance(msgspec.convert(params["partial_kahler"], manifold.PartialKahler))
            | sum_rule(msgspec.convert(params["dimer"], dimer.Dimer))
        )
    table = pd.DataFrame({"check": errors.keys(), "error": [float(e) for e in errors.values()]})
    table.to_csv(path, index=False, lineterminator="\n", float_format="%.3g")
