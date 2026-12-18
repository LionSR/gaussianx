"""Coherent states z = T z̃ with fixed covariance, as variational states of `gaussianx`.

`arXiv:2004.01015` uses [q_j, p_k] = i δ_jk with ξ = (q_1, …, p_1, …) and Γ = 1.
`BosonGaussian` uses R = √2 ξ, so Δ_R = √2 z and Γ_b = 1.
"""

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import msgspec
import numpy as np
from jax import Array

from gaussianx import operator, vqs
from gaussianx.geometry import TangentGeometry


class Panel(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    r: float
    phi: float


class Example20(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """The `example20` section of params.yaml."""

    eps: tuple[float, float]
    start: tuple[float, float]
    t_end: float
    dt: float
    stride: int
    panels: dict[str, Panel]
    conserve_energy: tuple[str, ...]


class PartialKahler(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """The `partial_kahler` section of params.yaml."""

    r: float
    h0: tuple[tuple[float, ...], ...]
    start: tuple[float, ...]
    t_end: float
    dt: float
    stride: int


def example20_embedding(r):
    """T of Eq. (268)."""
    c, s = np.cosh(r), np.sinh(r)
    return np.array([[c, 0], [s, 0], [0, c], [0, -s]])


def partial_kahler_embedding(r):
    """Mode 1 keeps its own plane, modes 2 and 3 share the plane of Example 20."""
    T = np.zeros((6, 4))
    T[0, 0] = T[3, 1] = 1
    T[np.ix_([1, 2, 4, 5], [2, 3])] = example20_embedding(r)
    return T


def readout(T):
    """P with P T = 1 that reads the coordinates off an exact state, Eq. (271)."""
    J = symplectic(len(T) // 2)
    return np.linalg.solve(T.T @ J @ T, T.T @ J)


def symplectic(n):
    return np.kron([[0, 1], [-1, 0]], np.eye(n))


def mixing(eps, phi):
    """h_0 of Eq. (272), in the 2φ convention."""
    (e1, e2), c, s = eps, np.cos(phi), np.sin(phi)
    off = (e1 - e2) * c * s
    return np.array([[e1 * c**2 + e2 * s**2, off], [off, e1 * s**2 + e2 * c**2]])


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class CoherentPlane:
    """The submanifold z = T z̃. The embedding is fixed, only z̃ evolves."""

    zt: Array
    embedding: tuple = field(metadata={"static": True})
    sector = "coherent_plane"

    @classmethod
    def of(cls, zt, T):
        return cls(jnp.asarray(zt, dtype=float), tuple(map(tuple, T.tolist())))

    @property
    def T(self):
        return jnp.array(self.embedding)

    @property
    def J(self):
        return jnp.asarray(symplectic(len(self.embedding) // 2))

    def displacement(self):
        return self.T @ self.zt

    def to_boson_gaussian(self):
        z = self.displacement()
        return vqs.BosonGaussian(jnp.sqrt(2.0) * z, jnp.eye(len(z)))

    def particle_number(self):
        z = self.displacement()
        return z @ z / 2

    def tangent_geometry(self):
        return TangentGeometry(self.T.T @ self.T, self.T.T @ self.J @ self.T)

    def imaginary_force(self, H):
        """2 Im⟨V_μ|H|ψ⟩."""
        return self.T.T @ self.J @ H.h @ self.displacement()

    def berry_connection(self):
        """Im⟨ψ|∂_μψ⟩ in the Weyl gauge."""
        return -(self.T.T @ self.J @ self.displacement()) / 2


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class Quadratic:
    """H = ½ ξᵀ h ξ − ½ tr h_0 with h = h_0 ⊕ h_0, normal ordered."""

    h: Array
    sector = "coherent_plane"

    @classmethod
    def of(cls, h0):
        return cls(jnp.kron(jnp.eye(2), jnp.asarray(h0, dtype=float)))

    def energy(self, state):
        z = state.displacement()
        return z @ self.h @ z / 2

    def to_harmonic(self):
        return operator.Harmonic(self.h, constant=-jnp.trace(self.h) / 4)


def exact(H, state, times):
    """z(t) under the full quadratic Hamiltonian, without projection."""
    K = symplectic(len(state.embedding) // 2) @ H.h
    frequencies, U = jnp.linalg.eigh(-1j * K)
    amplitudes = U.conj().T @ state.displacement()
    return (jnp.exp(1j * jnp.outer(times, frequencies)) * amplitudes @ U.T).real


def steps(p):
    """Number of steps and the saved times."""
    n = round(p.t_end / p.dt)
    return n, np.arange(0, n + 1, p.stride) * p.dt
