r"""Oriented pure fermionic branch kets and the branch overlap dispatch.

Holds `SlaterKet` and `HFBKet`, and `branch_overlap`, which evaluates
$\langle a | b \rangle$ for every supported bosonic and fermionic branch type.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
from jax import Array
import jax.numpy as jnp

from ..._state import VariationalState
from ...gaussian import fermions, overlap, transition
from ...geometry.manifolds import (
    _wirtinger_to_euc,
    project_grassmann,
    project_hfb_uv,
    retract_hfb_uv,
)
from ...geometry.tangent import qr_orthonormalize as _qr_orthonormalize
from .._base import _PureState
from ..gaussian import BosonGaussian, BosonKet, Coherent
from ..slater import SpinSlater
from .branches import _coherent_eye_like, _extract_boson_moments


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SlaterKet(_PureState):
    r"""Oriented fixed-particle-number spinless Slater determinant ket.

    Encodes the normalized ket

    $$
    |U\rangle = \prod_{k=0}^{N_{\mathrm{occ}} - 1} \left(\sum_{i=0}^{N-1} U_{ik} c_i^\dagger\right) |0\rangle
    $$

    from orthonormal orbital columns `orbitals` ($U^\dagger U = I_{N_{\mathrm{occ}}}$)
    of shape `(..., N, N_occ)`. The global ket phase is carried directly by column
    orientations (right-multiplying by a unitary $R$ scales $|U\rangle$ by $\det R$).
    """

    orbitals: Array
    sector = "fermion"
    needs_retraction = True
    _retract_ode_stages = False
    _uses_transition_contraction = True

    @property
    def n_modes(self) -> int:
        r"""Number of single-particle modes $N$."""
        return int(self.orbitals.shape[-2])

    @property
    def n_occ(self) -> int:
        r"""Number of occupied fermions $N_{\mathrm{occ}}$."""
        return int(self.orbitals.shape[-1])

    @property
    def Gamma_f(self) -> Array:
        r"""Dense $2N \times 2N$ Nambu covariance $\langle C C^\dagger \rangle$ formed on request."""
        U = self.orbitals
        P = U @ U.conj().mT
        return fermions.normal_covariance(P.mT)

    @classmethod
    def fermi_sea(cls, h: Array, n_occ: int) -> SlaterKet:
        r"""Construct the ground Slater ket occupying the lowest `n_occ` eigenstates of Hermitian `h`."""
        h_arr = jnp.asarray(h)
        h_herm = 0.5 * (h_arr + h_arr.conj().mT)
        _, U = jnp.linalg.eigh(h_herm)
        return cls(orbitals=U[..., :, : int(n_occ)])

    def orthonormalize(self) -> SlaterKet:
        r"""Return a phase-stabilized QR-orthonormalized `SlaterKet` satisfying $U^\dagger U = I$."""
        return SlaterKet(orbitals=_qr_orthonormalize(self.orbitals))

    def retract(self) -> SlaterKet:
        r"""Manifold retraction onto isometric orbital frames $U^\dagger U = I$."""
        return self.orthonormalize()

    def retract_step(self, tangent: SlaterKet, step: float | Array) -> SlaterKet:
        r"""QR retraction along tangent $U + \alpha\,\delta U$ onto isometric frames $U^\dagger U = I$."""
        return SlaterKet(
            orbitals=_qr_orthonormalize(self.orbitals + step * tangent.orbitals).astype(
                self.orbitals.dtype
            )
        )

    def riemannian_grad(self, euc_grad: SlaterKet) -> SlaterKet:
        r"""Grassmann horizontal Riemannian gradient $G - U (U^\dagger G)$."""
        U = self.orbitals
        g_euc = _wirtinger_to_euc(U, euc_grad.orbitals)
        return SlaterKet(orbitals=project_grassmann(U, g_euc).astype(U.dtype))

    def perturb(self, key: Array, scale: float = 0.25, *, unitary: bool = False) -> SlaterKet:
        r"""Manifold-retracted Gaussian or small Cayley unitary orbital perturbation."""
        U = self.orbitals
        if unitary:
            Q = fermions.small_unitary_rotation(U.shape[-2], key, U.dtype, scale)
            return SlaterKet(orbitals=_qr_orthonormalize((Q @ U).astype(U.dtype)))
        return VariationalState.perturb(self, key, scale=scale)

    def overlap(self, other: SlaterKet) -> Array:
        r"""Exact signed overlap $\langle \mathrm{self} | \mathrm{other} \rangle = \det(U_a^\dagger U_b)$."""
        return transition.slater_transition(self.orbitals, other.orbitals).overlap

    def entropy(self) -> Array:
        return jnp.zeros((), dtype=self.orbitals.real.dtype)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class HFBKet(_PureState):
    r"""Oriented paired HFB / Bogoliubov fermionic Gaussian ket in canonical Robledo gauge.

    Stores Bogoliubov blocks `U` and `V` of shape `(..., N, N)` forming the unitary
    transformation $W = \begin{pmatrix} U & V^* \\ V & U^* \end{pmatrix}$ with
    quasiparticle annihilators $\beta = U^\dagger c + V^\dagger c^\dagger$. On the
    Thouless chart ($\det U \neq 0$), represents the single-valued ket

    $$
    |U, V\rangle = \frac{\det(U)^*}{|\det U|^{1/2}}
    \exp\!\left(\tfrac{1}{2} c^\dagger (V U^{-1})^* c^\dagger\right) |0\rangle.
    $$
    """

    U: Array
    V: Array
    sector = "fermion"
    needs_retraction = True
    _retract_ode_stages = False
    _uses_transition_contraction = True

    @property
    def n_modes(self) -> int:
        r"""Number of fermionic modes $N$."""
        return int(self.U.shape[-1])

    @property
    def Gamma_f(self) -> Array:
        r"""Dense $2N \times 2N$ Nambu covariance $\langle C C^\dagger \rangle = \begin{pmatrix} U U^\dagger & U V^\dagger \\ V U^\dagger & V V^\dagger \end{pmatrix}$."""
        U, V = self.U, self.V
        top = jnp.concatenate((U @ U.conj().mT, U @ V.conj().mT), axis=-1)
        bot = jnp.concatenate((V @ U.conj().mT, V @ V.conj().mT), axis=-1)
        return jnp.concatenate((top, bot), axis=-2)

    @classmethod
    def from_thouless(cls, Z: Array) -> HFBKet:
        r"""Construct canonical `HFBKet` from skew-symmetric Thouless matrix $Z$ via `hfb_from_thouless`."""
        U, V = transition.hfb_from_thouless(Z)
        return cls(U=U, V=V)

    @classmethod
    def vacuum(cls, n_modes: int, *, dtype=None) -> HFBKet:
        r"""Construct the fermionic vacuum $|0\rangle$ with $U = I_N$, $V = 0$."""
        n = int(n_modes)
        U = jnp.eye(n, dtype=dtype)
        V = jnp.zeros((n, n), dtype=U.dtype)
        return cls(U=U, V=V)

    def retract(self) -> HFBKet:
        r"""Polar retraction onto the unitary particle–hole symmetric Bogoliubov manifold."""
        U_p, V_p = retract_hfb_uv(self.U, self.V)
        return HFBKet(U=U_p.astype(self.U.dtype), V=V_p.astype(self.V.dtype))

    def retract_step(self, tangent: HFBKet, step: float | Array) -> HFBKet:
        r"""Polar retraction along $(U + \alpha\,\delta U, V + \alpha\,\delta V)$."""
        U_p, V_p = retract_hfb_uv(self.U + step * tangent.U, self.V + step * tangent.V)
        return HFBKet(U=U_p.astype(self.U.dtype), V=V_p.astype(self.V.dtype))

    def riemannian_grad(self, euc_grad: HFBKet) -> HFBKet:
        r"""Riemannian gradient projected onto the unitary particle–hole symmetric tangent space."""
        gU = _wirtinger_to_euc(self.U, euc_grad.U)
        gV = _wirtinger_to_euc(self.V, euc_grad.V)
        pU, pV = project_hfb_uv(self.U, self.V, gU, gV)
        return HFBKet(U=pU.astype(self.U.dtype), V=pV.astype(self.V.dtype))

    def perturb(self, key: Array, scale: float = 0.25, *, unitary: bool = False) -> HFBKet:
        r"""Manifold-retracted Gaussian or PH-even Bogoliubov Cayley rotation perturbation."""
        if not unitary:
            return VariationalState.perturb(self, key, scale=scale)
        U, V = self.U, self.V
        n = U.shape[-1]
        dtype = U.dtype
        rdtype = jnp.finfo(dtype).dtype
        if jnp.iscomplexobj(U):
            kr, ki = jax.random.split(key)
            G = (
                jax.random.normal(kr, (2 * n, 2 * n), dtype=rdtype)
                + 1j * jax.random.normal(ki, (2 * n, 2 * n), dtype=rdtype)
            ).astype(dtype)
        else:
            G = jax.random.normal(key, (2 * n, 2 * n), dtype=rdtype).astype(dtype)
        Om = 0.5 * (G - G.conj().T)
        Om = 0.5 * (Om + jnp.roll(Om.conj(), (n, n), axis=(-2, -1)))
        norm_o = jnp.linalg.norm(Om)
        safe_norm = jnp.where(norm_o > 0, norm_o, jnp.ones_like(norm_o))
        Om = jnp.where(norm_o > 0, (jnp.asarray(scale, dtype=rdtype) / safe_norm) * Om, Om)
        Q = fermions.cayley_unitary(Om, jnp.asarray(1.0, dtype=rdtype))
        col = jnp.concatenate((U, V), axis=-2)
        col_new = Q @ col
        U_p, V_p = retract_hfb_uv(col_new[..., :n, :], col_new[..., n:, :])
        return HFBKet(U=U_p.astype(U.dtype), V=V_p.astype(V.dtype))

    def overlap(self, other: HFBKet) -> Array:
        r"""Exact signed Robledo Pfaffian overlap $\langle \mathrm{self} | \mathrm{other} \rangle$."""
        return transition.hfb_transition(self.U, self.V, other.U, other.V).overlap

    def entropy(self) -> Array:
        return jnp.zeros((), dtype=self.U.real.dtype)


def branch_overlap(a: Any, b: Any) -> Array:
    r"""Compute exact signed complex overlap $\langle a | b \rangle$ for any matching Gaussian branch pair.

    Supports `BosonKet` (`Coherent` or `BosonGaussian`), bare `Coherent` / `BosonGaussian`,
    `SlaterKet`, `SpinSlater`, and `HFBKet`, delegating directly to `gaussian.overlap`
    and `gaussian.transition` (NaN-free under `jax.grad` even at exact $S_{ab} = 0$).
    """
    if isinstance(a, (BosonKet, Coherent, BosonGaussian)) and isinstance(
        b, (BosonKet, Coherent, BosonGaussian)
    ):
        da, Ga, pa, ca = _extract_boson_moments(a)
        db, Gb, pb, cb = _extract_boson_moments(b)
        if ca and cb:
            return overlap.coherent_amplitude(da, db, pa, pb)
        Ga_full = _coherent_eye_like(da) if ca else Ga
        Gb_full = _coherent_eye_like(db) if cb else Gb
        return overlap.amplitude(da, Ga_full, db, Gb_full, pa, pb)

    if isinstance(a, SlaterKet) and isinstance(b, SlaterKet):
        return transition.slater_transition(a.orbitals, b.orbitals).overlap

    if isinstance(a, SpinSlater) and isinstance(b, SpinSlater):
        s_dn = transition.slater_transition(a.down, b.down).overlap
        s_up = transition.slater_transition(a.up, b.up).overlap
        return s_dn * s_up

    if isinstance(a, HFBKet) and isinstance(b, HFBKet):
        return transition.hfb_transition(a.U, a.V, b.U, b.V).overlap

    raise TypeError(
        f"Unsupported or mismatched branch types for branch_overlap: "
        f"{type(a).__name__} and {type(b).__name__}."
    )
