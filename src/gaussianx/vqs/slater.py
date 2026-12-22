"""Fixed-particle-number spin Slater and canonical thermal spin-Slater states."""

from copy import replace
from dataclasses import dataclass, field
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from .._state import VariationalState, gaussian_noise_like
from ..gaussian import canonical, fermions
from ..geometry.manifolds import project_grassmann, retract_orthonormal, wirtinger_to_euc
from ..geometry.tangent import qr_orthonormalize
from ._base import _EnergyState, _ProjectedFlow, _PureState


def _project_unitary(V: Array, Z: Array) -> Array:
    r"""Orthogonal projection $\frac{1}{2}(Z - V Z^\dagger V)$ onto $T_V \mathrm{U}(N)$ (or $T_V \mathrm{O}(N)$)."""
    if V.shape[-1] == 0:
        return Z.astype(V.dtype)
    z = Z.astype(V.dtype)
    return (0.5 * (z - V @ z.conj().mT @ V)).astype(V.dtype)


def _center_costs(x: Array) -> Array:
    """Project mode-cost vectors onto the zero-mean hyperplane along the last axis."""
    if x.shape[-1] == 0:
        return x
    return x - jnp.mean(x, axis=-1, keepdims=True)


def _canonical_cost_metric_weights(x: Array, n_occ: int) -> Array:
    r"""Smooth positive diagonal Fisher metric weights $m_j (1 - m_j) + \varepsilon$ on mode costs $x \in \mathbb{R}_0^N$."""
    if x.shape[-1] == 0:
        return x
    m = canonical.canonical_marginals(x, n_occ)
    reg = jnp.asarray(1.0e-3, dtype=x.dtype)
    return m * (1.0 - m) + reg


def _canonical_cost_rgrad(x: Array, n_occ: int, euc_grad: Array) -> Array:
    r"""Fisher-metric Riemannian gradient on the zero-mean cost hyperplane $\mathbb{R}_0^N$."""
    g = jnp.real(euc_grad).astype(x.dtype)
    if x.shape[-1] == 0:
        return g
    inv_w = 1.0 / _canonical_cost_metric_weights(x, n_occ)
    raw = inv_w * g
    shift = jnp.sum(raw, axis=-1, keepdims=True) / jnp.sum(inv_w, axis=-1, keepdims=True)
    return raw - shift * inv_w


def _rotate_frame_unitary(X: Array, key: Array, scale: float) -> Array:
    """Apply a small Cayley unitary rotation to the leading orbital axis and re-orthonormalize."""
    if X.shape[-1] == 0:
        return X
    Q = fermions.small_unitary_rotation(X.shape[-2], key, X.dtype, scale)
    return qr_orthonormalize((Q @ X).astype(X.dtype)).astype(X.dtype)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SpinSlater(_PureState, _ProjectedFlow):
    r"""Two independent occupied orbital frames at fixed $(N_\downarrow, N_\uparrow)$ without pairing.

    Each real or complex matrix has shape `(n_sites, n_spin)` with orthonormal
    columns, giving physical one-body projectors $X X^\dagger$ whose energy is
    invariant under occupied-space unitary rotations. Time evolution tracks the
    projective ray; the global ket phase is omitted. No dense $4N \times 4N$
    Nambu matrix is stored (call `Gamma_f` to construct it on request).
    """

    down: Array
    up: Array
    sector = "fermion"
    needs_retraction = True
    _retract_ode_stages = False

    @classmethod
    def from_occupations(cls, occupations: Array, down: int, up: int, *, dtype=None) -> "SpinSlater":
        r"""The normalized Fock ket with the specified down and up occupations.

        Supply a binary array of shape `(2, n_sites)`. The two static
        populations determine the frame shapes under `jit`. Columns are
        in increasing site order within each spin. If the rows do not
        represent those populations the returned frames contain NaNs.
        """
        occ = jnp.asarray(occupations)
        if occ.ndim != 2 or occ.shape[0] != 2 or min(down, up) < 0 or max(down, up) > occ.shape[-1]:
            raise ValueError("Check the two occupation rows and the spin populations.")
        eye = jnp.eye(occ.shape[1], dtype=dtype)
        valid = jnp.all((occ == 0) | (occ == 1)) & jnp.all(occ.sum(-1) == jnp.array([down, up]))

        def frame(bits, count):
            return jnp.where(valid, eye[:, jnp.nonzero(bits, size=count)[0]], jnp.nan)

        return cls(frame(occ[0], down), frame(occ[1], up))

    @property
    def Gamma_f(self):
        r"""Dense $\langle C C^\dagger \rangle$ in blocked down/up order, formed only on request."""
        X = fermions.spin_block_orbitals(self.down, self.up)
        return fermions.normal_covariance((X @ X.conj().mT).mT)

    def entropy(self):
        """A normalized Slater state is pure at every fixed particle count."""
        return jnp.zeros((), self.down.real.dtype)

    def evolution_state(self, H, *, real_time):
        need_complex = real_time or getattr(H, "complex_frame", False)
        dtype = jnp.result_type(
            self.down, self.up, *jax.tree.leaves(H), 1j if need_complex else 1.0
        )
        return jax.tree.map(lambda x: x.astype(dtype, copy=False), self)

    def retract(self) -> "SpinSlater":
        """Orthonormalize the occupied frames after a full integration step."""
        return jax.tree.map(lambda X: qr_orthonormalize(X).astype(X.dtype), self)

    def retract_step(
        self, tangent: "SpinSlater", step: float | Array
    ) -> "SpinSlater":
        r"""Advance both spin frames along `tangent` by `step` and QR-orthonormalize onto $X^\dagger X = I$."""
        return jax.tree.map(
            lambda X, dX: qr_orthonormalize(X + step * dX).astype(X.dtype),
            self,
            tangent,
        )

    def tangent_chart(self, fixed_sites: Array | None = None):
        r"""Horizontal Grassmann coordinates, optionally fixing local occupations.

        At a site of definite occupation, the projector $M$ onto that site
        commutes with $X X^\dagger$. Restrict the displacement to
        $(I-M) V (I-X^\dagger M X)$ before horizontal projection. This fixes
        both the empty and occupied subspaces independently of the orbital gauge.
        """
        def move(X, v):
            if fixed_sites is not None:
                mask = fixed_sites[:, None]
                occupied = X.conj().mT @ jnp.where(mask, X, 0)
                v = jnp.where(mask, 0, v) @ (jnp.eye(X.shape[-1], dtype=X.dtype) - occupied)
            return retract_orthonormal(X + project_grassmann(X, v))

        return lambda v: jax.tree.map(move, self, v)

    def riemannian_grad(self, euc_grad: "SpinSlater") -> "SpinSlater":
        r"""Grassmann horizontal Riemannian gradient $G_\sigma - X_\sigma (X_\sigma^\dagger G_\sigma)$."""
        return jax.tree.map(
            lambda X, g: project_grassmann(X, wirtinger_to_euc(X, g)).astype(X.dtype),
            self,
            euc_grad,
        )

    def tangent_inner(self, u: "SpinSlater", v: "SpinSlater") -> Array:
        r"""Real Frobenius Riemannian inner product $\mathrm{Re}\,\mathrm{tr}(u_\downarrow^\dagger v_\downarrow + u_\uparrow^\dagger v_\uparrow)$."""
        return jnp.real(jnp.sum(u.down.conj() * v.down)) + jnp.real(
            jnp.sum(u.up.conj() * v.up)
        )

    def _project(self, grad: "SpinSlater", *, real_time: bool) -> "SpinSlater":
        def descend(X, g):
            hX = 0.5 * wirtinger_to_euc(X, g)
            v = -project_grassmann(X, hX)
            return (1j * v) if real_time else v.astype(X.dtype)

        return jax.tree.map(descend, self, grad)

    def perturb(
        self, key: Array, scale: float = 0.25, *, unitary: bool = False
    ) -> "SpinSlater":
        """Return a deterministic, manifold-retracted Gaussian or Cayley unitary perturbation."""
        if unitary:
            kd, ku = jax.random.split(key)
            return SpinSlater(
                down=_rotate_frame_unitary(self.down, kd, scale),
                up=_rotate_frame_unitary(self.up, ku, scale),
            )
        return VariationalState.perturb(self, key, scale=scale)

    def imaginary_time_rhs(self, H, T=None):
        """Negative energy gradient orthogonal to the occupied columns."""
        if T is not None:
            raise TypeError("SpinSlater is a pure fixed-number manifold (T=None only).")
        state = self.evolution_state(H, real_time=False)
        return state._project(jax.grad(H.energy)(state), real_time=False)


def _complete_unitary(X: Array) -> Array:
    """Complete an `(N, n)` orthonormal column frame into a full `(N, N)` unitary matrix."""
    N, n = X.shape
    if n == 0:
        return jnp.eye(N, dtype=X.dtype)
    if n == N:
        return qr_orthonormalize(X)
    Q, R = jnp.linalg.qr(X, mode="complete")
    d = jnp.diagonal(R[:n, :n])
    mag = jnp.abs(d)
    safe_mag = jnp.where(mag > 0, mag, jnp.ones_like(mag))
    phase = jnp.where(mag > 0, d / safe_mag, jnp.ones_like(d))
    return Q.at[:, :n].set(Q[:, :n] * phase[None, :])


class CanonicalSpinSample(NamedTuple):
    r"""Independent canonical occupation sample for down and up spins (down-then-up ordering)."""

    bits_dn: Array
    bits_up: Array
    indices_dn: Array
    indices_up: Array
    log_prob: Array

    @property
    def bits(self) -> Array:
        """Concatenated occupation bitstring `(..., 2*N)` in down-then-up mode ordering."""
        return jnp.concatenate((self.bits_dn, self.bits_up), axis=-1)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class CanonicalSpinSlater(_EnergyState):
    r"""Canonical (fixed-count) spin-separated fermionic thermal reference state.

    Represents the product density operator $\rho_0 = \rho_{0,\downarrow} \otimes \rho_{0,\uparrow}$
    in down-then-up mode ordering (`NOTATION.md`), where each spin sector $\sigma \in \{\downarrow, \uparrow\}$
    carries an $N \times N$ unitary orbital frame $V_\sigma$, real mode costs $x_\sigma \in \mathbb{R}^N$,
    and fixed particle number $n_\sigma \in \{0, \dots, N\}$:

    $$
    \rho_{0,\sigma} = \frac{1}{Z_{0,\sigma}(x_\sigma)}
    \sum_{|a_\sigma| = n_\sigma} \exp\!\left(-\sum_{j \in a_\sigma} x_{\sigma, j}\right)
    |V_\sigma, a_\sigma\rangle\langle V_\sigma, a_\sigma|.
    $$

    The exact canonical occupation marginals $m_\sigma$, one-body density matrices
    $P_\sigma = V_\sigma \mathrm{diag}(m_\sigma) V_\sigma^\dagger$, and exact
    von Neumann entropy $S = S_{\mathrm{can}}(x_\downarrow, n_\downarrow) + S_{\mathrm{can}}(x_\uparrow, n_\uparrow)$
    are evaluated via shift-centered log-space DP without Gaussian covariance approximations.
    """

    V_dn: Array
    V_up: Array
    x_dn: Array
    x_up: Array
    n_dn: int = field(metadata={"static": True})
    n_up: int = field(metadata={"static": True})
    sector = "spin_fermion"
    needs_retraction = True
    _retract_ode_stages = False

    @property
    def n_sites(self) -> int:
        """Number of spatial sites $N$ per spin species."""
        return int(self.x_dn.shape[-1])

    @property
    def n_modes(self) -> int:
        """Total number of spin orbitals $2 N$ (down block followed by up block)."""
        return 2 * self.n_sites

    def is_pure(self) -> bool:
        """Return `True` iff both spin sectors are empty or completely full."""
        N = self.n_sites
        return self.n_dn in (0, N) and self.n_up in (0, N)

    def is_mixed_interior(self) -> bool:
        """Return `True` iff at least one spin sector has strictly intermediate filling."""
        return not self.is_pure()

    def occupations(self) -> tuple[Array, Array]:
        r"""Return exact canonical orbital occupations `(m_dn, m_up)` summing to `(n_dn, n_up)`."""
        return (
            canonical.canonical_marginals(self.x_dn, self.n_dn),
            canonical.canonical_marginals(self.x_up, self.n_up),
        )

    def one_body_density(self) -> tuple[Array, Array]:
        r"""Return site-basis one-body density matrices `(P_dn, P_up)` with $P_\sigma = V_\sigma \mathrm{diag}(m_\sigma) V_\sigma^\dagger$.

        Matches `SpinSlater`'s convention $P_{\sigma, ji} = \langle c_{i\sigma}^\dagger c_{j\sigma} \rangle$.
        """
        m_dn, m_up = self.occupations()
        P_dn = (self.V_dn * m_dn[..., None, :]) @ self.V_dn.conj().mT
        P_up = (self.V_up * m_up[..., None, :]) @ self.V_up.conj().mT
        return P_dn, P_up

    def entropy(self, units: Literal["nats", "bits"] = "nats") -> Array:
        r"""Exact canonical von Neumann entropy $S_{\mathrm{can}}(x_\downarrow, n_\downarrow) + S_{\mathrm{can}}(x_\uparrow, n_\uparrow)$."""
        scale = fermions.entropy_unit_scale(units)
        S = canonical.canonical_entropy(self.x_dn, self.n_dn) + canonical.canonical_entropy(
            self.x_up, self.n_up
        )
        return S if scale == 1.0 else S * jnp.asarray(scale, dtype=S.dtype)

    def free_energy(self, H, T: float | Array) -> Array:
        r"""Variational Helmholtz free energy $F = \langle H \rangle - T S$."""
        return self.expect(H) - T * self.entropy()

    def evolution_state(self, H, *, real_time: bool) -> "CanonicalSpinSlater":
        """Promote unitary orbital frames to complex dtype when `H` requires complex frames."""
        need_complex = (
            real_time
            or getattr(H, "complex_frame", False)
            or any(jnp.iscomplexobj(x) for x in jax.tree.leaves(H))
        )
        if not need_complex or (
            jnp.iscomplexobj(self.V_dn) and jnp.iscomplexobj(self.V_up)
        ):
            return self
        cdtype = jnp.result_type(self.V_dn, self.V_up, 1j)
        return CanonicalSpinSlater(
            V_dn=self.V_dn.astype(cdtype, copy=False),
            V_up=self.V_up.astype(cdtype, copy=False),
            x_dn=self.x_dn,
            x_up=self.x_up,
            n_dn=self.n_dn,
            n_up=self.n_up,
        )

    def retract(self) -> "CanonicalSpinSlater":
        """QR-orthonormalize both orbital frames and zero-center both mode-cost vectors."""
        return CanonicalSpinSlater(
            V_dn=qr_orthonormalize(self.V_dn).astype(self.V_dn.dtype),
            V_up=qr_orthonormalize(self.V_up).astype(self.V_up.dtype),
            x_dn=_center_costs(jnp.real(self.x_dn)).astype(self.x_dn.dtype),
            x_up=_center_costs(jnp.real(self.x_up)).astype(self.x_up.dtype),
            n_dn=self.n_dn,
            n_up=self.n_up,
        )

    def tangent_chart(self):
        r"""Scale the cost coordinates by the inverse square root of the diagonal Fisher metric."""
        dn = jax.lax.rsqrt(_canonical_cost_metric_weights(self.x_dn, self.n_dn))
        up = jax.lax.rsqrt(_canonical_cost_metric_weights(self.x_up, self.n_up))
        return lambda v: self.retract_step(replace(v, x_dn=dn * v.x_dn, x_up=up * v.x_up), 1.0)

    def retract_step(
        self, tangent: "CanonicalSpinSlater", step: float | Array
    ) -> "CanonicalSpinSlater":
        r"""Retract along `tangent` on the product manifold $\mathrm{U}(N)^2 \times (\mathbb{R}_0^N)^2$."""
        V_dn = qr_orthonormalize(self.V_dn + step * tangent.V_dn).astype(self.V_dn.dtype)
        V_up = qr_orthonormalize(self.V_up + step * tangent.V_up).astype(self.V_up.dtype)
        x_dn = _center_costs(
            (self.x_dn + step * jnp.real(tangent.x_dn)).astype(self.x_dn.dtype)
        )
        x_up = _center_costs(
            (self.x_up + step * jnp.real(tangent.x_up)).astype(self.x_up.dtype)
        )
        return CanonicalSpinSlater(
            V_dn=V_dn,
            V_up=V_up,
            x_dn=x_dn,
            x_up=x_up,
            n_dn=self.n_dn,
            n_up=self.n_up,
        )

    def riemannian_grad(
        self, euc_grad: "CanonicalSpinSlater"
    ) -> "CanonicalSpinSlater":
        r"""Product-manifold Riemannian gradient on $\mathrm{U}(N)^2 \times (\mathbb{R}_0^N)^2$ (diagonal Fisher metric on costs)."""
        g_Vdn = _project_unitary(self.V_dn, wirtinger_to_euc(self.V_dn, euc_grad.V_dn))
        g_Vup = _project_unitary(self.V_up, wirtinger_to_euc(self.V_up, euc_grad.V_up))
        g_xdn = _canonical_cost_rgrad(self.x_dn, self.n_dn, euc_grad.x_dn)
        g_xup = _canonical_cost_rgrad(self.x_up, self.n_up, euc_grad.x_up)
        return CanonicalSpinSlater(
            V_dn=g_Vdn,
            V_up=g_Vup,
            x_dn=g_xdn,
            x_up=g_xup,
            n_dn=self.n_dn,
            n_up=self.n_up,
        )

    def tangent_inner(
        self, u: "CanonicalSpinSlater", v: "CanonicalSpinSlater"
    ) -> Array:
        r"""Product-manifold Riemannian inner product on $T(\mathrm{U}(N)^2 \times (\mathbb{R}_0^N)^2)$."""
        w_dn = _canonical_cost_metric_weights(self.x_dn, self.n_dn)
        w_up = _canonical_cost_metric_weights(self.x_up, self.n_up)
        return (
            jnp.real(jnp.sum(u.V_dn.conj() * v.V_dn))
            + jnp.real(jnp.sum(u.V_up.conj() * v.V_up))
            + jnp.real(jnp.sum(w_dn * u.x_dn.conj() * v.x_dn))
            + jnp.real(jnp.sum(w_up * u.x_up.conj() * v.x_up))
        )

    def project_tangent(
        self, euc_grad: "CanonicalSpinSlater", *, real_time: bool = False
    ) -> "CanonicalSpinSlater":
        r"""Project JAX gradient onto imaginary-time descent tangent on $\mathrm{U}(N)^2 \times (\mathbb{R}_0^N)^2$."""
        if real_time:
            raise NotImplementedError(
                "CanonicalSpinSlater does not implement real-time tangent projection."
            )
        g_r = self.riemannian_grad(euc_grad)
        return CanonicalSpinSlater(
            V_dn=-g_r.V_dn,
            V_up=-g_r.V_up,
            x_dn=-g_r.x_dn,
            x_up=-g_r.x_up,
            n_dn=self.n_dn,
            n_up=self.n_up,
        )

    def perturb(
        self, key: Array, scale: float = 0.25, *, unitary: bool = False
    ) -> "CanonicalSpinSlater":
        """Return a deterministic, manifold-retracted perturbation of `(V_dn, V_up, x_dn, x_up)`."""
        kv_dn, kv_up, kx_dn, kx_up = jax.random.split(key, 4)
        if unitary:
            V_dn = _rotate_frame_unitary(self.V_dn, kv_dn, scale)
            V_up = _rotate_frame_unitary(self.V_up, kv_up, scale)
        else:
            V_dn = qr_orthonormalize(
                self.V_dn + gaussian_noise_like(self.V_dn, kv_dn, scale)
            ).astype(self.V_dn.dtype)
            V_up = qr_orthonormalize(
                self.V_up + gaussian_noise_like(self.V_up, kv_up, scale)
            ).astype(self.V_up.dtype)
        x_dn = _center_costs(self.x_dn + gaussian_noise_like(self.x_dn, kx_dn, scale))
        x_up = _center_costs(self.x_up + gaussian_noise_like(self.x_up, kx_up, scale))
        return CanonicalSpinSlater(
            V_dn=V_dn,
            V_up=V_up,
            x_dn=x_dn,
            x_up=x_up,
            n_dn=self.n_dn,
            n_up=self.n_up,
        )

    def sample_labels(
        self, key: Array, n_samples: int | None = None
    ) -> CanonicalSpinSample:
        r"""Draw exact independent canonical occupation configurations for down and up spins."""
        k_dn, k_up = jax.random.split(key)
        s_dn = canonical.canonical_sample(k_dn, self.x_dn, self.n_dn, n_samples=n_samples)
        s_up = canonical.canonical_sample(k_up, self.x_up, self.n_up, n_samples=n_samples)
        return CanonicalSpinSample(
            bits_dn=s_dn.bits,
            bits_up=s_up.bits,
            indices_dn=s_dn.sorted_indices,
            indices_up=s_up.sorted_indices,
            log_prob=s_dn.log_prob + s_up.log_prob,
        )

    @classmethod
    def from_spin_slater(
        cls, slater: SpinSlater, *, gap: float = 40.0
    ) -> "CanonicalSpinSlater":
        r"""Embed a pure `SpinSlater` into `CanonicalSpinSlater` by completing its orbital frames.

        Occupied orbitals receive lower mode cost than virtual orbitals by `gap`,
        so for `gap = 40` the one-body density matrices match $X_\sigma X_\sigma^\dagger$
        to machine precision while staying finite for AD.
        """
        N, n_dn = slater.down.shape
        N_up, n_up = slater.up.shape
        if N != N_up:
            raise ValueError(
                f"SpinSlater down/up site counts mismatch: {N} vs {N_up}."
            )
        V_dn = _complete_unitary(slater.down)
        V_up = _complete_unitary(slater.up)
        rdtype = jnp.result_type(slater.down.real.dtype, slater.up.real.dtype)

        def _costs(n: int) -> Array:
            if n == 0 or n == N:
                return jnp.zeros((N,), dtype=rdtype)
            raw = jnp.where(
                jnp.arange(N) < n,
                jnp.asarray(-0.5 * gap, dtype=rdtype),
                jnp.asarray(0.5 * gap, dtype=rdtype),
            )
            return raw - jnp.mean(raw)

        return cls(
            V_dn=V_dn,
            V_up=V_up,
            x_dn=_costs(n_dn),
            x_up=_costs(n_up),
            n_dn=int(n_dn),
            n_up=int(n_up),
        )

    @classmethod
    def thermal_fermi_sea(
        cls,
        h_mat: Array,
        n_dn: int,
        n_up: int,
        beta: float | Array,
    ) -> "CanonicalSpinSlater":
        r"""Canonical thermal Fermi sea for a spin-independent one-body Hermitian matrix `h_mat`.

        Diagonalizes $h = V \mathrm{diag}(\varepsilon) V^\dagger$ and sets
        centered mode costs $x_\downarrow = x_\uparrow = \beta \varepsilon - \overline{\beta \varepsilon}$.
        """
        h = jnp.asarray(h_mat)
        if h.ndim != 2 or h.shape[0] != h.shape[1]:
            raise ValueError(f"Expected square 2D h_mat, got shape {h.shape}.")
        N = h.shape[0]
        nd = canonical._validate_count(n_dn, N, name="n_dn")
        nu = canonical._validate_count(n_up, N, name="n_up")
        h_sym = 0.5 * (h + h.conj().mT)
        eps, V = jnp.linalg.eigh(h_sym)
        x = beta * eps
        if N > 0:
            x = x - jnp.mean(x)
        return cls(V_dn=V, V_up=V, x_dn=x, x_up=x, n_dn=nd, n_up=nu)

    @classmethod
    def atomic_mott(
        cls,
        n_sites: int,
        n_dn: int,
        n_up: int,
        beta_U: float | Array,
        *,
        dtype=None,
    ) -> "CanonicalSpinSlater":
        r"""Atomic-limit Mott reference paired with `SpinControlledRotation(mode='conditional_permutation')`.

        Sets site-localized frames $V_\downarrow = V_\uparrow = I_L$, uniform
        down-spin mode costs $x_\downarrow = 0$, and zero-centered up-spin mode
        costs assigning penalty $\beta U$ to slots $0, \dots, n_\downarrow - 1$
        (mapped onto occupied down sites by the conditional permutation) and $0$
        to slots $n_\downarrow, \dots, L - 1$.
        """
        L = canonical._to_index(n_sites, "n_sites")
        if L < 0:
            raise ValueError(f"n_sites must be non-negative, got {L}.")
        nd = canonical._validate_count(n_dn, L, name="n_dn")
        nu = canonical._validate_count(n_up, L, name="n_up")
        bU = jnp.asarray(beta_U)
        if jnp.iscomplexobj(bU) or bU.ndim != 0:
            raise ValueError(
                f"Expected scalar real beta_U, got shape {bU.shape} and dtype {bU.dtype}."
            )
        if dtype is not None:
            dt = jnp.dtype(dtype)
            rdt = jnp.zeros((), dtype=dt).real.dtype
        else:
            rdt = jnp.result_type(bU.real.dtype, jnp.asarray(0.0).dtype)
            dt = rdt
        bU = bU.astype(rdt)
        eye = jnp.eye(L, dtype=dt)
        x_dn = jnp.zeros((L,), dtype=rdt)
        x_up = _center_costs(jnp.where(jnp.arange(L) < nd, bU, jnp.asarray(0.0, dtype=rdt)))
        return cls(V_dn=eye, V_up=eye, x_dn=x_dn, x_up=x_up, n_dn=nd, n_up=nu)
