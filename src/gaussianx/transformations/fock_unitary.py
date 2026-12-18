r"""Spin-controlled and spin-symmetric Fock-basis unitary orbital rotations.

Provides:
- `SpinControlledRotation`: directed spin-$\downarrow$-controlled unitary on spin-$\uparrow$:
  $$
  U = \sum_{d \in \{0, 1\}^L} e^{i \chi(d)}\, |d\rangle\langle d|_\downarrow
      \otimes \mathcal{D}\!\bigl(R_\uparrow(d)\bigr),
  \qquad R_\uparrow(d) \in U(L).
  $$
- `SpinSymmetricControlLayer`: disjoint occupation-controlled spin-symmetric
  unitary on strictly disjoint control/target blocks $A \cap B = \emptyset$:
  $$
  U_{\mathrm{sym}} = \sum_{d_A, u_A \in \{0, 1\}^{|A|}} e^{i \chi(d_A, u_A)}\,
      P_{d_A}^\downarrow P_{u_A}^\uparrow\,
      \mathcal{D}^\downarrow\!\bigl(R_\downarrow(d_A, u_A)\bigr)\,
      \mathcal{D}^\uparrow\!\bigl(R_\uparrow(d_A, u_A)\bigr),
  $$
  acting as $I$ outside $B$ and unitarily inside $B$. In the default `'charge'`
  mode ($R_\downarrow = R_\uparrow = R_B(d_A + u_A)$), $U_{\mathrm{sym}}$ commutes
  with all $SU(2)$ total-spin generators $\mathbf{S}$ identically, recovers
  strictly positive same-spin density covariance on spin-singlet states, and
  preserves particle numbers $(N_\downarrow, N_\uparrow)$ and reference von Neumann
  entropy $S(U \rho_0 U^\dagger) = S(\rho_0)$ identically.
"""

from dataclasses import dataclass, field
import math
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.scipy.linalg import expm

from ..gaussian import canonical, fock_slater, pfaffian
from .base import Unitary


class JointFockSample(NamedTuple):
    r"""Uncorrelated exact Born sample from $U \rho_0 U^\dagger$ (down-then-up ordering)."""

    s_dn_idx: Array
    s_up_idx: Array
    bits_dn: Array
    bits_up: Array
    a_dn_idx: Array | None
    a_up_idx: Array | None
    log_prob: Array


class FastPathCertificate(NamedTuple):
    r"""Explicit structural assumptions justifying pre-layer and Fock fast paths.

    Documents disjoint control/target supports, generator ranks, exact symmetry
    invariants, and explicitly flags `post_layer_is_single_determinant = False`
    so downstream evaluators never assume post-layer Wick factorization.
    """

    control_sites: tuple[int, ...]
    target_sites: tuple[int, ...]
    spectator_sites: tuple[int, ...]
    disjoint_supports: bool
    control_mode: str
    n_sites: int
    n_control: int
    n_target: int
    generator_rank: int
    control_coupling_rank: int
    is_unitary: bool
    preserves_entropy: bool
    preserves_particle_numbers: bool
    preserves_spin_exchange: bool
    preserves_su2_spin: bool
    post_layer_is_single_determinant: bool
    supports_exact_prelayer_pullback: bool
    supports_exact_joint_sampling: bool


def _classify_ref(ref) -> Literal["slater", "canonical"]:
    """Identify `SpinSlater` vs `CanonicalSpinSlater` without creating a top-level import cycle."""
    from ..vqs.slater import CanonicalSpinSlater, SpinSlater

    if isinstance(ref, CanonicalSpinSlater):
        return "canonical"
    if isinstance(ref, SpinSlater):
        return "slater"
    raise TypeError(
        f"Expected a SpinSlater or CanonicalSpinSlater reference, got {type(ref).__name__}."
    )


def _scaled_canonical_matrix(V: Array, x: Array, n_occ: int) -> Array:
    r"""Normalized one-body weight matrix $\tilde{A} = V \mathrm{diag}(e^{-(x + \ln Z_0 / n)}) V^\dagger$ with $Z_0(\tilde{A}) = 1$."""
    log_Z = canonical.canonical_log_partition(x, n_occ)
    shift = log_Z / jnp.asarray(n_occ, dtype=x.dtype)
    w = jnp.exp(-(x + shift))
    return (V * w[..., None, :]) @ V.conj().mT


def _gather_submatrix_2d(A: Array, row_idx: Array, col_idx: Array) -> Array:
    """Gather `(..., n, n)` principal/off-diagonal submatrices `A[..., row_idx, col_idx]`."""
    L = A.shape[-1]
    n = row_idx.shape[-1]
    batch = jnp.broadcast_shapes(A.shape[:-2], row_idx.shape[:-1], col_idx.shape[:-1])
    if not batch:
        return A[row_idx[:, None], col_idx[None, :]]
    A_b = jnp.broadcast_to(A, batch + (L, L))
    r_b = jnp.broadcast_to(row_idx, batch + (n,))
    c_b = jnp.broadcast_to(col_idx, batch + (n,))
    rows = jnp.take_along_axis(A_b, r_b[..., :, None], axis=-2)
    return jnp.take_along_axis(rows, c_b[..., None, :], axis=-1)


def _gather_columns(V: Array, col_idx: Array) -> Array:
    """Gather `(..., L, n)` columns `V[:, col_idx]` supporting batched `col_idx`."""
    idx = jnp.asarray(col_idx, dtype=jnp.int32)
    if idx.ndim == 1:
        return V[:, idx]
    return jnp.moveaxis(V[:, idx], 0, -2)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SpinControlledRotation(Unitary):
    r"""Fock-space unitary rotating spin-$\uparrow$ orbitals conditioned on the spin-$\downarrow$ occupation $d$.

    In `'linear'` mode, the anti-Hermitian generator is

    $$
    A(d) = \tfrac{1}{2}\bigl(B(d) - B(d)^\dagger\bigr),
    \qquad B(d) = B_0 + \sum_{k=0}^{L-1} d_k B_k,
    \qquad R_\uparrow(d) = \exp\!\bigl(A(d)\bigr) \in U(L),
    $$

    with optional real scalar control phase $\chi(d) = \chi_0 + \chi_1 \cdot d$.
    In `'conditional_permutation'` mode, $R_\uparrow(d)$ is the exact permutation
    matrix mapping up-orbital slots $0, \dots, n_\downarrow - 1$ bijectively onto
    the occupied down sites of $d$ (in ascending order) and the remaining slots
    onto the empty down sites.
    """

    B_k: Array | None = None
    B_0: Array | None = None
    chi_1: Array | None = None
    chi_0: Array | None = None
    mode: str = field(default="linear", metadata={"static": True})
    n_sites_static: int | None = field(default=None, metadata={"static": True})

    def __post_init__(self):
        if self.mode not in ("linear", "conditional_permutation"):
            raise ValueError(
                f"Unknown SpinControlledRotation mode {self.mode!r}; "
                "expected 'linear' or 'conditional_permutation'."
            )
        if self.n_sites_static is not None:
            Ls = fock_slater._to_index(self.n_sites_static, "n_sites_static")
            if Ls < 0:
                raise ValueError(f"n_sites_static must be non-negative, got {Ls}.")

    @property
    def n_sites(self) -> int:
        """Number of spatial sites $L$."""
        if self.B_k is not None:
            return int(self.B_k.shape[-3])
        if self.B_0 is not None:
            return int(self.B_0.shape[-1])
        if self.chi_1 is not None:
            return int(self.chi_1.shape[-1])
        if self.n_sites_static is not None:
            return int(self.n_sites_static)
        raise ValueError("Cannot infer n_sites from an unconfigured SpinControlledRotation.")

    @property
    def has_phase(self) -> bool:
        """Whether a scalar control phase $\\chi(d)$ is active."""
        return self.chi_0 is not None or self.chi_1 is not None

    @classmethod
    def zero(
        cls,
        n_sites: int,
        *,
        include_phase: bool = False,
        dtype=None,
    ) -> "SpinControlledRotation":
        r"""Identity rotation $R_\uparrow(d) = I_L$ with trainable zero generators."""
        L = fock_slater._to_index(n_sites, "n_sites")
        if L < 0:
            raise ValueError(f"n_sites must be non-negative, got {L}.")
        dt = jnp.asarray(0.0).dtype if dtype is None else jnp.dtype(dtype)
        rdt = jnp.zeros((), dtype=dt).real.dtype
        B_k = jnp.zeros((L, L, L), dtype=dt)
        B_0 = jnp.zeros((L, L), dtype=dt)
        chi_1 = jnp.zeros((L,), dtype=rdt) if include_phase else None
        chi_0 = jnp.zeros((), dtype=rdt) if include_phase else None
        return cls(B_k=B_k, B_0=B_0, chi_1=chi_1, chi_0=chi_0, mode="linear")

    @classmethod
    def dimer(
        cls,
        alpha: float | Array,
        phase: float | Array = 0.0,
    ) -> "SpinControlledRotation":
        r"""Exact 2-site Hubbard dimer spin-controlled rotation.

        Uses the anti-Hermitian generator $A(d) = (d_0 - d_1)(\alpha - \pi/4) J$
        with $J = \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}$ and optional
        control phase $\chi(d) = \text{phase} \cdot d_1$. Acting on the bonding
        reference $|+\rangle_\downarrow \otimes |+\rangle_\uparrow$, it produces

        $$
        U |+, +\rangle = \cos\alpha\,\frac{|0,0\rangle + |1,1\rangle}{\sqrt{2}}
                       + \sin\alpha\,\frac{|0,1\rangle + |1,0\rangle}{\sqrt{2}}
        $$

        (when `phase = 0`), with doublon density $\cos^2\alpha$ and exact ground
        state $E_0 = (U - \sqrt{U^2 + 16 t^2})/2$ at $\alpha^* = \frac{1}{2}\mathrm{atan2}(4t, -U)$.
        """
        a = jnp.asarray(alpha)
        if not jnp.issubdtype(a.dtype, jnp.floating):
            a = a.astype(jnp.asarray(0.0).dtype)
        theta = a - jnp.asarray(0.25 * math.pi, dtype=a.dtype)
        J = jnp.array([[0.0, -1.0], [1.0, 0.0]], dtype=a.dtype)
        B_k = jnp.stack((theta * J, -theta * J), axis=0)
        B_0 = jnp.zeros((2, 2), dtype=a.dtype)
        if isinstance(phase, (int, float)) and phase == 0.0:
            chi_1 = None
            chi_0 = None
        else:
            ph = jnp.asarray(phase, dtype=a.dtype)
            chi_1 = jnp.stack((jnp.zeros_like(ph), ph), axis=0)
            chi_0 = jnp.zeros_like(ph)
        return cls(B_k=B_k, B_0=B_0, chi_1=chi_1, chi_0=chi_0, mode="linear")

    @classmethod
    def conditional_permutation(cls, n_sites: int) -> "SpinControlledRotation":
        r"""Atomic-limit conditional permutation placing up-orbital slots `0..n_dn-1` onto occupied down sites."""
        L = fock_slater._to_index(n_sites, "n_sites")
        if L < 0:
            raise ValueError(f"n_sites must be non-negative, got {L}.")
        return cls(mode="conditional_permutation", n_sites_static=L)

    def phase(self, d_bits: Array) -> Array:
        r"""Evaluate real scalar control phase $\chi(d) = \chi_0 + \chi_1 \cdot d$."""
        d = jnp.asarray(d_bits)
        if d.ndim < 1:
            raise ValueError(f"Expected d_bits with shape (..., L), got {d.shape}.")
        batch = d.shape[:-1]
        if not self.has_phase:
            return jnp.zeros(batch, dtype=jnp.asarray(0.0).dtype)
        dt = jnp.result_type(
            *(x for x in (self.chi_0, self.chi_1) if x is not None),
            jnp.asarray(0.0).dtype,
        )
        out = jnp.zeros(batch, dtype=dt)
        if self.chi_0 is not None:
            if jnp.iscomplexobj(self.chi_0):
                raise TypeError("Control phase offset chi_0 must be real.")
            out = out + self.chi_0.astype(dt)
        if self.chi_1 is not None:
            if jnp.iscomplexobj(self.chi_1):
                raise TypeError("Control phase coefficients chi_1 must be real.")
            if self.chi_1.ndim < 1 or self.chi_1.shape[-1] != d.shape[-1]:
                raise ValueError(
                    f"chi_1 trailing axis must match L={d.shape[-1]}, got {self.chi_1.shape}."
                )
            out = out + jnp.einsum("...k,k->...", d.astype(dt), self.chi_1.astype(dt))
        return out

    def rotation_matrix(self, d_bits: Array) -> Array:
        r"""Return the unitary $(..., L, L)$ orbital rotation $R_\uparrow(d) \in U(L)$."""
        d = jnp.asarray(d_bits)
        if d.ndim < 1:
            raise ValueError(f"Expected d_bits with shape (..., L), got {d.shape}.")
        L = d.shape[-1]
        batch = d.shape[:-1]

        if self.mode == "conditional_permutation":
            rdtype = jnp.asarray(0.0).dtype
            if L == 0:
                return jnp.zeros(batch + (0, 0), dtype=rdtype)
            eye = jnp.eye(L, dtype=rdtype)
            d_int = d.astype(jnp.int32)
            idx_L = jnp.arange(L, dtype=jnp.int32)

            def _perm_one(bits: Array) -> Array:
                key = (jnp.int32(1) - bits) * jnp.int32(L) + idx_L
                pi = jnp.argsort(key)
                return eye[pi].T

            if not batch:
                return _perm_one(d_int)
            flat = d_int.reshape((-1, L))
            return jax.vmap(_perm_one)(flat).reshape(batch + (L, L))

        # Linear mode: R_up(d) = exp(0.5 * (B(d) - B(d)^dagger)).
        if self.B_k is None and self.B_0 is None:
            rdtype = jnp.asarray(0.0).dtype
            return jnp.broadcast_to(jnp.eye(L, dtype=rdtype), batch + (L, L))
        return expm(self.generator(d))

    def generator(self, d_bits: Array) -> Array:
        r"""Return the anti-Hermitian $(..., L, L)$ generator $A(d)$ with $R_\uparrow(d) = \exp(A(d))$.

        Defined in `'linear'` mode only; a `'conditional_permutation'` rotation
        has no smooth generator.
        """
        if self.mode != "linear":
            raise ValueError(
                f"generator() requires mode='linear', got mode={self.mode!r}."
            )
        d = jnp.asarray(d_bits)
        if d.ndim < 1:
            raise ValueError(f"Expected d_bits with shape (..., L), got {d.shape}.")
        L = d.shape[-1]
        batch = d.shape[:-1]
        arrays = [x for x in (self.B_k, self.B_0) if x is not None]
        dt = jnp.result_type(*arrays, jnp.asarray(0.0).dtype)
        B = jnp.zeros(batch + (L, L), dtype=dt)
        if self.B_k is not None:
            if self.B_k.ndim < 3 or self.B_k.shape[-3:] != (L, L, L):
                raise ValueError(f"B_k must have trailing shape ({L}, {L}, {L}), got {self.B_k.shape}.")
            B = B + jnp.einsum("...k,kij->...ij", d.astype(dt), self.B_k.astype(dt))
        if self.B_0 is not None:
            if self.B_0.ndim < 2 or self.B_0.shape[-2:] != (L, L):
                raise ValueError(f"B_0 must have trailing shape ({L}, {L}), got {self.B_0.shape}.")
            B = B + self.B_0.astype(dt)
        return 0.5 * (B - B.conj().mT)

    def rotated_up_frame(self, ref_up_frame: Array, d_bits: Array) -> Array:
        r"""Apply $R_\uparrow(d)$ to an up-spin orbital frame `(..., L, K)`."""
        R = self.rotation_matrix(d_bits)
        W = jnp.asarray(ref_up_frame)
        return jnp.matmul(R, W)

    def amplitude(
        self,
        ref,
        s_dn_idx: Array,
        s_up_idx: Array,
        a_dn_idx: Array | None = None,
        a_up_idx: Array | None = None,
    ) -> Array:
        r"""Exact signed Fock amplitude $\langle s_\downarrow, s_\uparrow | U | a_\downarrow, a_\uparrow \rangle$.

        Supports both pure `SpinSlater` (with `a_dn_idx = a_up_idx = None`) and
        thermal `CanonicalSpinSlater` (conditioned on eigenlabels `a_dn_idx`, `a_up_idx`).
        """
        kind = _classify_ref(ref)
        if kind == "slater":
            W_dn = ref.down
            W_up = ref.up
            L = int(W_dn.shape[0])
        else:
            if a_dn_idx is None or a_up_idx is None:
                raise ValueError(
                    "CanonicalSpinSlater amplitude requires eigenlabels a_dn_idx and a_up_idx."
                )
            L = ref.n_sites
            W_dn = _gather_columns(ref.V_dn, a_dn_idx)
            W_up = _gather_columns(ref.V_up, a_up_idx)

        d_bits = fock_slater.indices_to_bits(s_dn_idx, L)
        W_up_rot = self.rotated_up_frame(W_up, d_bits)
        amp_dn = fock_slater.slater_fock_amplitude(W_dn, s_dn_idx)
        amp_up = fock_slater.slater_fock_amplitude(W_up_rot, s_up_idx)
        amp = amp_dn * amp_up
        if self.has_phase:
            amp = jnp.exp(1j * self.phase(d_bits)) * amp
        return amp

    def collapsed_density_element(
        self,
        ref,
        s_dn_idx: Array,
        s_up_idx: Array,
        t_dn_idx: Array,
        t_up_idx: Array,
    ) -> Array:
        r"""Exact Cauchy–Binet eigenlabel-summed matrix element $\langle s | U \rho_0 U^\dagger | t \rangle$.

        For `SpinSlater` this equals $\psi(s)\,\psi(t)^*$. For `CanonicalSpinSlater`
        it analytically sums over all $\binom{L}{n_\downarrow}\binom{L}{n_\uparrow}$
        eigenlabels in $O(L^3 + n^3)$:

        $$
        \langle s | U \rho_0 U^\dagger | t \rangle
        = e^{i(\chi(d_s) - \chi(d_t))}
          \det\!\bigl(\tilde{A}_\downarrow[s_\downarrow, t_\downarrow]\bigr)\,
          \det\!\Bigl(\bigl(R_\uparrow(d_s)\tilde{A}_\uparrow R_\uparrow(d_t)^\dagger\bigr)[s_\uparrow, t_\uparrow]\Bigr).
        $$
        """
        kind = _classify_ref(ref)
        if kind == "slater":
            psi_s = self.amplitude(ref, s_dn_idx, s_up_idx)
            psi_t = self.amplitude(ref, t_dn_idx, t_up_idx)
            return psi_s * jnp.conj(psi_t)

        L = ref.n_sites
        s_dn = jnp.asarray(s_dn_idx, dtype=jnp.int32)
        s_up = jnp.asarray(s_up_idx, dtype=jnp.int32)
        t_dn = jnp.asarray(t_dn_idx, dtype=jnp.int32)
        t_up = jnp.asarray(t_up_idx, dtype=jnp.int32)

        d_s = fock_slater.indices_to_bits(s_dn, L)
        d_t = fock_slater.indices_to_bits(t_dn, L)
        R_s = self.rotation_matrix(d_s)
        R_t = self.rotation_matrix(d_t)

        batch = jnp.broadcast_shapes(
            s_dn.shape[:-1], s_up.shape[:-1], t_dn.shape[:-1], t_up.shape[:-1]
        )
        base_dt = jnp.result_type(ref.V_dn, ref.V_up, R_s, R_t)

        if ref.n_dn == 0:
            rho_dn = jnp.ones(batch, dtype=base_dt)
        else:
            A_dn = _scaled_canonical_matrix(ref.V_dn, ref.x_dn, ref.n_dn)
            rho_dn = pfaffian.det_smooth(_gather_submatrix_2d(A_dn, s_dn, t_dn))

        if ref.n_up == 0:
            rho_up = jnp.ones(batch, dtype=base_dt)
        else:
            A_up = _scaled_canonical_matrix(ref.V_up, ref.x_up, ref.n_up)
            A_up_rot = R_s @ A_up @ R_t.conj().mT
            rho_up = pfaffian.det_smooth(_gather_submatrix_2d(A_up_rot, s_up, t_up))

        val = rho_dn * rho_up
        if self.has_phase:
            val = jnp.exp(1j * (self.phase(d_s) - self.phase(d_t))) * val
        return val

    def down_hop_trace_factor(
        self,
        ref,
        d_bra_bits: Array,
        d_ket_bits: Array,
    ) -> Array:
        r"""Exact spin-$\uparrow$ trace overlap factor $\mathrm{Tr}_\uparrow[\rho_{0\uparrow}\,\mathcal{D}(R_\uparrow(d_{\text{bra}})^\dagger R_\uparrow(d_{\text{ket}}))]$.

        Uses $\det_{\mathrm{smooth}}(W_\uparrow^\dagger M W_\uparrow)$ for pure
        `SpinSlater` and `canonical.exterior_trace_fourier` on the normalized
        one-body weight matrix $\tilde{A}_\uparrow M$ for `CanonicalSpinSlater`.
        """
        kind = _classify_ref(ref)
        R_bra = self.rotation_matrix(d_bra_bits)
        R_ket = self.rotation_matrix(d_ket_bits)
        M = R_bra.conj().mT @ R_ket
        batch = M.shape[:-2]

        if kind == "slater":
            W_up = ref.up
            n_up = int(W_up.shape[-1])
            dt = jnp.result_type(M, W_up)
            if n_up == 0:
                return jnp.ones(batch, dtype=dt)
            ov = W_up.conj().mT @ M @ W_up
            return pfaffian.det_smooth(ov)

        L = ref.n_sites
        n_up = ref.n_up
        dt = jnp.result_type(M, ref.V_up)
        if n_up == 0:
            return jnp.ones(batch, dtype=dt)
        if n_up == L:
            return pfaffian.det_smooth(M).astype(dt)
        A_up = _scaled_canonical_matrix(ref.V_up, ref.x_up, n_up)
        return canonical.exterior_trace_fourier(A_up @ M, n_up)

    def sample_joint(
        self,
        key: Array,
        ref,
        n_samples: int | None = None,
    ) -> JointFockSample:
        r"""Exact uncorrelated Born sampler: eigenlabels $\to$ down Fock $d$ $\to$ conditional rotated up Fock $u \mid d$.

        Returns `JointFockSample(s_dn_idx, s_up_idx, bits_dn, bits_up, a_dn_idx, a_up_idx, log_prob)`
        with exact joint log-probability $\ln p_0(a) + \ln |\langle s_\downarrow, s_\uparrow | U | a \rangle|^2$.
        """
        kind = _classify_ref(ref)
        if n_samples is not None:
            ns = fock_slater._to_index(n_samples, "n_samples")
            if ns < 0:
                raise ValueError(f"n_samples must be non-negative, got {ns}.")
        else:
            ns = None

        if kind == "slater":
            L = int(ref.down.shape[0])

            def _draw_slater(draw_key: Array) -> JointFockSample:
                k_dn, k_up = jax.random.split(draw_key)
                s_dn = fock_slater.sample_slater_fock(k_dn, ref.down)
                bits_dn = fock_slater.indices_to_bits(s_dn.sorted_indices, L)
                W_up_rot = self.rotated_up_frame(ref.up, bits_dn)
                s_up = fock_slater.sample_slater_fock(k_up, W_up_rot)
                bits_up = fock_slater.indices_to_bits(s_up.sorted_indices, L)
                return JointFockSample(
                    s_dn_idx=s_dn.sorted_indices,
                    s_up_idx=s_up.sorted_indices,
                    bits_dn=bits_dn,
                    bits_up=bits_up,
                    a_dn_idx=None,
                    a_up_idx=None,
                    log_prob=s_dn.log_prob + s_up.log_prob,
                )

            if ns is None:
                return _draw_slater(key)
            return jax.vmap(_draw_slater)(jax.random.split(key, ns))

        # CanonicalSpinSlater: draw eigenlabels first (using precomputed DP once), then Fock draws.
        L = ref.n_sites
        k_lbl, k_fock = jax.random.split(key)
        lbl = ref.sample_labels(k_lbl, n_samples=ns)

        def _draw_fock_given_labels(draw_key: Array, a_dn: Array, a_up: Array, lp_lbl: Array) -> JointFockSample:
            k_dn, k_up = jax.random.split(draw_key)
            W_dn = ref.V_dn[:, a_dn]
            W_up = ref.V_up[:, a_up]
            s_dn = fock_slater.sample_slater_fock(k_dn, W_dn)
            bits_dn = fock_slater.indices_to_bits(s_dn.sorted_indices, L)
            W_up_rot = self.rotated_up_frame(W_up, bits_dn)
            s_up = fock_slater.sample_slater_fock(k_up, W_up_rot)
            bits_up = fock_slater.indices_to_bits(s_up.sorted_indices, L)
            return JointFockSample(
                s_dn_idx=s_dn.sorted_indices,
                s_up_idx=s_up.sorted_indices,
                bits_dn=bits_dn,
                bits_up=bits_up,
                a_dn_idx=a_dn,
                a_up_idx=a_up,
                log_prob=lp_lbl + s_dn.log_prob + s_up.log_prob,
            )

        if ns is None:
            return _draw_fock_given_labels(k_fock, lbl.indices_dn, lbl.indices_up, lbl.log_prob)
        fock_keys = jax.random.split(k_fock, ns)
        return jax.vmap(_draw_fock_given_labels)(
            fock_keys, lbl.indices_dn, lbl.indices_up, lbl.log_prob
        )


def _condition_slater_frame_on_sites(
    key: Array,
    W: Array,
    sites: tuple[int, ...],
) -> tuple[Array, Array, Array]:
    r"""Sequentially sample and condition an orthonormal Slater frame `W` `(L, n)` on `sites`.

    Uses exact fixed-shape complex Householder reflections so the conditioned
    frame `W_cond` remains `(L, n)` orthonormal: occupied sites in `sites` span
    unit basis vectors $e_k$, empty sites in `sites` have identically zero rows,
    and the remaining columns span the exact conditional Slater determinant on
    the complement of `sites`.
    """
    W_arr = jnp.asarray(W)
    if not (
        jnp.issubdtype(W_arr.dtype, jnp.floating)
        or jnp.issubdtype(W_arr.dtype, jnp.complexfloating)
    ):
        W_arr = W_arr.astype(jnp.asarray(0.0).dtype)
    L, n = W_arr.shape
    rdtype = W_arr.real.dtype
    zero = jnp.asarray(0.0, dtype=rdtype)
    n_ctrl = len(sites)

    if n_ctrl == 0:
        return jnp.empty((0,), dtype=jnp.int32), W_arr, zero
    if n == 0:
        return jnp.zeros((n_ctrl,), dtype=jnp.int32), W_arr, zero
    if n == L:
        return jnp.ones((n_ctrl,), dtype=jnp.int32), jnp.eye(L, dtype=W_arr.dtype), zero

    is_cplx = jnp.iscomplexobj(W_arr)
    one = jnp.asarray(1.0, dtype=rdtype)
    two = jnp.asarray(2.0, dtype=rdtype)
    zero_w = jnp.asarray(0.0, dtype=W_arr.dtype)
    one_w = jnp.asarray(1.0, dtype=W_arr.dtype)
    tiny = jnp.asarray(jnp.finfo(rdtype).tiny, dtype=rdtype)
    eps_zero = jnp.asarray(1e-24 if rdtype == jnp.float64 else 1e-12, dtype=rdtype)

    site_arr = jnp.asarray(sites, dtype=jnp.int32)
    step_keys = jax.random.split(key, n_ctrl)

    def scan_step(carry, inputs):
        Q, log_p = carry
        k, subkey = inputs

        row = Q[k, :]
        if is_cplx:
            p_raw = jnp.sum(row.real * row.real + row.imag * row.imag)
            v = row.conj()
        else:
            p_raw = jnp.sum(row * row)
            v = row
        p_clip = jnp.clip(p_raw, zero, one)

        forced_zero = p_clip <= eps_zero
        forced_one = (one - p_clip) <= eps_zero
        u = jax.random.uniform(subkey, dtype=rdtype)
        take = jnp.where(forced_zero, False, jnp.where(forced_one, True, u < p_clip))

        # Complex Householder H = I - 2 w w^dag / ||w||^2 mapping v -> -alpha * r * e_0.
        r = jnp.sqrt(jnp.maximum(p_clip, tiny))
        v0 = v[0]
        abs_v0 = jnp.abs(v0)
        alpha = jnp.where(
            abs_v0 > tiny,
            v0 / jnp.where(abs_v0 > tiny, abs_v0, one),
            one_w,
        )
        w = v.at[0].add(alpha * r)
        if is_cplx:
            w_sq = jnp.sum(w.real * w.real + w.imag * w.imag)
            w_dag = w.conj()
        else:
            w_sq = jnp.sum(w * w)
            w_dag = w
        safe_w_sq = jnp.where(w_sq > tiny, w_sq, one)
        Qw = Q @ w
        Q_rot = Q - (two / safe_w_sq) * Qw[:, None] * w_dag[None, :]
        Q_rot = jnp.where(forced_zero, Q, Q_rot)

        # Occupied branch: replace col 0 with e_k (orthogonal to Q_rot[:, 1:]).
        e_k = jnp.zeros((L,), dtype=W_arr.dtype).at[k].set(one_w)
        Q_occ = Q_rot.at[:, 0].set(e_k)

        # Empty branch: zero row k of col 0 and renormalize by 1 / sqrt(1 - p_k).
        safe_sqrt_1mp = jnp.sqrt(jnp.where(forced_one, one, jnp.maximum(one - p_clip, tiny)))
        col0_empty = Q_rot[:, 0].at[k].set(zero_w) / safe_sqrt_1mp
        Q_empty = jnp.where(
            forced_zero,
            Q.at[k, :].set(zero_w),
            Q_rot.at[:, 0].set(col0_empty),
        )

        Q_next = jnp.where(take, Q_occ, Q_empty)
        lp_occ = jnp.where(forced_one, zero, jnp.log(jnp.maximum(p_clip, tiny)))
        lp_empty = jnp.where(forced_zero, zero, jnp.log(jnp.maximum(one - p_clip, tiny)))
        log_p_next = log_p + jnp.where(take, lp_occ, lp_empty)
        return (Q_next, log_p_next), take.astype(jnp.int32)

    (W_cond, log_prob_ctrl), bits_ctrl = lax.scan(scan_step, (W_arr, zero), (site_arr, step_keys))
    return bits_ctrl, W_cond, log_prob_ctrl


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SpinSymmetricControlLayer(Unitary):
    r"""Disjoint occupation-controlled spin-symmetric Fock-space unitary.

    Partitions spatial sites into strictly disjoint control block $A$ and target
    block $B$ ($A \cap B = \emptyset$), with optional spectator complement
    $C = \{0, \dots, L-1\} \setminus (A \cup B)$:

    $$
    U_{\mathrm{sym}} = \sum_{d_A, u_A \in \{0, 1\}^{|A|}}
        e^{i \chi(d_A, u_A)}\, P_{d_A}^\downarrow P_{u_A}^\uparrow\,
        \mathcal{D}^\downarrow\!\bigl(R_\downarrow(d_A, u_A)\bigr)\,
        \mathcal{D}^\uparrow\!\bigl(R_\uparrow(d_A, u_A)\bigr),
    $$

    where each $R_\sigma(d_A, u_A) \in U(L)$ acts unitarily on target block $B$
    via $R_B(c) = \exp\!\bigl(\tfrac{1}{2}(B(c) - B(c)^\dagger)\bigr)$ with
    $B(c) = B_0 + \sum_{r=0}^{|A|-1} c_r B_r$ and as the identity on $A \cup C$,
    and $\chi(d_A, u_A) = \chi_0 + \chi_1 \cdot (d_A + u_A)$ is real.

    Two symmetric control modes are supported:
    - `'charge'` (default): $c = d_A + u_A = n_A \in \{0, 1, 2\}^{|A|}$ controls
      the **same** orbital rotation $R_\downarrow = R_\uparrow = R_B(n_A)$ on both
      spins. Commutes identically with all $SU(2)$ total-spin generators $\mathbf{S}$
      ($[U_{\mathrm{sym}}, S^2] = 0$) as well as spin exchange $\downarrow \leftrightarrow \uparrow$.
    - `'opposite_spin'`: $u_A$ controls $R_\downarrow = R_B(u_A)$ and $d_A$ controls
      $R_\uparrow = R_B(d_A)$ with shared generators $(B_k, B_0)$, preserving
      spin-exchange symmetry and $(N_\downarrow, N_\uparrow)$ while strictly
      commuting across the four disjoint spin-orbital blocks.
    """

    B_k: Array | None = None
    B_0: Array | None = None
    chi_1: Array | None = None
    chi_0: Array | None = None
    control_sites: tuple[int, ...] = field(default=(), metadata={"static": True})
    target_sites: tuple[int, ...] = field(default=(), metadata={"static": True})
    n_sites: int = field(default=0, metadata={"static": True})
    control_mode: str = field(default="charge", metadata={"static": True})

    def __post_init__(self):
        if self.control_mode not in ("charge", "opposite_spin"):
            raise ValueError(
                f"Unknown SpinSymmetricControlLayer control_mode {self.control_mode!r}; "
                "expected 'charge' or 'opposite_spin'."
            )
        L = fock_slater._to_index(self.n_sites, "n_sites")
        if L < 0:
            raise ValueError(f"n_sites must be non-negative, got {L}.")
        ctrl = tuple(fock_slater._to_index(i, "control_sites") for i in self.control_sites)
        targ = tuple(fock_slater._to_index(i, "target_sites") for i in self.target_sites)
        for name, sites in (("control_sites", ctrl), ("target_sites", targ)):
            if len(set(sites)) != len(sites):
                raise ValueError(f"{name} contains duplicate site indices: {sites}.")
            for s in sites:
                if s < 0 or s >= L:
                    raise ValueError(f"{name} index {s} out of range [0, {L}).")
        overlap = sorted(set(ctrl) & set(targ))
        if overlap:
            raise ValueError(
                f"control_sites and target_sites must be strictly disjoint; "
                f"found overlapping site(s) {overlap}."
            )
        object.__setattr__(self, "n_sites", L)
        object.__setattr__(self, "control_sites", ctrl)
        object.__setattr__(self, "target_sites", targ)

    @property
    def n_control(self) -> int:
        """Number of control sites $|A|$."""
        return len(self.control_sites)

    @property
    def n_target(self) -> int:
        """Number of target sites $|B|$."""
        return len(self.target_sites)

    @property
    def spectator_sites(self) -> tuple[int, ...]:
        """Sorted spectator sites $C = \\{0, \\dots, L-1\\} \\setminus (A \\cup B)$."""
        used = set(self.control_sites) | set(self.target_sites)
        return tuple(i for i in range(self.n_sites) if i not in used)

    @property
    def non_control_sites(self) -> tuple[int, ...]:
        r"""Sorted non-control sites $\bar{A} = \{0, \dots, L-1\} \setminus A = B \cup C$."""
        ctrl_set = set(self.control_sites)
        return tuple(i for i in range(self.n_sites) if i not in ctrl_set)

    @property
    def has_phase(self) -> bool:
        """Whether a scalar control phase $\\chi(d_A, u_A)$ is active."""
        return self.chi_0 is not None or self.chi_1 is not None

    @classmethod
    def zero(
        cls,
        n_sites: int,
        control_sites: tuple[int, ...] | list[int],
        target_sites: tuple[int, ...] | list[int],
        *,
        control_mode: str = "charge",
        include_phase: bool = False,
        dtype=None,
    ) -> "SpinSymmetricControlLayer":
        r"""Identity spin-symmetric layer $R_B = I_{|B|}$ with trainable zero generators."""
        L = fock_slater._to_index(n_sites, "n_sites")
        ctrl = tuple(fock_slater._to_index(i, "control_sites") for i in control_sites)
        targ = tuple(fock_slater._to_index(i, "target_sites") for i in target_sites)
        dt = jnp.asarray(0.0).dtype if dtype is None else jnp.dtype(dtype)
        rdt = jnp.zeros((), dtype=dt).real.dtype
        B_k = jnp.zeros((len(ctrl), len(targ), len(targ)), dtype=dt)
        B_0 = jnp.zeros((len(targ), len(targ)), dtype=dt)
        chi_1 = jnp.zeros((len(ctrl),), dtype=rdt) if include_phase else None
        chi_0 = jnp.zeros((), dtype=rdt) if include_phase else None
        return cls(
            B_k=B_k,
            B_0=B_0,
            chi_1=chi_1,
            chi_0=chi_0,
            control_sites=ctrl,
            target_sites=targ,
            n_sites=L,
            control_mode=control_mode,
        )

    @classmethod
    def singlet_witness(
        cls,
        theta: float | Array = -0.125 * math.pi,
        *,
        n_sites: int = 4,
        control_sites: tuple[int, int] = (0, 1),
        target_sites: tuple[int, int] = (2, 3),
        control_mode: str = "charge",
        phase: float | Array = 0.0,
    ) -> "SpinSymmetricControlLayer":
        r"""Exact 4-site $SU(2)$-singlet positive same-spin covariance witness layer.

        Uses the linear charge-controlled anti-Hermitian target generator

        $$
        A_B(n_A) = \theta\,(n_{a_0} - n_{a_1})\begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}.
        $$

        Acting on the closed-shell $SU(2)$ singlet dimer-product Slater state
        $W_\downarrow = W_\uparrow = \frac{1}{\sqrt{2}}\bigl[(1,1,0,0)^{\mathsf{T}},\, (0,0,1,1)^{\mathsf{T}}\bigr]$
        with `control_mode='charge'`, it preserves $\langle S^2 \rangle = 0$
        identically and yields
        $\mathrm{Cov}(n_{a_0,\sigma}, n_{b_0,\sigma}) = -\tfrac{1}{8}\sin(4\theta)$
        for both $\sigma \in \{\downarrow, \uparrow\}$, attaining $+1/8$ at
        $\theta = -\pi/8$.
        """
        ctrl = tuple(control_sites)
        targ = tuple(target_sites)
        if len(ctrl) != 2 or len(targ) != 2:
            raise ValueError(
                f"singlet_witness requires 2 control_sites and 2 target_sites, "
                f"got {ctrl} and {targ}."
            )
        th = jnp.asarray(theta)
        if not jnp.issubdtype(th.dtype, jnp.floating):
            th = th.astype(jnp.asarray(0.0).dtype)
        J = jnp.array([[0.0, -1.0], [1.0, 0.0]], dtype=th.dtype)
        B_k = jnp.stack((th * J, -th * J), axis=0)
        B_0 = jnp.zeros((2, 2), dtype=th.dtype)
        if isinstance(phase, (int, float)) and phase == 0.0:
            chi_1 = None
            chi_0 = None
        else:
            ph = jnp.asarray(phase, dtype=th.dtype)
            chi_1 = jnp.stack((ph, -ph), axis=0)
            chi_0 = jnp.zeros_like(ph)
        return cls(
            B_k=B_k,
            B_0=B_0,
            chi_1=chi_1,
            chi_0=chi_0,
            control_sites=ctrl,
            target_sites=targ,
            n_sites=n_sites,
            control_mode=control_mode,
        )

    def fast_path_certificate(self) -> FastPathCertificate:
        r"""Return an explicit certificate of disjoint-support, rank, and symmetry assumptions."""
        ctrl_rank = 0
        orb_rank = 0
        n_c = self.n_control
        n_t = self.n_target

        traced = any(
            isinstance(x, jax.core.Tracer)
            for x in (self.B_k, self.B_0)
            if x is not None
        )
        if traced:
            ctrl_rank = 0 if self.B_k is None else min(n_c, n_t * n_t)
            orb_rank = 0 if (self.B_k is None and self.B_0 is None) else n_t
        else:
            if self.B_k is not None and n_c > 0 and n_t > 0:
                A_k = 0.5 * (self.B_k - self.B_k.conj().mT)
                if A_k.ndim == 3:
                    flat = A_k.reshape((n_c, n_t * n_t))
                    ctrl_rank = int(jnp.linalg.matrix_rank(flat))
                    orb_rank = max(
                        (int(jnp.linalg.matrix_rank(A_k[r])) for r in range(n_c)),
                        default=0,
                    )
                else:
                    ctrl_rank = min(n_c, n_t * n_t)
                    orb_rank = n_t
            if self.B_0 is not None and n_t > 0:
                A_0 = 0.5 * (self.B_0 - self.B_0.conj().mT)
                if A_0.ndim == 2:
                    orb_rank = max(orb_rank, int(jnp.linalg.matrix_rank(A_0)))
                else:
                    orb_rank = n_t

        return FastPathCertificate(
            control_sites=self.control_sites,
            target_sites=self.target_sites,
            spectator_sites=self.spectator_sites,
            disjoint_supports=set(self.control_sites).isdisjoint(set(self.target_sites)),
            control_mode=self.control_mode,
            n_sites=self.n_sites,
            n_control=n_c,
            n_target=n_t,
            generator_rank=orb_rank,
            control_coupling_rank=ctrl_rank,
            is_unitary=True,
            preserves_entropy=True,
            preserves_particle_numbers=True,
            preserves_spin_exchange=True,
            preserves_su2_spin=(self.control_mode == "charge"),
            post_layer_is_single_determinant=False,
            supports_exact_prelayer_pullback=True,
            supports_exact_joint_sampling=True,
        )

    def target_rotation_matrix(self, ctrl_vals: Array) -> Array:
        r"""Return the target-block unitary `(..., |B|, |B|)` $R_B(c) \in U(|B|)$."""
        c = jnp.asarray(ctrl_vals)
        if c.ndim < 1 or c.shape[-1] != self.n_control:
            raise ValueError(
                f"Expected ctrl_vals with trailing axis {self.n_control}, got shape {c.shape}."
            )
        batch = c.shape[:-1]
        n_t = self.n_target
        arrays = [x for x in (self.B_k, self.B_0) if x is not None]
        if n_t == 0:
            dt = jnp.result_type(*arrays, jnp.asarray(0.0).dtype) if arrays else jnp.asarray(0.0).dtype
            return jnp.zeros(batch + (0, 0), dtype=dt)
        if not arrays:
            rdtype = jnp.asarray(0.0).dtype
            return jnp.broadcast_to(jnp.eye(n_t, dtype=rdtype), batch + (n_t, n_t))
        dt = jnp.result_type(*arrays, jnp.asarray(0.0).dtype)
        B = jnp.zeros(batch + (n_t, n_t), dtype=dt)
        if self.B_k is not None and self.n_control > 0:
            if self.B_k.ndim < 3 or self.B_k.shape[-3:] != (self.n_control, n_t, n_t):
                raise ValueError(
                    f"B_k must have trailing shape ({self.n_control}, {n_t}, {n_t}), got {self.B_k.shape}."
                )
            B = B + jnp.einsum("...k,kij->...ij", c.astype(dt), self.B_k.astype(dt))
        if self.B_0 is not None:
            if self.B_0.ndim < 2 or self.B_0.shape[-2:] != (n_t, n_t):
                raise ValueError(
                    f"B_0 must have trailing shape ({n_t}, {n_t}), got {self.B_0.shape}."
                )
            B = B + self.B_0.astype(dt)
        A = 0.5 * (B - B.conj().mT)
        return expm(A)

    def embed_target_rotation(self, R_target: Array) -> Array:
        r"""Embed a target-block unitary `(..., |B|, |B|)` into a full `(..., L, L)` unitary."""
        R_B = jnp.asarray(R_target)
        batch = R_B.shape[:-2]
        L = self.n_sites
        n_t = self.n_target
        if n_t == 0:
            return jnp.broadcast_to(jnp.eye(L, dtype=R_B.dtype), batch + (L, L))
        if n_t == L and self.target_sites == tuple(range(L)):
            return R_B
        eye = jnp.broadcast_to(jnp.eye(L, dtype=R_B.dtype), batch + (L, L))
        targ_idx = jnp.asarray(self.target_sites, dtype=jnp.int32)
        return eye.at[..., targ_idx[:, None], targ_idx[None, :]].set(R_B)

    def rotation_matrix(self, ctrl_vals: Array) -> Array:
        r"""Return the embedded full `(..., L, L)` unitary $R(c) \in U(L)$ acting on target block $B$."""
        return self.embed_target_rotation(self.target_rotation_matrix(ctrl_vals))

    def spin_rotation_matrices_from_control(
        self, d_ctrl: Array, u_ctrl: Array
    ) -> tuple[Array, Array]:
        r"""Return `(R_dn, R_up)` of shape `(..., L, L)` from control bitstrings `(d_ctrl, u_ctrl)` `(..., |A|)`."""
        dc = jnp.asarray(d_ctrl)
        uc = jnp.asarray(u_ctrl)
        if dc.ndim < 1 or uc.ndim < 1 or dc.shape[-1] != self.n_control or uc.shape[-1] != self.n_control:
            raise ValueError(
                f"Expected control bitstrings with trailing axis {self.n_control}, "
                f"got {dc.shape} and {uc.shape}."
            )
        if self.control_mode == "charge":
            R = self.rotation_matrix(dc + uc)
            return R, R
        return self.rotation_matrix(uc), self.rotation_matrix(dc)

    def spin_rotation_matrices(self, d_bits: Array, u_bits: Array) -> tuple[Array, Array]:
        r"""Return `(R_dn, R_up)` of shape `(..., L, L)` from full-site bitstrings `(d_bits, u_bits)` `(..., L)`."""
        d = jnp.asarray(d_bits)
        u = jnp.asarray(u_bits)
        if d.ndim < 1 or u.ndim < 1 or d.shape[-1] != self.n_sites or u.shape[-1] != self.n_sites:
            raise ValueError(
                f"Expected full bitstrings with trailing axis {self.n_sites}, "
                f"got {d.shape} and {u.shape}."
            )
        if self.n_control == 0:
            batch = jnp.broadcast_shapes(d.shape[:-1], u.shape[:-1])
            empty = jnp.zeros(batch + (0,), dtype=d.dtype)
            return self.spin_rotation_matrices_from_control(empty, empty)
        ctrl_idx = jnp.asarray(self.control_sites, dtype=jnp.int32)
        return self.spin_rotation_matrices_from_control(d[..., ctrl_idx], u[..., ctrl_idx])

    def phase_from_control(self, d_ctrl: Array, u_ctrl: Array) -> Array:
        r"""Evaluate real scalar control phase $\chi(d_A, u_A) = \chi_0 + \chi_1 \cdot (d_A + u_A)$."""
        dc = jnp.asarray(d_ctrl)
        uc = jnp.asarray(u_ctrl)
        if dc.ndim < 1 or uc.ndim < 1 or dc.shape[-1] != self.n_control or uc.shape[-1] != self.n_control:
            raise ValueError(
                f"Expected control bitstrings with trailing axis {self.n_control}, "
                f"got {dc.shape} and {uc.shape}."
            )
        batch = jnp.broadcast_shapes(dc.shape[:-1], uc.shape[:-1])
        if not self.has_phase:
            return jnp.zeros(batch, dtype=jnp.asarray(0.0).dtype)
        dt = jnp.result_type(
            *(x for x in (self.chi_0, self.chi_1) if x is not None),
            jnp.asarray(0.0).dtype,
        )
        out = jnp.zeros(batch, dtype=dt)
        if self.chi_0 is not None:
            if jnp.iscomplexobj(self.chi_0):
                raise TypeError("Control phase offset chi_0 must be real.")
            out = out + self.chi_0.astype(dt)
        if self.chi_1 is not None and self.n_control > 0:
            if jnp.iscomplexobj(self.chi_1):
                raise TypeError("Control phase coefficients chi_1 must be real.")
            if self.chi_1.ndim < 1 or self.chi_1.shape[-1] != self.n_control:
                raise ValueError(
                    f"chi_1 must have trailing axis {self.n_control}, got {self.chi_1.shape}."
                )
            n_ctrl = (dc + uc).astype(dt)
            out = out + jnp.einsum("...k,k->...", n_ctrl, self.chi_1.astype(dt))
        return out

    def phase(self, d_bits: Array, u_bits: Array) -> Array:
        r"""Evaluate real scalar control phase $\chi(d_A, u_A)$ from full-site bitstrings `(..., L)`."""
        d = jnp.asarray(d_bits)
        u = jnp.asarray(u_bits)
        if d.ndim < 1 or u.ndim < 1 or d.shape[-1] != self.n_sites or u.shape[-1] != self.n_sites:
            raise ValueError(
                f"Expected full bitstrings with trailing axis {self.n_sites}, "
                f"got {d.shape} and {u.shape}."
            )
        if self.n_control == 0:
            batch = jnp.broadcast_shapes(d.shape[:-1], u.shape[:-1])
            empty = jnp.zeros(batch + (0,), dtype=d.dtype)
            return self.phase_from_control(empty, empty)
        ctrl_idx = jnp.asarray(self.control_sites, dtype=jnp.int32)
        return self.phase_from_control(d[..., ctrl_idx], u[..., ctrl_idx])

    def amplitude(
        self,
        ref,
        s_dn_idx: Array,
        s_up_idx: Array,
        a_dn_idx: Array | None = None,
        a_up_idx: Array | None = None,
    ) -> Array:
        r"""Exact signed Fock amplitude $\langle s_\downarrow, s_\uparrow | U_{\mathrm{sym}} | a_\downarrow, a_\uparrow \rangle$."""
        kind = _classify_ref(ref)
        if kind == "slater":
            W_dn = ref.down
            W_up = ref.up
            L = int(W_dn.shape[0])
        else:
            if a_dn_idx is None or a_up_idx is None:
                raise ValueError(
                    "CanonicalSpinSlater amplitude requires eigenlabels a_dn_idx and a_up_idx."
                )
            L = ref.n_sites
            W_dn = _gather_columns(ref.V_dn, a_dn_idx)
            W_up = _gather_columns(ref.V_up, a_up_idx)
        if L != self.n_sites:
            raise ValueError(f"Reference site count {L} does not match layer n_sites={self.n_sites}.")

        d_bits = fock_slater.indices_to_bits(s_dn_idx, L)
        u_bits = fock_slater.indices_to_bits(s_up_idx, L)
        R_dn, R_up = self.spin_rotation_matrices(d_bits, u_bits)
        W_dn_rot = jnp.matmul(R_dn, W_dn)
        W_up_rot = jnp.matmul(R_up, W_up)
        amp_dn = fock_slater.slater_fock_amplitude(W_dn_rot, s_dn_idx)
        amp_up = fock_slater.slater_fock_amplitude(W_up_rot, s_up_idx)
        amp = amp_dn * amp_up
        if self.has_phase:
            amp = jnp.exp(1j * self.phase(d_bits, u_bits)) * amp
        return amp

    def collapsed_density_element(
        self,
        ref,
        s_dn_idx: Array,
        s_up_idx: Array,
        t_dn_idx: Array,
        t_up_idx: Array,
    ) -> Array:
        r"""Exact Cauchy–Binet eigenlabel-summed matrix element $\langle s | U_{\mathrm{sym}} \rho_0 U_{\mathrm{sym}}^\dagger | t \rangle$."""
        kind = _classify_ref(ref)
        if kind == "slater":
            psi_s = self.amplitude(ref, s_dn_idx, s_up_idx)
            psi_t = self.amplitude(ref, t_dn_idx, t_up_idx)
            return psi_s * jnp.conj(psi_t)

        L = ref.n_sites
        if L != self.n_sites:
            raise ValueError(f"Reference site count {L} does not match layer n_sites={self.n_sites}.")
        s_dn = jnp.asarray(s_dn_idx, dtype=jnp.int32)
        s_up = jnp.asarray(s_up_idx, dtype=jnp.int32)
        t_dn = jnp.asarray(t_dn_idx, dtype=jnp.int32)
        t_up = jnp.asarray(t_up_idx, dtype=jnp.int32)

        d_s = fock_slater.indices_to_bits(s_dn, L)
        u_s = fock_slater.indices_to_bits(s_up, L)
        d_t = fock_slater.indices_to_bits(t_dn, L)
        u_t = fock_slater.indices_to_bits(t_up, L)
        R_dn_s, R_up_s = self.spin_rotation_matrices(d_s, u_s)
        R_dn_t, R_up_t = self.spin_rotation_matrices(d_t, u_t)

        batch = jnp.broadcast_shapes(
            s_dn.shape[:-1], s_up.shape[:-1], t_dn.shape[:-1], t_up.shape[:-1]
        )
        base_dt = jnp.result_type(ref.V_dn, ref.V_up, R_dn_s, R_up_s, R_dn_t, R_up_t)

        if ref.n_dn == 0:
            rho_dn = jnp.ones(batch, dtype=base_dt)
        else:
            A_dn = _scaled_canonical_matrix(ref.V_dn, ref.x_dn, ref.n_dn)
            A_dn_rot = R_dn_s @ A_dn @ R_dn_t.conj().mT
            rho_dn = pfaffian.det_smooth(_gather_submatrix_2d(A_dn_rot, s_dn, t_dn))

        if ref.n_up == 0:
            rho_up = jnp.ones(batch, dtype=base_dt)
        else:
            A_up = _scaled_canonical_matrix(ref.V_up, ref.x_up, ref.n_up)
            A_up_rot = R_up_s @ A_up @ R_up_t.conj().mT
            rho_up = pfaffian.det_smooth(_gather_submatrix_2d(A_up_rot, s_up, t_up))

        val = rho_dn * rho_up
        if self.has_phase:
            val = jnp.exp(1j * (self.phase(d_s, u_s) - self.phase(d_t, u_t))) * val
        return val

    def sample_joint(
        self,
        key: Array,
        ref,
        n_samples: int | None = None,
    ) -> JointFockSample:
        r"""Exact uncorrelated $O(|A| L n + L n^2)$ Born sampler for $U_{\mathrm{sym}} \rho_0 U_{\mathrm{sym}}^\dagger$.

        Because $A \cap B = \emptyset$, the control occupations $(d_A, u_A)$ have
        the exact pre-layer distribution in $\rho_0$. Conditioning each spin's
        Slater frame on $A$ via exact Householder reflections, applying
        $(R_\downarrow(d_A, u_A), R_\uparrow(d_A, u_A))$ on $B$, and sampling
        with `fock_slater.sample_slater_fock` produces independent exact Born
        draws with exact joint `log_prob`.
        """
        kind = _classify_ref(ref)
        if n_samples is not None:
            ns = fock_slater._to_index(n_samples, "n_samples")
            if ns < 0:
                raise ValueError(f"n_samples must be non-negative, got {ns}.")
        else:
            ns = None

        L = ref.n_sites if kind == "canonical" else int(ref.down.shape[0])
        if L != self.n_sites:
            raise ValueError(f"Reference site count {L} does not match layer n_sites={self.n_sites}.")

        def _draw_from_frames(
            draw_key: Array,
            W_dn: Array,
            W_up: Array,
            a_dn: Array | None,
            a_up: Array | None,
            lp_base: Array,
        ) -> JointFockSample:
            k_cd, k_cu, k_sd, k_su = jax.random.split(draw_key, 4)
            d_ctrl, W_dn_cond, lp_cd = _condition_slater_frame_on_sites(
                k_cd, W_dn, self.control_sites
            )
            u_ctrl, W_up_cond, lp_cu = _condition_slater_frame_on_sites(
                k_cu, W_up, self.control_sites
            )
            R_dn, R_up = self.spin_rotation_matrices_from_control(d_ctrl, u_ctrl)
            W_dn_rot = R_dn @ W_dn_cond
            W_up_rot = R_up @ W_up_cond
            s_dn = fock_slater.sample_slater_fock(k_sd, W_dn_rot)
            s_up = fock_slater.sample_slater_fock(k_su, W_up_rot)
            bits_dn = fock_slater.indices_to_bits(s_dn.sorted_indices, L)
            bits_up = fock_slater.indices_to_bits(s_up.sorted_indices, L)
            return JointFockSample(
                s_dn_idx=s_dn.sorted_indices,
                s_up_idx=s_up.sorted_indices,
                bits_dn=bits_dn,
                bits_up=bits_up,
                a_dn_idx=a_dn,
                a_up_idx=a_up,
                log_prob=lp_base + lp_cd + lp_cu + s_dn.log_prob + s_up.log_prob,
            )

        if kind == "slater":
            zero_lp = jnp.asarray(0.0, dtype=ref.down.real.dtype)

            def _draw_slater(draw_key: Array) -> JointFockSample:
                return _draw_from_frames(draw_key, ref.down, ref.up, None, None, zero_lp)

            if ns is None:
                return _draw_slater(key)
            return jax.vmap(_draw_slater)(jax.random.split(key, ns))

        k_lbl, k_fock = jax.random.split(key)
        lbl = ref.sample_labels(k_lbl, n_samples=ns)

        def _draw_can(draw_key: Array, a_dn: Array, a_up: Array, lp_lbl: Array) -> JointFockSample:
            return _draw_from_frames(
                draw_key, ref.V_dn[:, a_dn], ref.V_up[:, a_up], a_dn, a_up, lp_lbl
            )

        if ns is None:
            return _draw_can(k_fock, lbl.indices_dn, lbl.indices_up, lbl.log_prob)
        return jax.vmap(_draw_can)(
            jax.random.split(k_fock, ns), lbl.indices_dn, lbl.indices_up, lbl.log_prob
        )
