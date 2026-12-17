r"""Spin-controlled unitary orbital rotations in the Fock basis (`SpinControlledRotation`).

Represents the exact Fock-space unitary controlled by the spin-$\downarrow$
occupation bitstring $d = \mathbf{n}_\downarrow \in \{0, 1\}^L$ (in down-then-up
mode ordering per `NOTATION.md`):

$$
U = \sum_{d \in \{0, 1\}^L} e^{i \chi(d)}\, |d\rangle\langle d|_\downarrow
    \otimes \mathcal{D}\!\bigl(R_\uparrow(d)\bigr),
\qquad R_\uparrow(d) \in U(L).
$$

Because $R_\uparrow(d)$ is strictly unitary and $\chi(d)$ is real for every
bitstring $d$, $U$ preserves particle numbers $(N_\downarrow, N_\uparrow)$,
eigenstate orthogonality, and reference von Neumann entropy $S(U \rho_0 U^\dagger) = S(\rho_0)$
identically.
"""

from dataclasses import dataclass, field
import math
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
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


def _classify_ref(ref) -> Literal["slater", "canonical"]:
    """Identify `SpinSlater` vs `CanonicalSpinSlater` without creating a top-level import cycle."""
    from ..vqs.slater import CanonicalSpinSlater, SpinSlater

    if isinstance(ref, CanonicalSpinSlater):
        return "canonical"
    if isinstance(ref, SpinSlater):
        return "slater"
    raise TypeError(
        f"SpinControlledRotation expects a SpinSlater or CanonicalSpinSlater reference, "
        f"got {type(ref).__name__}."
    )


def _scaled_canonical_matrix(V: Array, x: Array, n_occ: int) -> Array:
    r"""Normalized one-body weight matrix $\tilde{A} = V \operatorname{diag}(e^{-(x + \ln Z_0 / n)}) V^\dagger$ with $Z_0(\tilde{A}) = 1$."""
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
        state $E_0 = (U - \sqrt{U^2 + 16 t^2})/2$ at $\alpha^* = \frac{1}{2}\operatorname{atan2}(4t, -U)$.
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
        arrays = [x for x in (self.B_k, self.B_0) if x is not None]
        if not arrays:
            rdtype = jnp.asarray(0.0).dtype
            return jnp.broadcast_to(jnp.eye(L, dtype=rdtype), batch + (L, L))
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
        A = 0.5 * (B - B.conj().mT)
        return expm(A)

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
        r"""Exact spin-$\uparrow$ trace overlap factor $\operatorname{Tr}_\uparrow[\rho_{0\uparrow}\,\mathcal{D}(R_\uparrow(d_{\text{bra}})^\dagger R_\uparrow(d_{\text{ket}}))]$.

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
