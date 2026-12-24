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
import numpy as np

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
        f"Expected a SpinSlater or CanonicalSpinSlater reference, got {type(ref).__name__}."
    )


def scaled_canonical_matrix(V: Array, x: Array, n_occ: int) -> Array:
    r"""Normalized one-body weight matrix $\tilde{A} = V \mathrm{diag}(e^{-(x + \ln Z_0 / n)}) V^\dagger$ with $Z_0(\tilde{A}) = 1$."""
    log_Z = canonical.canonical_log_partition(x, n_occ)
    shift = log_Z / jnp.asarray(n_occ, dtype=x.dtype)
    w = jnp.exp(-(x + shift))
    return (V * w[..., None, :]) @ V.conj().mT


def reference_frames(ref, a_dn_idx: Array | None, a_up_idx: Array | None) -> tuple[Array, Array, int]:
    """Orbital frames of both spins and the site count; a canonical reference needs its eigenlabels."""
    if _classify_ref(ref) == "slater":
        return ref.down, ref.up, int(ref.down.shape[0])
    if a_dn_idx is None or a_up_idx is None:
        raise ValueError(
            "CanonicalSpinSlater amplitude requires eigenlabels a_dn_idx and a_up_idx."
        )
    W_dn, W_up = (
        jnp.moveaxis(V[:, jnp.asarray(idx, dtype=jnp.int32)], 0, -2)
        for V, idx in ((ref.V_dn, a_dn_idx), (ref.V_up, a_up_idx))
    )
    return W_dn, W_up, ref.n_sites


def frames_amplitude(
    frames: tuple[Array, Array, Array | None],
    s_dn_idx: Array,
    s_up_idx: Array,
    norms: tuple[Array, Array] | None = None,
) -> Array:
    r"""Amplitude $e^{i\chi} \det(W_\downarrow[s_\downarrow]) \det(W_\uparrow[s_\uparrow])$ of the `frames` $(W_\downarrow, W_\uparrow, \chi)$, with None for no phase.

    The two determinants are divided by `norms` before they are multiplied, if given.
    """
    W_dn, W_up, chi = frames
    down, up = fock_slater.slater_fock_amplitude(W_dn, s_dn_idx), fock_slater.slater_fock_amplitude(W_up, s_up_idx)
    if norms is not None:
        down, up = down / norms[0], up / norms[1]
    return down * up if chi is None else jnp.exp(1j * chi) * down * up


def _affine_phase(chi_0: Array | None, chi_1: Array | None, occupations: Array) -> Array:
    r"""Real phase $\chi_0 + \chi_1 \cdot n$ of the occupations $n$ `(..., k)`; None stands for zero."""
    k = occupations.shape[-1]
    dtype = jnp.result_type(float, *(x for x in (chi_0, chi_1) if x is not None))
    if jnp.issubdtype(dtype, jnp.complexfloating):
        raise TypeError("The control phase chi_0 and chi_1 must be real.")
    phase = jnp.zeros(occupations.shape[:-1], dtype=dtype)
    if chi_1 is not None:
        if chi_1.shape != (k,):
            raise ValueError(f"chi_1 must have shape ({k},), got {chi_1.shape}.")
        phase = phase + occupations.astype(dtype) @ chi_1.astype(dtype)
    return phase if chi_0 is None else phase + chi_0.astype(dtype)


def _controlled_unitary(B_k: Array | None, B_0: Array | None, occupations: Array, m: int) -> Array:
    r"""Unitary $\exp\bigl(\frac{1}{2}(B - B^\dagger)\bigr)$ `(..., m, m)` with $B = B_0 + \sum_k n_k B_k$ for the occupations $n$ `(..., k)`; None stands for zero."""
    k, shape = occupations.shape[-1], (*occupations.shape[:-1], m, m)
    dtype = jnp.result_type(float, *(x for x in (B_k, B_0) if x is not None))
    B = jnp.zeros(shape, dtype=dtype)
    if B_k is not None:
        if B_k.shape != (k, m, m):
            raise ValueError(f"B_k must have shape ({k}, {m}, {m}), got {B_k.shape}.")
        B = B + jnp.einsum("...k,kij->...ij", occupations.astype(dtype), B_k.astype(dtype))
    if B_0 is not None:
        if B_0.shape != (m, m):
            raise ValueError(f"B_0 must have shape ({m}, {m}), got {B_0.shape}.")
        B = B + B_0.astype(dtype)
    if m == 0 or (B_k is None and B_0 is None):
        return jnp.broadcast_to(jnp.eye(m, dtype=dtype), shape)
    return expm(0.5 * (B - B.conj().mT))


def canonical_minor(
    V: Array,
    x: Array,
    n_occ: int,
    rows: Array,
    cols: Array,
    batch: tuple[int, ...],
    dtype,
    R_rows: Array | None = None,
    R_cols: Array | None = None,
) -> Array:
    r"""Minor of $\tilde{A}$, or of $R_r \tilde{A} R_c^\dagger$ when `R_rows` and `R_cols` are given; one for an empty sector."""
    if n_occ == 0:
        return jnp.ones(batch, dtype=dtype)
    A = scaled_canonical_matrix(V, x, n_occ)
    if R_rows is not None:
        A = R_rows @ A @ R_cols.conj().mT
    minors = jnp.vectorize(lambda A, r, c: A[r[:, None], c], signature="(l,l),(n),(n)->(n,n)")
    return pfaffian.det_smooth(minors(A, rows, cols))


def _bit_pair(d_bits, u_bits, size: int, name: str) -> tuple[Array, Array]:
    """Check that both bitstrings have `size` entries along the last axis."""
    d, u = jnp.asarray(d_bits), jnp.asarray(u_bits)
    if d.ndim < 1 or u.ndim < 1 or d.shape[-1] != size or u.shape[-1] != size:
        raise ValueError(f"Expected {name} bitstrings with trailing axis {size}, got {d.shape} and {u.shape}.")
    return d, u


def _zero_parameters(k: int, m: int, include_phase: bool, dtype) -> dict[str, Array | None]:
    """Zero parameters of a rotation of `m` orbitals controlled by `k` occupations."""
    dtype = jnp.asarray(0.0).dtype if dtype is None else jnp.dtype(dtype)
    real = jnp.zeros((), dtype=dtype).real.dtype
    return {
        "B_k": jnp.zeros((k, m, m), dtype=dtype),
        "B_0": jnp.zeros((m, m), dtype=dtype),
        "chi_1": jnp.zeros((k,), dtype=real) if include_phase else None,
        "chi_0": jnp.zeros((), dtype=real) if include_phase else None,
    }


def _opposite_rotations(theta: float | Array, phase: float | Array, signs: tuple[float, float]) -> dict[str, Array]:
    r"""Parameters that rotate two orbitals by $\theta$ if the first and by $-\theta$ if the second of two control sites is occupied, with the phases `phase * signs`; no phase parameters if `phase` is the number zero."""
    dtype = jnp.result_type(float, theta)
    J = jnp.asarray(theta, dtype=dtype) * jnp.array([[0.0, -1.0], [1.0, 0.0]], dtype=dtype)
    parameters = {"B_k": jnp.stack((J, -J)), "B_0": jnp.zeros((2, 2), dtype=dtype)}
    if not (isinstance(phase, (int, float)) and phase == 0.0):
        chi = jnp.asarray(phase, dtype=dtype)
        parameters |= {"chi_1": chi * jnp.asarray(signs, dtype=dtype), "chi_0": jnp.zeros_like(chi)}
    return parameters


class _ControlledRotation(Unitary):
    r"""Rotations of the orbitals of both spins, and a phase, selected by the occupations of a Fock state.

    A subclass has the fields `B_k`, `B_0`, `chi_1` and `chi_0`, and defines the methods
    `spin_rotation_matrices` and `phase` of the occupations `(d_bits, u_bits)`, and the
    sampler `_draw` for given orbitals.
    """

    __slots__ = ()

    @property
    def has_phase(self) -> bool:
        r"""Whether the layer has a control phase $\chi$."""
        return self.chi_0 is not None or self.chi_1 is not None

    def rotated_frames(
        self, W_dn: Array, W_up: Array, d_bits: Array, u_bits: Array
    ) -> tuple[Array, Array, Array | None]:
        r"""Return the orbitals $(R_\downarrow W_\downarrow, R_\uparrow W_\uparrow)$ and the phase $\chi$ at the occupations `(d_bits, u_bits)`; None without a phase."""
        R_dn, R_up = self.spin_rotation_matrices(d_bits, u_bits)
        chi = self.phase(d_bits, u_bits) if self.has_phase else None
        return W_dn if R_dn is None else R_dn @ W_dn, R_up @ W_up, chi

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
        W_dn, W_up, L = reference_frames(ref, a_dn_idx, a_up_idx)
        bits = (fock_slater.indices_to_bits(s, L) for s in (s_dn_idx, s_up_idx))
        return frames_amplitude(self.rotated_frames(W_dn, W_up, *bits), s_dn_idx, s_up_idx)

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
        = e^{i(\chi(s) - \chi(t))}
          \prod_{\sigma} \det\!\Bigl(\bigl(R_\sigma(s)\tilde{A}_\sigma R_\sigma(t)^\dagger\bigr)[s_\sigma, t_\sigma]\Bigr).
        $$
        """
        if _classify_ref(ref) == "slater":
            return self.amplitude(ref, s_dn_idx, s_up_idx) * jnp.conj(self.amplitude(ref, t_dn_idx, t_up_idx))
        s, t = ([jnp.asarray(x, dtype=jnp.int32) for x in pair] for pair in ((s_dn_idx, s_up_idx), (t_dn_idx, t_up_idx)))
        s_bits, t_bits = ([fock_slater.indices_to_bits(x, ref.n_sites) for x in pair] for pair in (s, t))
        rotations = zip(self.spin_rotation_matrices(*s_bits), self.spin_rotation_matrices(*t_bits), strict=True)
        batch = jnp.broadcast_shapes(*(x.shape[:-1] for x in (*s, *t)))
        species = ((ref.V_dn, ref.x_dn, ref.n_dn), (ref.V_up, ref.x_up, ref.n_up))
        down, up = (
            canonical_minor(V, x, n, rows, cols, batch, V.dtype, *R)
            for (V, x, n), rows, cols, R in zip(species, s, t, rotations, strict=True)
        )
        if not self.has_phase:
            return down * up
        return jnp.exp(1j * (self.phase(*s_bits) - self.phase(*t_bits))) * down * up

    def sample_joint(self, key: Array, ref, n_samples: int | None = None) -> JointFockSample:
        r"""Draw exact, uncorrelated Born samples from $U \rho_0 U^\dagger$, batched when `n_samples` is given.

        A thermal reference first draws the eigenlabels $a$. The log-probability is
        $\ln p_0(a) + \ln |\langle s_\downarrow, s_\uparrow | U | a \rangle|^2$.
        """
        thermal = _classify_ref(ref) == "canonical"
        count = None if n_samples is None else fock_slater.to_index(n_samples, "n_samples")
        if count is not None and count < 0:
            raise ValueError(f"n_samples must be non-negative, got {count}.")

        def one(key: Array, a_dn: Array | None, a_up: Array | None, log_label: Array | float):
            W_dn, W_up, L = reference_frames(ref, a_dn, a_up)
            s_dn, s_up, log_prob = self._draw(key, W_dn, W_up)
            bits = (fock_slater.indices_to_bits(s, L) for s in (s_dn, s_up))
            return JointFockSample(s_dn, s_up, *bits, a_dn, a_up, log_label + log_prob)

        labels = (None, None, 0.0)
        if thermal:
            key_labels, key = jax.random.split(key)
            drawn = ref.sample_labels(key_labels, n_samples=count)
            labels = drawn.indices_dn, drawn.indices_up, drawn.log_prob
        if count is None:
            return one(key, *labels)
        axes = (0, 0, 0, 0) if thermal else (0, None, None, None)
        return jax.vmap(one, in_axes=axes)(jax.random.split(key, count), *labels)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SpinControlledRotation(_ControlledRotation):
    r"""Fock-space unitary rotating spin-$\uparrow$ orbitals conditioned on the spin-$\downarrow$ occupation $d$.

    In `'linear'` mode, the anti-Hermitian generator is

    $$
    A(d) = \tfrac{1}{2}\bigl(B(d) - B(d)^\dagger\bigr),
    \qquad B(d) = B_0 + \sum_{k=0}^{L-1} d_k B_k,
    \qquad R_\uparrow(d) = \exp\!\bigl(A(d)\bigr) \in U(L),
    $$

    with optional real scalar control phase $\chi(d) = \chi_0 + \chi_1 \cdot d$.
    In `'conditional_permutation'` mode, $P(d)$ is the exact permutation matrix
    mapping up-orbital slots $0, \dots, n_\downarrow - 1$ bijectively onto the
    occupied down sites of $d$ (in ascending order) and the remaining slots
    onto the empty down sites; when `B_k` or `B_0` is supplied, the layer
    composes the physical-space rotation $R_\uparrow(d) = \exp\!\bigl(A(d)\bigr)\,P(d)$,
    and otherwise reduces to $R_\uparrow(d) = P(d)$.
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
            Ls = fock_slater.to_index(self.n_sites_static, "n_sites_static")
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

    @classmethod
    def zero(
        cls,
        n_sites: int,
        *,
        mode: str = "linear",
        include_phase: bool = False,
        dtype=None,
    ) -> "SpinControlledRotation":
        r"""Trainable zero-generator rotation ($R_\uparrow(d) = I_L$ or $P(d)$)."""
        L = fock_slater.to_index(n_sites, "n_sites")
        return cls(**_zero_parameters(L, L, include_phase, dtype), mode=mode)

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
        return cls(**_opposite_rotations(alpha - 0.25 * math.pi, phase, (0.0, 1.0)))

    @classmethod
    def conditional_permutation(cls, n_sites: int) -> "SpinControlledRotation":
        r"""Atomic-limit conditional permutation placing up-orbital slots `0..n_dn-1` onto occupied down sites."""
        return cls(mode="conditional_permutation", n_sites_static=n_sites)

    def phase(self, d_bits: Array, u_bits: Array | None = None) -> Array:
        r"""Evaluate real scalar control phase $\chi(d) = \chi_0 + \chi_1 \cdot d$, which does not depend on `u_bits`."""
        return _affine_phase(self.chi_0, self.chi_1, jnp.asarray(d_bits))

    def rotation_matrix(self, d_bits: Array) -> Array:
        r"""Return the unitary $(..., L, L)$ orbital rotation $R_\uparrow(d) \in U(L)$."""
        d = jnp.asarray(d_bits)
        L = d.shape[-1]
        R = _controlled_unitary(self.B_k, self.B_0, d, L)
        if self.mode == "linear":
            return R
        # Slots 0, 1, ... go to the occupied sites in ascending order, and then to the empty ones.
        slots = jnp.argsort(1 - d.astype(jnp.int32), axis=-1, stable=True)
        P = jax.nn.one_hot(slots, L, axis=-2, dtype=R.dtype)
        return P if self.B_k is None and self.B_0 is None else R @ P

    def spin_rotation_matrices(self, d_bits: Array, u_bits: Array | None = None) -> tuple[None, Array]:
        r"""Return `(None, R_up)`: the down orbitals are not rotated, and `u_bits` has no influence."""
        return None, self.rotation_matrix(d_bits)

    def _draw(self, key: Array, W_dn: Array, W_up: Array) -> tuple[Array, Array, Array]:
        """Occupied sites of both spins and their log-probability: the down spins select the up orbitals."""
        key_dn, key_up = jax.random.split(key)
        dn = fock_slater.sample_slater_fock(key_dn, W_dn)
        d_bits = fock_slater.indices_to_bits(dn.sorted_indices, W_dn.shape[0])
        up = fock_slater.sample_slater_fock(key_up, self.rotation_matrix(d_bits) @ W_up)
        return dn.sorted_indices, up.sorted_indices, dn.log_prob + up.log_prob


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
class SpinSymmetricControlLayer(_ControlledRotation):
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
        L = fock_slater.to_index(self.n_sites, "n_sites")
        if L < 0:
            raise ValueError(f"n_sites must be non-negative, got {L}.")
        ctrl = tuple(fock_slater.to_index(i, "control_sites") for i in self.control_sites)
        targ = tuple(fock_slater.to_index(i, "target_sites") for i in self.target_sites)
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
    def non_control_sites(self) -> tuple[int, ...]:
        r"""Sorted non-control sites $\bar{A} = \{0, \dots, L-1\} \setminus A = B \cup C$."""
        ctrl_set = set(self.control_sites)
        return tuple(i for i in range(self.n_sites) if i not in ctrl_set)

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
        return cls(
            **_zero_parameters(len(control_sites), len(target_sites), include_phase, dtype),
            control_sites=control_sites,
            target_sites=target_sites,
            n_sites=n_sites,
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
        if len(control_sites) != 2 or len(target_sites) != 2:
            raise ValueError(
                f"singlet_witness requires 2 control_sites and 2 target_sites, "
                f"got {control_sites} and {target_sites}."
            )
        return cls(
            **_opposite_rotations(theta, phase, (1.0, -1.0)),
            control_sites=control_sites,
            target_sites=target_sites,
            n_sites=n_sites,
            control_mode=control_mode,
        )

    def rotation_matrix(self, ctrl_vals: Array) -> Array:
        r"""Return the unitary `(..., L, L)` $R(c) \in U(L)$, which is $R_B(c)$ on the target block $B$ and the identity elsewhere."""
        c = jnp.asarray(ctrl_vals)
        if c.ndim < 1 or c.shape[-1] != self.n_control:
            raise ValueError(
                f"Expected ctrl_vals with trailing axis {self.n_control}, got shape {c.shape}."
            )
        R_B = _controlled_unitary(self.B_k, self.B_0, c, self.n_target)
        targets = np.asarray(self.target_sites, dtype=np.int32)
        others = np.diag(~np.isin(np.arange(self.n_sites), targets)).astype(R_B.dtype)
        R = jnp.broadcast_to(others, (*c.shape[:-1], *others.shape))
        return R.at[..., targets[:, None], targets].add(R_B)

    def _control_bits(self, d_bits: Array, u_bits: Array) -> tuple[Array, Array]:
        r"""Occupations `(d_A, u_A)` of the control sites from full-site bitstrings `(..., L)`."""
        d, u = _bit_pair(d_bits, u_bits, self.n_sites, "full")
        sites = np.asarray(self.control_sites, dtype=np.int32)
        return d[..., sites], u[..., sites]

    def spin_rotation_matrices_from_control(
        self, d_ctrl: Array, u_ctrl: Array
    ) -> tuple[Array, Array]:
        r"""Return `(R_dn, R_up)` of shape `(..., L, L)` from control bitstrings `(d_ctrl, u_ctrl)` `(..., |A|)`."""
        dc, uc = _bit_pair(d_ctrl, u_ctrl, self.n_control, "control")
        if self.control_mode == "charge":
            R = self.rotation_matrix(dc + uc)
            return R, R
        return self.rotation_matrix(uc), self.rotation_matrix(dc)

    def spin_rotation_matrices(self, d_bits: Array, u_bits: Array) -> tuple[Array, Array]:
        r"""Return `(R_dn, R_up)` of shape `(..., L, L)` from full-site bitstrings `(d_bits, u_bits)` `(..., L)`."""
        return self.spin_rotation_matrices_from_control(*self._control_bits(d_bits, u_bits))

    def phase_from_control(self, d_ctrl: Array, u_ctrl: Array) -> Array:
        r"""Evaluate real scalar control phase $\chi(d_A, u_A) = \chi_0 + \chi_1 \cdot (d_A + u_A)$."""
        dc, uc = _bit_pair(d_ctrl, u_ctrl, self.n_control, "control")
        return _affine_phase(self.chi_0, self.chi_1, dc + uc)

    def phase(self, d_bits: Array, u_bits: Array) -> Array:
        r"""Evaluate real scalar control phase $\chi(d_A, u_A)$ from full-site bitstrings `(..., L)`."""
        return self.phase_from_control(*self._control_bits(d_bits, u_bits))

    def _draw(self, key: Array, W_dn: Array, W_up: Array) -> tuple[Array, Array, Array]:
        r"""Occupied sites of both spins and their log-probability in $O(|A| L n + L n^2)$ operations.

        Because $A \cap B = \emptyset$, the control occupations $(d_A, u_A)$ have the same
        distribution before and after the layer. They are drawn first, together with the
        orbitals conditioned on them, which the layer then rotates on $B$.
        """
        if W_dn.shape[0] != self.n_sites:
            raise ValueError(f"Reference site count {W_dn.shape[0]} does not match layer n_sites={self.n_sites}.")
        key_dc, key_uc, key_dn, key_up = jax.random.split(key, 4)
        d_ctrl, W_dn, log_dc = _condition_slater_frame_on_sites(key_dc, W_dn, self.control_sites)
        u_ctrl, W_up, log_uc = _condition_slater_frame_on_sites(key_uc, W_up, self.control_sites)
        R_dn, R_up = self.spin_rotation_matrices_from_control(d_ctrl, u_ctrl)
        dn = fock_slater.sample_slater_fock(key_dn, R_dn @ W_dn)
        up = fock_slater.sample_slater_fock(key_up, R_up @ W_up)
        return dn.sorted_indices, up.sorted_indices, log_dc + log_uc + dn.log_prob + up.log_prob
