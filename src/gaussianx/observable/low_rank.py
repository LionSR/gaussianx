r"""$\mathcal{O}(N)$ 3-moment pure and thermal Woodbury resolvent of the Bose–Hubbard model (1907.04837).

Linearizes the real-space Bose–Hubbard Gaussian TDVP equations around any homogeneous
$d$-dimensional `BlochBosonGaussian` state (pure $T = 0$ or thermal $T > 0$, superfluid or
normal phase) in a fixed momentum sector $k$ without forming an $N \times N$ matrix.

Formulation:

- Symplectic diagonalization $S_p = \mathrm{diag}(s_p, s_p^{-1})$ ($s_p = u_p + v_p$)
  and unitary rotation $W = \tfrac{1}{\sqrt{2}}\begin{pmatrix} 1 & 1 \\ -i & i \end{pmatrix}$
  decouple the four covariance channels at every momentum pair $(p, k - p)$ into both
  pair-creation poles $\pm(E_p + E_{k-p})$ (weight $\nu_p + \nu_{k-p}$) and thermal Landau
  scattering poles $\pm(E_p - E_{k-p})$ (weight $\nu_{k-p} - \nu_p$, vanishing identically
  at $T = 0$).
- Eliminating the three local onsite interaction moments $(\bar{V}_{xx}, \bar{V}_{pp}, \bar{V}_{xp})$
  together with the two condensate quadratures $(u_x, u_p)$ produces a $5 \times 5$ augmented
  linear system free of spurious bare-condensate poles in $\mathcal{O}(N)$ time and memory.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
import math
from typing import NamedTuple

import numpy as np
import jax
import jax.numpy as jnp
from jax import Array

from .. import solvers
from ..lattice import dispersion_cubic
from ..vqs.bloch_boson import BlochBosonGaussian


@dataclass(frozen=True, slots=True)
class MomentumSector:
    r"""Tag selecting a momentum-$k$ tangent sector for homogeneous `BlochBosonGaussian` states."""

    k: tuple[int, ...]

    def __init__(self, k: int | tuple[int, ...]):
        object.__setattr__(self, "k", (int(k),) if isinstance(k, int) else tuple(int(c) for c in k))


def _normalize_k(k: int | tuple[int, ...] | MomentumSector, shape: tuple[int, ...]) -> tuple[int, ...]:
    if isinstance(k, MomentumSector):
        k_t = k.k
    elif isinstance(k, int):
        k_t = (k,)
    else:
        k_t = tuple(k)
    if len(k_t) != len(shape):
        raise ValueError(f"Momentum tuple {k_t} does not match lattice shape {shape}.")
    return tuple(ki % L for ki, L in zip(k_t, shape))


@partial(jax.jit, static_argnames="shape")
def _partner(values: Array, shape: tuple[int, ...], k: Sequence[int | Array]) -> Array:
    r"""Return the flat array `values` at the partners $q = k - p$ of all momenta $p$."""
    axes = tuple(range(len(shape)))
    return jnp.roll(jnp.flip(values.reshape(shape)), jnp.asarray(k) + 1, axes).ravel()


def _flat_index(k: Sequence[int | Array], shape: tuple[int, ...]) -> Array:
    return jnp.ravel_multi_index(k, shape, mode="wrap")


def bh_probe_fields(
    state: BlochBosonGaussian,
    kind: str,
    k: int | tuple[int, ...] | MomentumSector,
    *,
    J: float = 1.0,
) -> tuple[Array, Array]:
    r"""Return momentum-$k$ quadrature fields `(f_B, F_B)` for standard Bose–Hubbard probes.

    Conventions (for real-space probe $B_k = N^{-1/2} \sum_r e^{i k \cdot r} \hat{O}_r$):

    - `f_B`: shape `(2,)` condensate quadrature field $h_\Delta^B(k)$.
    - `F_B`: shape `(2, 2)` ($p$-independent) or `(N, 2, 2)` covariance quadrature field $h_b^B(p, k - p)$.

    Supported `kind` values:

    - `"density"`: $\hat{n}_k = N^{-1/2} \sum_r e^{i k \cdot r}\, b_r^\dagger b_r$.
    - `"kinetic"`: $\hat{T}_k = N^{-1/2} \sum_p \tfrac{1}{2}\bigl(\varepsilon_0(p) + \varepsilon_0(k - p)\bigr)\, b_{p-k}^\dagger b_p$ (lattice modulation).
    - `"x"`, `"p"`, `"b"`, `"bdag"`: single-particle quadrature and ladder probes.
    """
    shape = state.shape
    k_tuple = _normalize_k(k, shape)
    N = state.n_sites
    x0 = 2.0 * state.beta0 / math.sqrt(N)
    dtype = state.u_k.dtype
    cdtype = jnp.result_type(dtype, 1j)

    if kind == "density":
        f = jnp.array([x0, 0.0], dtype=dtype)
        F = jnp.eye(2, dtype=dtype)
        return f, F
    if kind == "kinetic":
        eps0 = dispersion_cubic(shape, mu=0.0, J=J).astype(dtype)
        eps0_q = _partner(eps0, shape, k_tuple)
        gamma_p = 0.5 * (eps0 + eps0_q)
        k_flat = _flat_index(k_tuple, shape)
        gamma_0 = 0.5 * (eps0[0] + eps0[k_flat])
        f = jnp.array([gamma_0 * x0, 0.0], dtype=dtype)
        F = gamma_p[:, None, None] * jnp.eye(2, dtype=dtype)[None, :, :]
        return f, F
    if kind == "x":
        return jnp.array([2.0, 0.0], dtype=dtype), jnp.zeros((2, 2), dtype=dtype)
    if kind == "p":
        return jnp.array([0.0, 2.0], dtype=dtype), jnp.zeros((2, 2), dtype=dtype)
    if kind == "b":
        return jnp.array([1.0, 1.0j], dtype=cdtype), jnp.zeros((2, 2), dtype=cdtype)
    if kind == "bdag":
        return jnp.array([1.0, -1.0j], dtype=cdtype), jnp.zeros((2, 2), dtype=cdtype)
    raise ValueError(f"Unknown probe kind {kind!r}; expected one of density, kinetic, x, p, b, bdag.")


class _Sector(NamedTuple):
    r"""Pairs of quasiparticles with momenta $p$ and $q = k - p$, and the condensate they couple to.

    `scale` holds the elements $(S_p)_{aa} (S_q)_{bb}$ of the squeezing matrices
    $S_p = \mathrm{diag}(s_p, s_p^{-1})$ with $s_p = u_p + v_p$, so that $S_p F S_q$ is `scale * F`.
    """

    pair_energy: Array  # (N,), E_p + E_q
    pair_weight: Array  # (N,), nu_p + nu_q
    transfer_energy: Array  # (N,), E_p - E_q
    transfer_weight: Array  # (N,), nu_q - nu_p
    scale: Array  # (N, 2, 2)
    U_k: Array  # normal and anomalous part of the mean field at the momentum k
    V_k: Array
    U: Array  # interaction
    x0: Array  # displacement of the quadrature x on each site


def _sector(state: BlochBosonGaussian, U: float | Array, k: Sequence[int | Array]) -> _Sector:
    # A state in double precision can come in while JAX computes in single precision.
    state = jax.tree.map(lambda x: x.astype(jnp.result_type(x)), state)
    dtype = state.u_k.dtype
    s_p = state.u_k + state.v_k
    s_q = _partner(s_p, state.shape, k)
    E_p, E_q = state.E_k, _partner(state.E_k, state.shape, k)
    nu_p, nu_q = state.nu_k, _partner(state.nu_k, state.shape, k)
    # Quasiparticles of equal energy do not scatter: rounding errors of the energies must not give them a weight.
    unequal = jnp.abs(E_p - E_q) > 64 * jnp.finfo(dtype).eps * (E_p + E_q)
    k_flat = _flat_index(k, state.shape)
    return _Sector(
        pair_energy=E_p + E_q,
        pair_weight=nu_p + nu_q,
        transfer_energy=E_p - E_q,
        transfer_weight=jnp.where(unequal, nu_q - nu_p, 0.0),
        scale=jnp.stack([s_p * s_q, s_p / s_q, s_q / s_p, 1.0 / (s_p * s_q)], axis=-1).reshape(-1, 2, 2),
        U_k=state.U_k[k_flat],
        V_k=state.V_k[k_flat],
        U=jnp.asarray(U, dtype=dtype),
        x0=jnp.asarray(2.0 * state.beta0 / math.sqrt(state.n_sites), dtype=dtype),
    )


def _bare_covariance(field: Array, z: Array, sector: _Sector) -> Array:
    r"""Covariance `(..., N, 2, 2)` that a quadrature `field` drives in quasiparticle pairs without interaction.

    A `field` of shape `(..., 1, 2, 2)` is the same for all momenta $p$. In the basis of ladder operators the
    pairs respond in two channels: pair creation with poles at $\pm(E_p + E_q)$ and weight $\nu_p + \nu_q$, and
    scattering of thermal quasiparticles with poles at $\pm(E_p - E_q)$ and weight $\nu_q - \nu_p$.
    """
    xx, xp, px, pp = jnp.moveaxis((field * sector.scale).reshape(*field.shape[:-3], -1, 4), -1, 0)

    def channel(energy, weight, even, odd):
        amplitude = weight / jnp.where(weight == 0.0, 1.0, z * z - energy * energy)
        g, h = energy * amplitude, z * amplitude
        return g * even + 1j * h * odd, h * even + 1j * g * odd

    created, created_odd = channel(sector.pair_energy, sector.pair_weight, xx - pp, xp + px)
    scattered, scattered_odd = channel(sector.transfer_energy, sector.transfer_weight, xx + pp, px - xp)
    response = jnp.stack(
        [
            scattered + created,
            1j * (scattered_odd - created_odd),
            -1j * (scattered_odd + created_odd),
            scattered - created,
        ],
        axis=-1,
    )
    return 0.5 * sector.scale * response.reshape(*response.shape[:-1], 2, 2)


def _local_moments(covariance: Array) -> Array:
    r"""Local moments $(\bar V_{xx}, \bar V_{pp}, \bar V_{xp})$ of covariances `(..., N, 2, 2)`."""
    V = jnp.mean(covariance, axis=-3)
    return jnp.stack([V[..., 0, 0], V[..., 1, 1], 0.5 * (V[..., 0, 1] + V[..., 1, 0])], axis=-1)


def _secular_system(z: Array, sector: _Sector) -> tuple[Array, Array, Array]:
    r"""Return the secular matrix $M_k(z)$, the interaction, and the covariances of its three local fields.

    The unknowns are the two quadratures of the condensate and the three local moments. The interaction
    (`(3, 5)`) turns them into the fields $xx$, $pp$ and $xp + px$ that act on every pair; the covariances
    (`(3, N, 2, 2)`) are the responses of the pairs to these fields.
    """
    U, x0 = sector.U, sector.x0
    local_fields = jnp.array([[[1.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]], x0.dtype)
    covariances = _bare_covariance(local_fields[:, None], z, sector)
    interaction = 0.25 * U * jnp.array(
        [[6.0 * x0, 0.0, 3.0, 1.0, 0.0], [2.0 * x0, 0.0, 1.0, 3.0, 0.0], [0.0, 2.0 * x0, 0.0, 0.0, 2.0]]
    )
    condensate = jnp.array(
        [
            [-1j * z, sector.V_k - sector.U_k, 0.0, 0.0, -0.5 * U * x0],
            [sector.U_k + sector.V_k, -1j * z, 0.75 * U * x0, 0.25 * U * x0, 0.0],
        ]
    )
    moments = jnp.eye(3, 5, 2, dtype=x0.dtype) - _local_moments(covariances).T @ interaction
    return jnp.concatenate([condensate, moments]), interaction, covariances


@partial(jax.jit, static_argnames="batch_size")
def _secular_matrices(z: Array, sector: _Sector, batch_size: int) -> Array:
    return jax.lax.map(lambda w: _secular_system(w, sector)[0], z, batch_size=batch_size)


def bh_secular_matrix(
    state: BlochBosonGaussian,
    U: float | Array,
    k: int | tuple[int, ...] | MomentumSector,
    z: Array,
    *,
    batch_size: int = 16,
) -> Array:
    r"""Return the exact $5 \times 5$ secular matrices $M_k(z)$, of shape `z.shape + (5, 5)`.

    Collective modes satisfy $\det M_k(z) = 0$, without spurious poles of the bare condensate at
    $z = \pm E_k$. The matrix covers the creation of pairs and the scattering of thermal
    quasiparticles. `batch_size` frequencies are evaluated at a time.
    """
    z = jnp.asarray(z, dtype=jnp.result_type(state.u_k.dtype, 1j))
    sector = _sector(state, U, _normalize_k(k, state.shape))
    return _secular_matrices(z.ravel(), sector, batch_size).reshape(*z.shape, 5, 5)


def _secular_determinant(omega: Array, sector: _Sector) -> Array:
    r"""Return $\det M_k(\omega)$, which is real at a real frequency."""
    return jnp.linalg.det(_secular_system(omega + 0j, sector)[0]).real


def _open_interval(lower: Array, upper: Array) -> Array:
    """Grid inside `(lower, upper)`: uniform in the middle, geometric towards the ends, NaN for an empty interval."""
    width = jnp.where(upper > lower, upper - lower, jnp.nan)
    near_lower, near_upper = (
        jnp.geomspace(jnp.minimum(1e-11 * (1.0 + end), 1e-5 * width), 0.1 * width, 22) for end in (lower, upper)
    )
    middle = lower + width * jnp.linspace(0.02, 0.98, 56)
    return jnp.sort(jnp.concatenate([lower + near_lower, middle, upper - near_upper]))


@jax.jit
def _isolated_modes(state: BlochBosonGaussian, U: Array, k: tuple[int, ...]) -> dict[str, Array]:
    sector = _sector(state, U, k)
    pairs = sector.pair_energy
    lower, upper = jnp.min(pairs), jnp.max(pairs)
    # A pure state has no quasiparticles to scatter, apart from rounding errors of the weights.
    thermal = jnp.any(jnp.abs(sector.transfer_weight) > 1e-10)
    landau = jnp.where(thermal, jnp.max(jnp.abs(sector.transfer_energy)), 0.0)

    def lowest_root(grid):
        return solvers.scan_roots(_secular_determinant, grid, sector, max_roots=1, batch_size=5)[0]

    # The Goldstone mode makes the determinant vanish as omega^2 at k = 0: search above its rounding errors.
    goldstone = (state.phase == "superfluid") & jnp.all(jnp.asarray(k) == 0)
    start = jnp.where(goldstone, jnp.maximum(landau, 1e-3 * lower), landau)
    second_pair = jnp.nanmin(jnp.where(pairs > lower + 1e-11 * (1.0 + lower), pairs, jnp.nan))
    # Above the continuum the determinant has no pole and is negative at large frequencies: a sign change is a root.
    beyond = upper + jnp.geomspace(1e-11 * (1.0 + upper), 1e4 * jnp.maximum(U, 1.0), 100)
    below, between, above = jax.vmap(lowest_root)(
        jnp.stack([_open_interval(start, lower), _open_interval(lower, second_pair), beyond])
    )
    return {
        "omega_G": jnp.where(goldstone, 0.0, below),
        "omega_D": above,
        "continuum_min": lower,
        "continuum_max": upper,
        "omega_lowest_positive": jnp.where(jnp.isnan(below), between, below),
    }


def bh_isolated_modes(
    state: BlochBosonGaussian,
    U: float | Array,
    k: int | tuple[int, ...] | MomentumSector,
) -> dict[str, float]:
    r"""Find isolated collective modes of $\det M_k(\omega) = 0$ below and above the two-particle continuum.

    Uses the $5 \times 5$ augmented secular matrix (`bh_secular_matrix`, free of
    bare-condensate poles) with an $\mathcal{O}(N)$ bracketed root search, always in double precision,
    since a mode can lie very close to the continuum.

    Returns a dict in which a mode that does not exist is NaN:

    - `omega_G`: isolated Goldstone / below-continuum mode ($0$ at $k = 0$ in a superfluid). In a thermal state,
      the lowest mode above the scattering of quasiparticles, which ends at $\max_p |E_p - E_{k-p}|$.
    - `omega_D`: isolated doublon bound state above `continuum_max`.
    - `continuum_min`: lower edge $\min_p (E_p + E_{k-p})$ of the two-particle continuum.
    - `continuum_max`: upper edge $\max_p (E_p + E_{k-p})$ of the two-particle continuum.
    - `omega_lowest_positive`: smallest strictly positive mode, below the continuum or else between
      its two lowest pair energies (at $k = 0$ in $(2E_0, 2E_{p_1})$ for Fig. 4 Higgs/continuum gap studies).
    """
    with jax.enable_x64():
        state = jax.tree.map(jnp.float64, state)
        modes = _isolated_modes(state, U, _normalize_k(k, state.shape))
        return {name: float(omega) for name, omega in modes.items()}


def _probe(probe: str | tuple[Array, Array], state: BlochBosonGaussian, k: tuple[int, ...], J: float):
    f, F = bh_probe_fields(state, probe, k, J=J) if isinstance(probe, str) else probe
    dtype = jnp.result_type(state.u_k.dtype, 1j)
    return jnp.asarray(f, dtype=dtype), jnp.asarray(F, dtype=dtype).reshape(-1, 2, 2)


@partial(jax.jit, static_argnames="batch_size")
def _susceptibility(
    z: Array, sector: _Sector, probe_A: tuple[Array, Array], probe_B: tuple[Array, Array], batch_size: int
) -> Array:
    f_A, F_A = probe_A
    f_B, F_B = probe_B

    def chi(w):
        matrix, interaction, covariances = _secular_system(w, sector)
        driven = _bare_covariance(F_B, w, sector)
        source = jnp.concatenate([jnp.stack([f_B[1], -f_B[0]]), _local_moments(driven)])
        moments = jnp.linalg.solve(matrix, source)
        covariance = driven + jnp.tensordot(interaction @ moments, covariances, 1)
        return 0.5 * f_A @ moments[:2] + 0.25 * jnp.mean(jnp.sum(F_A * covariance, axis=(1, 2)))

    return jax.lax.map(chi, z, batch_size=batch_size)


def bh_woodbury_susceptibility(
    state: BlochBosonGaussian,
    U: float | Array,
    k: int | tuple[int, ...] | MomentumSector,
    z: Array,
    *,
    probe_A: str | tuple[Array, Array] = "density",
    probe_B: str | tuple[Array, Array] | None = None,
    J: float = 1.0,
    batch_size: int = 16,
) -> Array:
    r"""Compute exact $\mathcal{O}(N)$ momentum-$k$ linear response $\chi_{A_{-k}, B_k}(z)$ for pure or thermal Bose–Hubbard.

    Matches dense real-space `tangent.linearize(H, state).susceptibility(dA, dB, z)`
    to machine precision ($\sim 10^{-13}$) across all momenta $k$, odd and even $N$,
    arbitrary dimension $d$, $T = 0$ (pair creation), and $T > 0$ (pair creation plus
    thermal Landau scattering). The result has the shape of `z`; `batch_size` frequencies are
    evaluated at a time.

    When `probe_B is None`, evaluates the diagonal susceptibility $\chi_{B_k^\dagger, B_k}(z)$ of the probe
    `probe_A` with $A_{-k} = B_k^\dagger$ (so $f_A = f_B^*$ and $F_A = F_B^*$).
    """
    k = _normalize_k(k, state.shape)
    z = jnp.asarray(z, dtype=jnp.result_type(state.u_k.dtype, 1j))
    A = _probe(probe_A, state, k, J)
    A, B = (jax.tree.map(jnp.conj, A), A) if probe_B is None else (A, _probe(probe_B, state, k, J))
    return _susceptibility(z.ravel(), _sector(state, U, k), A, B, batch_size).reshape(z.shape)


def bh_momentum_matvec(
    state: BlochBosonGaussian,
    U: float | Array,
    k: int | tuple[int, ...] | MomentumSector,
):
    r"""Return exact matrix-free $\mathcal{O}(N)$ generator $K_k(u, V_p) \mapsto (\dot{u}, \dot{V}_p)$ at momentum $k$.

    Acts on `(u, V_p)` with `u` of shape `(2,)` and `V_p` of shape `(N, 2, 2)`.
    Satisfies $K_k(v) = -i\omega v$ for normal modes of frequency $\omega$, and
    $K_0(v_G) = 0$ for the $\mathrm{U}(1)$ Goldstone mode.
    """
    k = _normalize_k(k, state.shape)
    shape = state.shape
    N = state.n_sites
    x0 = 2.0 * state.beta0 / math.sqrt(N)
    U_val = jnp.asarray(U, dtype=state.u_k.dtype)

    h_xx = state.U_k + state.V_k
    h_pp = state.U_k - state.V_k
    g_xx = state.gamma_xx
    g_pp = state.gamma_pp

    h_xx_q = _partner(h_xx, shape, k)
    h_pp_q = _partner(h_pp, shape, k)
    g_xx_q = _partner(g_xx, shape, k)
    g_pp_q = _partner(g_pp, shape, k)
    k_flat = _flat_index(k, shape)
    hk_xx = h_xx[k_flat]
    hk_pp = h_pp[k_flat]

    def matvec(u: Array, V_p: Array) -> tuple[Array, Array]:
        V_bar = jnp.mean(V_p, axis=0)  # (2, 2)
        V_bar_xp = 0.5 * (V_bar[0, 1] + V_bar[1, 0])

        # Condensate EOM: u_dot = σ (h_k u + D_{V_bar} d)
        u_dot_x = hk_pp * u[1] + 0.5 * U_val * x0 * V_bar_xp
        u_dot_p = -(hk_xx * u[0] + 0.25 * U_val * x0 * (3.0 * V_bar[0, 0] + V_bar[1, 1]))
        u_dot = jnp.stack([u_dot_x, u_dot_p])

        # Local total moment A = V_bar + u d^T + d u^T -> D_A
        A_xx = V_bar[0, 0] + 2.0 * x0 * u[0]
        A_pp = V_bar[1, 1]
        A_xp = V_bar_xp + x0 * u[1]
        D_xx = 0.25 * U_val * (3.0 * A_xx + A_pp)
        D_pp = 0.25 * U_val * (A_xx + 3.0 * A_pp)
        D_xp = 0.5 * U_val * A_xp

        # Bare: σ h_p V_p - V_p h_q σ
        # (σ h_p)_{0,1} = h_pp, (σ h_p)_{1,0} = -h_xx; (h_q σ)_{0,1} = h_xx_q, (h_q σ)_{1,0} = -h_pp_q
        Vxx, Vxp, Vpx, Vpp = V_p[:, 0, 0], V_p[:, 0, 1], V_p[:, 1, 0], V_p[:, 1, 1]
        bare_xx = h_pp * Vpx + h_pp_q * Vxp
        bare_xp = h_pp * Vpp - h_xx_q * Vxx
        bare_px = -h_xx * Vxx + h_pp_q * Vpp
        bare_pp = -h_xx * Vxp - h_xx_q * Vpx

        # Feedback: σ D_A G_q - G_p D_A σ
        # (σ D_A) = [[D_xp, D_pp], [-D_xx, -D_xp]], (D_A σ) = [[-D_xp, D_xx], [-D_pp, D_xp]]
        fb_xx = D_xp * (g_xx_q + g_xx)
        fb_xp = D_pp * g_pp_q - D_xx * g_xx
        fb_px = -D_xx * g_xx_q + D_pp * g_pp
        fb_pp = -D_xp * (g_pp_q + g_pp)

        r0 = jnp.stack([bare_xx + fb_xx, bare_xp + fb_xp], axis=-1)
        r1 = jnp.stack([bare_px + fb_px, bare_pp + fb_pp], axis=-1)
        V_dot = jnp.stack([r0, r1], axis=-2)
        return u_dot, V_dot

    return matvec


def bh_goldstone_jordan_chain(state: BlochBosonGaussian, U: float | Array) -> dict[str, Array]:
    r"""Construct the exact $k = 0$ $\mathrm{U}(1)$ Goldstone null mode $v_G$ and its relative residual.

    In a broken-$\mathrm{U}(1)$ superfluid (`beta0 > 0`), infinitesimal global phase rotation produces

    $$
    u_G = (0, x_0), \qquad
    V_{G, p} = \begin{pmatrix} 0 & \gamma_{xx}(p) - \gamma_{pp}(p) \\ \gamma_{xx}(p) - \gamma_{pp}(p) & 0 \end{pmatrix},
    $$

    which obeys $K_0 v_G = 0$ identically (up to machine precision).
    """
    N = state.n_sites
    x0 = 2.0 * state.beta0 / math.sqrt(N)
    dtype = state.u_k.dtype
    u_G = jnp.array([0.0, x0], dtype=dtype)
    diff_g = state.gamma_xx - state.gamma_pp
    z_vec = jnp.zeros_like(diff_g)
    r0 = jnp.stack([z_vec, diff_g], axis=-1)
    r1 = jnp.stack([diff_g, z_vec], axis=-1)
    V_G = jnp.stack([r0, r1], axis=-2)

    k0 = (0,) * len(state.shape)
    matvec = bh_momentum_matvec(state, U, k0)
    du_G, dV_G = matvec(u_G, V_G)
    residual = jnp.maximum(jnp.max(jnp.abs(du_G)), jnp.max(jnp.abs(dV_G)))
    norm = jnp.maximum(jnp.max(jnp.abs(u_G)), jnp.max(jnp.abs(V_G)))
    return {
        "u": u_G,
        "V": V_G,
        "residual": residual / jnp.maximum(norm, 1.0),
    }


@partial(jax.jit, static_argnames="n_moments")
def _survival(
    state: BlochBosonGaussian, U: Array, k: tuple[int, ...], times: Array, bound: Array, n_moments: int
) -> tuple[Array, Array]:
    r"""Survival probability of the quasiparticle $\psi$ at `times`, and its largest Chebyshev moment.

    The moments are $\mu_n = \langle\psi | T_n(i K_k / \Omega) | \psi\rangle_h / \langle\psi | \psi\rangle_h$ for a
    bound $\Omega$ (`bound`) of the frequencies, with $T_n(i K_k / \Omega) \psi = i^n \phi_n$ and
    $\phi_{n+1} = \phi_{n-1} + (2 / \Omega) K_k \phi_n$. Since $\psi$ has no covariance part, only the
    condensate part of $K_k \phi_n$ enters its overlap with $\phi_n$.
    """
    flow = bh_momentum_matvec(state, U, k)
    s_k = (state.u_k + state.v_k)[_flat_index(k, state.shape)]
    u = jnp.stack([s_k + 0j, -1j / s_k])
    quasiparticle = (u, jnp.zeros((state.n_sites, 2, 2), dtype=u.dtype))

    def step(pair, _):
        before, now = pair
        rate = flow(*now)
        after = jax.tree.map(lambda phi, velocity: phi + 2.0 / bound * velocity, before, rate)
        return (now, after), s_k * rate[0][1] - 1j / s_k * rate[0][0]

    before = jax.tree.map(lambda velocity: -velocity / bound, flow(*quasiparticle))
    overlaps = jax.lax.scan(step, (before, quasiparticle), length=n_moments)[1]
    moments = (1j ** (jnp.arange(n_moments) % 4) * overlaps / overlaps[0]).real

    # Gauss-Chebyshev quadrature of the spectral density with these moments
    frequencies = bound * jnp.cos(jnp.pi * (jnp.arange(n_moments) + 0.5) / n_moments)
    weights = 2.0 * jax.scipy.fft.idct(moments)
    batch_size = max(1, min(64, 2**22 // n_moments))
    amplitudes = jax.lax.map(lambda t: jnp.exp(-1j * t * frequencies) @ weights, times.ravel(), batch_size=batch_size)
    return (amplitudes.real**2 + amplitudes.imag**2).reshape(times.shape), jnp.max(jnp.abs(moments))


def bh_beliaev_survival(
    state: BlochBosonGaussian,
    U: float | Array,
    k: int | tuple[int, ...] | MomentumSector,
    t_grid: Array,
) -> Array:
    r"""Exact $\mathcal{O}(N)$ real-time 1-quasiparticle survival probability $W_k(t)$ (1907.04837 Fig. 8).

    Evolves the pure 1-quasiparticle tangent state $|\psi_k(0)\rangle = \delta B_k^{g\dagger} |\psi_g\rangle$,
    whose complex momentum-$k$ displacement coordinates are $u_{1\mathrm{p}} = (s_k, -i / s_k)$ with $V_p = 0$
    ($s_k = u_k + v_k$), under the linearized Gaussian TDVP flow $\exp(K_k t)$ and returns

    $$
    W_k(t) = \left| \frac{\langle \psi_k(0) \mid \exp(K_k t) \mid \psi_k(0) \rangle_h}{\langle \psi_k(0) \mid \psi_k(0) \rangle_h} \right|^2
    $$

    in the exact $K_k$-invariant Hermitian Hessian inner product $h = -\omega K_k$ (Eq. (F24) of arXiv:1907.04837v2).
    The largest frequency $\Omega$ of $i K_k$ is the mode above the continuum, or the upper edge of the
    continuum where this mode is not resolved. With it, about $\Omega t + 10\, (\Omega t)^{1/3}$ Chebyshev
    moments, each from one application of $K_k$, determine $W_k(t)$ up to rounding. The calculation runs in
    double precision, since the rounding error of $\Omega$ grows with the number of moments.
    """
    if not bool(state.is_pure()):
        raise ValueError("bh_beliaev_survival requires a pure (T = 0) BlochBosonGaussian state.")
    k = _normalize_k(k, state.shape)
    modes = bh_isolated_modes(state, U, k)
    margin = math.sqrt(np.finfo(np.float64).eps)
    bound = (1.0 + margin) * np.nanmax([modes["omega_D"], modes["continuum_max"]])
    with jax.enable_x64():
        state, times = jax.tree.map(jnp.float64, state), jnp.asarray(t_grid, dtype=jnp.float64)
        phase = bound * float(jnp.max(jnp.abs(times), initial=0.0))
        # A power of two, so that all momenta share one compiled program
        n_moments = 2 ** math.ceil(math.log2(phase + 12.0 * phase ** (1.0 / 3.0) + 8.0))
        survival, largest_moment = _survival(state, U, k, times, bound, n_moments)
        if not largest_moment < 1.0 + margin:
            raise RuntimeError(f"A frequency of the momentum sector {k} exceeds the bound {bound}.")
    return survival
