"""1D and 2D Lee–Low–Pines (LLP) Fermi polaron models, solvers, RPA, and spectroscopy.

Reusable pure-JAX/NumPy implementation of the non-Gaussian variational formalism
for a mobile impurity in a spinless Fermi sea:

- 1D LLP Fermi polaron (Dolgirev et al., arXiv:2008.02416):
  ``FermiPolaron1D``, ``solve_1d_polaron``, ``rpa_collective_modes_1d``,
  ``evolve_1d_ramsey``, ``pair_correlator_1d``, ``momentum_distribution_1d``,
  and exact McGuire (1965, 1966) Bethe ansatz dispersion benchmarks.
- 2D LLP Fermi polaron in angular-momentum radial channels (Qu et al.,
  arXiv:2209.10998, Eqs. 16–22, 31–34): ``FermiPolaron2DRadial``,
  ``coupling_2d_radial``, ``solve_2d_radial``, ``molecular_wavefunction_radial``,
  ``residue_radial``, and ``evolve_2d_radial_ramsey``.
- 2D LLP Fermi polaron on a Cartesian periodic box at arbitrary total momentum
  ``K_0`` (arXiv:2209.10998, Eqs. 4–14): ``FermiPolaron2DCartesian``,
  ``coupling_2d_cartesian``, and ``solve_2d_cartesian``.

Conventions follow ``NOTATION.md``: ``Γ_{kk'} = ⟨c_k† c_{k'}⟩`` is the
lower-right normal block of ``FermionGaussian.Gamma_f``, and pure Slater states
with orthonormal orbital columns ``X`` (shape ``(N_modes, N_occ)``) satisfy
``Γ = X* Xᵀ``.
"""

from dataclasses import dataclass, field
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from ..gaussian import fermion_overlap, fermions
from ..observable import spectra
from ..vqs.gaussian import FermionGaussian

# Yoshida 4th-order symmetric composition weights for time-reversible 2nd-order steps.
_YOSHIDA_W1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
_YOSHIDA_W0 = 1.0 - 2.0 * _YOSHIDA_W1


# ---------------------------------------------------------------------------
# Common Slater / spectral utilities
# ---------------------------------------------------------------------------


def _as_orbitals_or_density(obj) -> tuple[Array | None, Array | None]:
    """Classify input as (X_orbitals, Gamma_density) or (None, Gamma_density)."""
    if isinstance(obj, FermionGaussian):
        return None, obj.density_matrix
    arr = jnp.asarray(obj)
    if arr.ndim == 2 and arr.shape[0] != arr.shape[1]:
        return arr, None
    return None, arr


def residue(state_or_X, ref_or_X) -> Array:
    """Quasiparticle or molecular overlap squared ``|⟨ref|state⟩|²``.

    Accepts ``FermionGaussian``, square density matrices ``Γ_{kk'} = ⟨c_k† c_{k'}⟩``
    (computing ``det(I + 2 Γ Γ_ref - Γ - Γ_ref)``), or orthonormal orbital
    frames ``X`` of shape ``(N_modes, N_occ)`` (computing ``|det(X_ref† X)|²``
    via ``flowngs.gaussian.fermion_overlap.slater_overlap``).
    """
    X, G = _as_orbitals_or_density(state_or_X)
    Xr, Gr = _as_orbitals_or_density(ref_or_X)
    if X is not None and Xr is not None:
        ov = fermion_overlap.slater_overlap(Xr, X)
        return (ov.conj() * ov).real
    if G is None:
        G = X.conj() @ X.T
    if Gr is None:
        Gr = Xr.conj() @ Xr.T
    eye = jnp.eye(G.shape[-1], dtype=jnp.result_type(G, Gr))
    val = jnp.linalg.det(eye + 2.0 * (G @ Gr) - G - Gr)
    return jnp.maximum(val.real, 0.0)


def broadened_dos(
    omegas: Array,
    grid: Array,
    *,
    width: float = 0.03,
    kind: str = "gaussian",
) -> Array:
    """Evaluate broadened density of states ``ν(ω) = ∑_i δ_η(ω - ω_i)``."""
    w = jnp.asarray(omegas)
    g = jnp.asarray(grid)
    diff = g[:, None] - w[None, :]
    if kind == "gaussian":
        return jnp.sum(jnp.exp(-0.5 * (diff / width) ** 2), axis=1) / (
            math.sqrt(2.0 * math.pi) * width
        )
    if kind == "lorentzian":
        return jnp.sum(width / (diff**2 + width**2), axis=1) / math.pi
    raise ValueError(f"Unknown broadening kind {kind!r}; use 'gaussian' or 'lorentzian'.")


def ramsey_spectrum(
    S: Array,
    dt: float,
    *,
    eta: float = 0.02,
    omega_grid: Array | None = None,
    n_fft: int | None = None,
) -> tuple[Array, Array]:
    """Compute absorption spectrum ``A(ω) = (1/π) Re ∫₀ᵀ dt e^{(iω - η)t} S(t)``.

    When ``omega_grid`` is ``None``, delegates directly to
    ``flowngs.observable.spectra.retarded`` so ``A(ω) = -Im G_R(ω) / π``.
    When an explicit ``omega_grid`` is supplied, evaluates the exact trapezoid
    rule on that grid.
    """
    if omega_grid is None:
        omega, G_R = spectra.retarded(S, dt, eta=eta, n_fft=n_fft)
        return omega, -G_R.imag / math.pi
    S_arr = jnp.asarray(S)
    m = S_arr.shape[-1]
    t = dt * jnp.arange(m, dtype=jnp.float64)
    weights = jnp.exp(-eta * t).at[0].multiply(0.5).at[-1].multiply(0.5)
    w = jnp.asarray(omega_grid, dtype=jnp.float64)
    # Chunked/direct quadrature over omega_grid
    kernel = jnp.exp(1j * w[:, None] * t[None, :])
    A = (dt / math.pi) * jnp.real(kernel @ (S_arr * weights))
    return w, A


def _chol_retract(Y: Array) -> Array:
    """Fast BLAS-3 orthonormal retraction ``Y L^{-T}`` where ``L Lᵀ = Yᵀ Y`` (real)."""
    G = Y.T @ Y
    L = jnp.linalg.cholesky(0.5 * (G + G.T))
    return jax.lax.linalg.triangular_solve(L, Y.T, left_side=True, lower=True).T


def _cayley_woodbury(
    d_stat: Array, W: Array, beta: float, dt: float, X: Array
) -> Array:
    """Apply exact coupled Cayley transform of ``diag(d_stat) - beta W W†`` to ``X``.

    Solves ``(I + i (dt/2) H) X_new = (I - i (dt/2) H) X`` in ``O(N_modes r² + r³)``
    via Sherman–Morrison–Woodbury, preserving ``X† X = I`` to machine precision
    for arbitrary stiffness in ``d_stat`` and ``W``.
    """
    half_dt = 0.5 * dt
    inv_a = 1.0 / (1.0 + 1j * half_dt * d_stat)
    WX = W.conj().T @ X
    Y = (1.0 - 1j * half_dt * d_stat)[:, None] * X + (1j * half_dt * beta) * (W @ WX)
    Z = inv_a[:, None] * Y
    AW = inv_a[:, None] * W
    r = W.shape[1]
    M = (-1j / (half_dt * beta)) * jnp.eye(r, dtype=W.dtype) - W.conj().T @ AW
    sol = jnp.linalg.solve(M, W.conj().T @ Z)
    return Z + AW @ sol


# ---------------------------------------------------------------------------
# 1. 1D LLP Fermi Polaron (arXiv:2008.02416) & Exact McGuire Bethe Ansatz
# ---------------------------------------------------------------------------


def plasmon_1d_dispersion(Q_over_kF: Array | np.ndarray) -> np.ndarray:
    """Free 1D Fermi-sea plasmon dispersion ``E_p(Q)/E_F = 2(Q/k_F) - (Q/k_F)²``."""
    q = np.asarray(Q_over_kF, dtype=np.float64)
    # Fold modulo 2 k_F for convenience on [0, 2]
    qf = np.mod(q, 2.0)
    return 2.0 * qf - qf**2


def _mcguire_I0(lam: float, c: float) -> float:
    """``(1/π) ∫_{-1}^{1} arctan((k - λ)/c) dk``."""

    def F(u: float) -> float:
        return u * math.atan(u) - 0.5 * math.log(1.0 + u * u)

    return (c / math.pi) * (F((1.0 - lam) / c) - F((-1.0 - lam) / c))


def _mcguire_I1(lam: float, c: float) -> float:
    """``(2/π) ∫_{-1}^{1} k arctan((k - λ)/c) dk``."""

    def G(u: float) -> float:
        f = u * math.atan(u) - 0.5 * math.log(1.0 + u * u)
        return lam * f + 0.5 * c * ((u * u + 1.0) * math.atan(u) - u)

    return (2.0 * c / math.pi) * (G((1.0 - lam) / c) - G((-1.0 - lam) / c))


def mcguire_1d_ground_energy(gamma: float) -> float:
    """Exact McGuire (1965, 1966) 1D ground-state energy ``(E_GS(0) - E_FS)/E_F`` at ``M = m``.

    Uses ``γ = π m g / k_F`` (so ``c/k_F = m g / (2 k_F) = γ / (2π)``).
    """
    if abs(gamma) < 1e-14:
        return 0.0
    c = abs(gamma) / (2.0 * math.pi)
    if gamma > 0.0:
        return 1.0 - _mcguire_I1(0.0, c)
    return -2.0 * c * c - 1.0 + _mcguire_I1(0.0, c)


def mcguire_1d_dispersion(
    Q_over_kF: Array | np.ndarray, gamma: float
) -> np.ndarray:
    """Exact McGuire (1965, 1966) 1D magnon dispersion ``E_m(Q)/E_F`` at ``M = m``.

    Returns ``(E_GS(Q) - E_GS(0)) / E_F`` in the thermodynamic limit ``N → ∞``
    for both repulsive (``γ > 0``) and attractive (``γ < 0``) contact
    interactions with ``γ = π m g / k_F``. Pure NumPy (bisection inversion of
    the exact closed-form parametric rapidity relations).
    """
    q_in = np.asarray(Q_over_kF, dtype=np.float64)
    scalar = q_in.ndim == 0
    q_arr = np.atleast_1d(q_in)
    # 2k_F-periodic and symmetric around Q = k_F: fold into [0, 1].
    q_mod = np.mod(np.abs(q_arr), 2.0)
    q_fold = np.where(q_mod <= 1.0, q_mod, 2.0 - q_mod)

    if abs(gamma) < 1e-14:
        out = q_fold**2
        return float(out[0]) if scalar else out

    c = abs(gamma) / (2.0 * math.pi)
    E0 = mcguire_1d_ground_energy(gamma)
    out = np.empty_like(q_fold)

    if gamma > 0.0:
        # Q(λ)/k_F = -I0(λ, c) increases monotonically from 0 (λ=0) to 1 (λ→∞).
        for idx, q in enumerate(q_fold):
            if q <= 1e-14:
                out[idx] = 0.0
            elif q >= 1.0 - 1e-13:
                out[idx] = 1.0 - E0
            else:
                lo, hi = 0.0, 1.0
                while -_mcguire_I0(hi, c) < q:
                    hi *= 2.0
                    if hi > 1e10:
                        break
                for _ in range(90):
                    mid = 0.5 * (lo + hi)
                    if -_mcguire_I0(mid, c) < q:
                        lo = mid
                    else:
                        hi = mid
                lam = 0.5 * (lo + hi)
                out[idx] = (1.0 - _mcguire_I1(lam, c)) - E0
    else:
        # Attractive bound state: Q(λ)/k_F = 2λ + I0(λ, c) increases monotonically from 0 (λ=0)
        # and reaches Q = k_F at finite λ* (producing the cusp at Q = k_F!).
        for idx, q in enumerate(q_fold):
            if q <= 1e-14:
                out[idx] = 0.0
            else:
                lo, hi = 0.0, 1.0
                while 2.0 * hi + _mcguire_I0(hi, c) < q:
                    hi *= 2.0
                for _ in range(90):
                    mid = 0.5 * (lo + hi)
                    if 2.0 * mid + _mcguire_I0(mid, c) < q:
                        lo = mid
                    else:
                        hi = mid
                lam = 0.5 * (lo + hi)
                E_lam = 2.0 * (lam * lam - c * c) - 1.0 + _mcguire_I1(lam, c)
                out[idx] = E_lam - E0

    return float(out[0]) if scalar else out


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class FermiPolaron1D:
    """1D Lee–Low–Pines Fermi polaron Hamiltonian ``H_Q`` (arXiv:2008.02416, Eq. 1).

    Compatible with ``FermionGaussian`` (via ``sector = "fermion"`` and
    ``energy(state)`` using exact Wick contractions), dense density matrices
    ``Γ_{kk'} = ⟨c_k† c_{k'}⟩``, and ``O(N_sp N²)`` orthonormal orbital frames.
    Set ``inv_M = 0.0`` (i.e. ``M = math.inf``) for the static-impurity limit.
    """

    k: Array
    L: Array | float
    m: Array | float
    inv_M: Array | float
    g: Array | float
    Q: Array | float
    N: int = field(metadata={"static": True})
    sector: str = field(default="fermion", metadata={"static": True})

    @classmethod
    def ring(
        cls,
        N: int,
        gamma: float,
        *,
        M: float = 1.0,
        m: float = 1.0,
        k_F: float = math.pi / 2.0,
        lam_mult: float = 5.0,
        Q: float = 0.0,
    ) -> "FermiPolaron1D":
        """Construct 1D ring with PBC ``k_n = (2π/L) n``, ``|k_n| ≤ Λ``, ``L = π N / k_F``.

        Dimensionless coupling is ``γ = π m g / k_F`` (arXiv:2008.02416, Sec. II).
        Pass ``M = math.inf`` for an infinitely heavy static impurity.
        """
        L = math.pi * N / k_F
        g = gamma * k_F / (math.pi * m)
        n_max = int(math.floor(lam_mult * k_F * L / (2.0 * math.pi) + 1e-12))
        ns = np.arange(-n_max, n_max + 1, dtype=np.float64)
        k = jnp.asarray((2.0 * math.pi / L) * ns, dtype=jnp.float64)
        inv_M = 0.0 if math.isinf(M) else 1.0 / M
        return cls(
            k=k,
            L=float(L),
            m=float(m),
            inv_M=float(inv_M),
            g=float(g),
            Q=float(Q),
            N=int(N),
        )

    def with_Q(self, Q: float | Array) -> "FermiPolaron1D":
        """Return a copy of this Hamiltonian at total momentum ``Q``."""
        return FermiPolaron1D(
            k=self.k,
            L=self.L,
            m=self.m,
            inv_M=self.inv_M,
            g=self.g,
            Q=Q,
            N=self.N,
        )

    def with_g(self, g: float | Array) -> "FermiPolaron1D":
        """Return a copy of this Hamiltonian with bare coupling ``g``."""
        return FermiPolaron1D(
            k=self.k,
            L=self.L,
            m=self.m,
            inv_M=self.inv_M,
            g=g,
            Q=self.Q,
            N=self.N,
        )

    @property
    def n_modes(self) -> int:
        return int(self.k.shape[0])

    @property
    def k_F(self) -> float:
        return math.pi * self.N / float(self.L)

    @property
    def E_F(self) -> float:
        return self.k_F**2 / (2.0 * float(self.m))

    @property
    def t_F(self) -> float:
        return 1.0 / self.E_F

    @property
    def fermi_sea_indices(self) -> np.ndarray:
        k_np = np.asarray(self.k)
        return np.sort(np.argsort(np.abs(k_np))[: self.N])

    def fermi_sea_orbitals(self, *, dtype=jnp.float64) -> Array:
        """Orthonormal ``(N_sp, N)`` Slater frame of the filled Fermi sea."""
        idx = self.fermi_sea_indices
        return jnp.zeros((self.n_modes, self.N), dtype=dtype).at[
            idx, jnp.arange(self.N)
        ].set(1.0)

    def fermi_sea_density(self, *, dtype=jnp.float64) -> Array:
        """Diagonal ``(N_sp, N_sp)`` Fermi-sea density matrix ``Γ_FS``."""
        idx = self.fermi_sea_indices
        diag = jnp.zeros(self.n_modes, dtype=dtype).at[idx].set(1.0)
        return jnp.diag(diag)

    def fermi_sea_state(self, *, dtype=jnp.float64) -> FermionGaussian:
        """``FermionGaussian`` state of the unperturbed Fermi sea."""
        return FermionGaussian.from_density(self.fermi_sea_density(dtype=dtype))

    @property
    def E_FS(self) -> float:
        k_fs = np.asarray(self.k)[self.fermi_sea_indices]
        return float(np.sum(k_fs**2 / (2.0 * float(self.m))))

    def energy(self, state_or_Gamma) -> Array:
        """Exact Wick expectation value ``⟨H_Q⟩`` on ``FermionGaussian`` or ``Γ``.

        For ``FermionGaussian``, uses ``fermions.density_correlations`` so
        anomalous pairing terms (if present) are included exactly and JAX AD
        yields the exact particle–hole odd Nambu field ``h_f``.
        """
        if isinstance(state_or_Gamma, FermionGaussian):
            G = state_or_Gamma.Gamma_f
            rho = state_or_Gamma.density_matrix
            n, D = fermions.density_correlations(G)
            Pf = jnp.dot(self.k, n)
            E_kin = jnp.sum((self.k**2 / (2.0 * self.m)) * n)
            E_int = (self.g / self.L) * jnp.sum(rho).real
            E_rec = 0.5 * self.inv_M * ((self.Q - Pf) ** 2 + self.k @ D @ self.k)
            return E_kin + E_int + E_rec

        Gamma = jnp.asarray(state_or_Gamma)
        n = jnp.diag(Gamma).real
        Pf = jnp.dot(self.k, n)
        diag_e = (
            self.k**2 / (2.0 * self.m)
            + 0.5 * self.inv_M * self.k**2
            - self.inv_M * self.Q * self.k
        )
        E_one = jnp.sum(diag_e * n) + (self.g / self.L) * jnp.sum(Gamma).real
        kk = self.k[:, None] * self.k[None, :]
        # Exact Wick exchange: - (1/2M) ∑ kk' Γ_{kk'} Γ_{k'k} (real on Hermitian Γ)
        E_ex = -0.5 * self.inv_M * jnp.sum(kk * Gamma * Gamma.T).real
        return E_one + E_ex + 0.5 * self.inv_M * (Pf**2 + self.Q**2)

    def energy_orbitals(self, X: Array) -> Array:
        """``O(N_sp N²)`` energy ``E[Γ = X* Xᵀ]`` on orthonormal orbitals ``X``."""
        n = jnp.sum(jnp.abs(X) ** 2, axis=1)
        Pf = jnp.dot(self.k, n)
        sumX = jnp.sum(X, axis=0)
        diag_e = (
            self.k**2 / (2.0 * self.m)
            + 0.5 * self.inv_M * self.k**2
            - self.inv_M * self.Q * self.k
        )
        E_kin = jnp.sum(diag_e * n)
        E_int = (self.g / self.L) * jnp.sum(jnp.abs(sumX) ** 2)
        M_k = X.conj().T @ (self.k[:, None] * X)
        E_ex = -0.5 * self.inv_M * jnp.sum(jnp.abs(M_k) ** 2)
        return (E_kin + E_int + E_ex + 0.5 * self.inv_M * (Pf**2 + self.Q**2)).real

    def hartree_fock(self, Gamma: Array) -> Array:
        """Mean-field matrix ``h_{kk'} = ∂E/∂Γ_{k'k}`` (arXiv:2008.02416, Eq. 4)."""
        n = jnp.diag(Gamma).real
        Pf = jnp.dot(self.k, n)
        diag = (
            self.k**2 / (2.0 * self.m)
            + 0.5 * self.inv_M * self.k**2
            + self.inv_M * self.k * (Pf - self.Q)
        )
        kk = self.k[:, None] * self.k[None, :]
        return jnp.diag(diag) + (self.g / self.L) - self.inv_M * kk * Gamma

    def apply_hartree_fock(self, X: Array) -> Array:
        """``O(N_sp N²)`` action ``h*[Γ] X`` where ``Γ = X* Xᵀ``."""
        n = jnp.sum(jnp.abs(X) ** 2, axis=1)
        Pf = jnp.dot(self.k, n)
        diag = (
            self.k**2 / (2.0 * self.m)
            + 0.5 * self.inv_M * self.k**2
            + self.inv_M * self.k * (Pf - self.Q)
        )
        sumX = jnp.sum(X, axis=0)
        M_k = X.conj().T @ (self.k[:, None] * X)
        return (
            diag[:, None] * X
            + (self.g / self.L) * sumX[None, :]
            - self.inv_M * self.k[:, None] * (X @ M_k)
        )

    def imaginary_time_rhs(self, Gamma: Array) -> Array:
        """Imaginary-time EOM ``d_τ Γ = 2 Γ h Γ - {h, Γ}`` (Eq. 3)."""
        h = self.hartree_fock(Gamma)
        return 2.0 * (Gamma @ h @ Gamma) - (h @ Gamma + Gamma @ h)

    def real_time_rhs(self, Gamma: Array) -> Array:
        """Real-time EOM ``d_t Γ = i [h, Γ]`` (Eq. 6)."""
        h = self.hartree_fock(Gamma)
        return 1j * (h @ Gamma - Gamma @ h)


class Polaron1DSolution(NamedTuple):
    """Converged 1D LLP Fermi polaron ground state."""

    X: Array
    Gamma: Array
    state: FermionGaussian
    energy: float
    E_rel: float
    P_f: float
    residue: float
    residual: float
    iters: int


@jax.jit(static_argnames=("max_iter",))
def _solve_1d_rcg_kernel(
    k: Array,
    L: float,
    m: float,
    inv_M: float,
    g: float,
    Q: float,
    X0: Array,
    tol: float,
    max_iter: int,
):
    """JIT-compiled canonical-preconditioned Grassmannian RCG for 1D real Slater GS."""
    d_kin = k**2 / (2.0 * m) + 0.5 * inv_M * k**2
    # Scale floor using Fermi energy estimate from N occupied modes
    kF_est = math.pi * X0.shape[1] / L
    EF_est = kF_est**2 / (2.0 * m)

    def energy_and_hX(X):
        n = jnp.sum(X * X, axis=1)
        Pf = jnp.dot(k, n)
        sumX = jnp.sum(X, axis=0)
        diag_e = d_kin - inv_M * Q * k
        M_k = X.T @ (k[:, None] * X)
        E = (
            jnp.sum(diag_e * n)
            + (g / L) * jnp.sum(sumX * sumX)
            - 0.5 * inv_M * jnp.sum(M_k * M_k)
            + 0.5 * inv_M * (Pf**2 + Q**2)
        )
        diag_h = d_kin + inv_M * k * (Pf - Q)
        HX = (
            diag_h[:, None] * X
            + (g / L) * sumX[None, :]
            - inv_M * k[:, None] * (X @ M_k)
        )
        return E, HX, Pf

    def pg(X, HX, Pf):
        S = X.T @ HX
        S = 0.5 * (S + S.T)
        eps, V = jnp.linalg.eigh(S)
        Xv = X @ V
        HXv = HX @ V
        Gv = HXv - Xv * eps[None, :]
        d_eff = d_kin + inv_M * k * (Pf - Q)
        PGv = Gv / jnp.maximum(d_eff[:, None] - eps[None, :], 0.25 * EF_est)
        PGv = PGv - Xv @ (Xv.T @ PGv)
        return Gv @ V.T, PGv @ V.T

    def body(carry):
        X, G_p, PG_p, D_p, E_c, dE_prev, it = carry
        _, HX, Pf = energy_and_hX(X)
        G, PG = pg(X, HX, Pf)
        num = jnp.sum(PG * (G - G_p))
        den = jnp.sum(PG_p * G_p) + 1e-30
        beta = jnp.where(it % 25 == 0, 0.0, jnp.maximum(0.0, num / den))
        D_tr = D_p - X @ (X.T @ D_p)
        D = -PG + beta * D_tr
        g0 = jnp.sum(G * D)
        D = jnp.where(g0 < 0.0, D, -PG)
        g0 = jnp.where(g0 < 0.0, g0, jnp.sum(G * (-PG)))
        slope = jnp.minimum(2.0 * g0, -1e-30)

        def ls_cond(ls):
            a, _, En, tries = ls
            return (En > E_c + 1e-4 * a * slope) & (tries < 10)

        def ls_body(ls):
            a, _, _, tries = ls
            an = 0.5 * a
            Xn = _chol_retract(X + an * D)
            En, _, _ = energy_and_hX(Xn)
            return (an, Xn, En, tries + 1)

        X1 = _chol_retract(X + 1.0 * D)
        E1, HX1, _ = energy_and_hX(X1)
        # In the asymptotic quadratic basin (|slope| near float64 roundoff), E1 - E_c
        # hits machine-epsilon noise; use the exact gradient secant step along D instead.
        G1 = HX1 - X1 @ (X1.T @ HX1)
        g1 = jnp.sum(G1 * D)
        a_sec = jnp.where(g1 > g0 + 1e-30, jnp.clip(-g0 / (g1 - g0), 0.05, 2.0), 0.5)
        asymp = jnp.abs(slope) <= 1e-11 * (1.0 + jnp.abs(E_c))

        def do_secant(_):
            Xs = _chol_retract(X + a_sec * D)
            Es, _, _ = energy_and_hX(Xs)
            return Xs, Es

        def do_armijo(_):
            _, Xa, Ea, _ = jax.lax.while_loop(ls_cond, ls_body, (1.0, X1, E1, 0))
            return Xa, Ea

        Xn, En = jax.lax.cond(
            asymp & (E1 > E_c + 1e-4 * slope), do_secant, do_armijo, None
        )
        return (Xn, G, PG, D, En, jnp.abs(En - E_c), it + 1)

    def cond(carry):
        _, G, _, _, E_c, dE_prev, it = carry
        res = jnp.max(jnp.abs(G))
        # Converged if gradient < tol, OR (for benchmark tol >= 1e-9, energy stationary to 1e-13)
        e_done = (
            (tol >= 1e-9)
            & (it > 8)
            & (dE_prev <= 1e-13 * (1.0 + jnp.abs(E_c)))
            & (res < 1e-5)
        )
        return (it < max_iter) & (res > tol) & (~e_done)

    E0, HX0, Pf0 = energy_and_hX(X0)
    G0, PG0 = pg(X0, HX0, Pf0)
    return jax.lax.while_loop(
        cond, body, (X0, G0, PG0, jnp.zeros_like(X0), E0, jnp.asarray(1.0), 0)
    )


def solve_1d_polaron(
    H: FermiPolaron1D,
    *,
    X_init: Array | None = None,
    tol: float = 1e-11,
    max_iter: int = 1200,
    multi_seed: bool = False,
) -> Polaron1DSolution:
    """Solve for the 1D LLP Fermi polaron ground state at momentum ``H.Q``."""
    X_fs = H.fermi_sea_orbitals(dtype=jnp.float64)
    if X_init is None:
        seeds = [X_fs]
        if multi_seed and abs(float(H.Q)) > 0.5 * H.k_F:
            idx = H.fermi_sea_indices
            shift = 1 if float(H.Q) > 0 else -1
            shifted = np.clip(idx + shift, 0, H.n_modes - 1)
            if len(np.unique(shifted)) == H.N:
                seeds.append(
                    jnp.zeros((H.n_modes, H.N), dtype=jnp.float64)
                    .at[shifted, jnp.arange(H.N)]
                    .set(1.0)
                )
    else:
        seeds = [jnp.asarray(X_init, dtype=jnp.float64)]

    best = None
    for seed in seeds:
        Xs, Gs, _, _, Es, _, its = _solve_1d_rcg_kernel(
            H.k,
            float(H.L),
            float(H.m),
            float(H.inv_M),
            float(H.g),
            float(H.Q),
            seed,
            float(tol),
            int(max_iter),
        )
        E_val = float(Es)
        if best is None or E_val < best[3]:
            best = (Xs, Gs, int(its), E_val)

    Xs, Gs, its, E_val = best
    Gamma = Xs @ Xs.T
    P_f = float(jnp.dot(H.k, jnp.sum(Xs * Xs, axis=1)))
    R = float(residue(Xs, X_fs))
    res = float(jnp.max(jnp.abs(Gs)))
    return Polaron1DSolution(
        X=Xs,
        Gamma=Gamma,
        state=FermionGaussian.from_density(Gamma),
        energy=E_val,
        E_rel=E_val - H.E_FS,
        P_f=P_f,
        residue=R,
        residual=res,
        iters=its,
    )


def rpa_collective_modes_1d(
    H: FermiPolaron1D,
    Gamma_or_X,
    *,
    max_empty: int | None = None,
) -> np.ndarray:
    """Exact linearized collective-mode RPA spectrum (arXiv:2008.02416, Eq. 9).

    Diagonalizes the mean-field Hamiltonian ``h_Q`` and partitions its eigenbasis
    strictly by the occupation eigenvalues of ``Γ_Q`` (``diag(U† Γ_Q U) > 0.5``),
    which properly handles exchange-inverted local minima at ``M > m``.
    Returns ascending positive collective-mode frequencies ``ω_i`` (in energy units).
    """
    X, G = _as_orbitals_or_density(Gamma_or_X)
    if G is None:
        G = X.conj() @ X.T
    G_np = np.asarray(G, dtype=np.float64)
    k_np = np.asarray(H.k, dtype=np.float64)
    h_np = np.asarray(H.hartree_fock(jnp.asarray(G_np)), dtype=np.float64)
    h_np = 0.5 * (h_np + h_np.T)

    evals, U = np.linalg.eigh(h_np)
    occ_weights = np.einsum("ij,jk,ik->i", U.T, G_np, U.T)
    # occ_weights[i] = u_i^T G u_i
    occ_idx = np.where(occ_weights > 0.5)[0]
    emp_idx = np.where(occ_weights <= 0.5)[0]
    if max_empty is not None and len(emp_idx) > max_empty:
        emp_idx = emp_idx[:max_empty]

    U_occ = U[:, occ_idx]
    U_emp = U[:, emp_idx]
    h22 = evals[occ_idx]
    h11 = evals[emp_idx]
    M_emp, N_occ = len(emp_idx), len(occ_idx)
    dim = M_emp * N_occ

    diag_term = (h11[:, None] - h22[None, :]).ravel()
    inv_M = float(H.inv_M)
    if inv_M == 0.0:
        return np.sort(diag_term)

    P11 = U_emp.T @ (k_np[:, None] * U_emp)
    P22 = U_occ.T @ (k_np[:, None] * U_occ)
    P12 = U_emp.T @ (k_np[:, None] * U_occ)

    kron_term = inv_M * np.kron(P11, P22)
    exch_term = inv_M * np.einsum("ad,cb->abcd", P12, P12).reshape(dim, dim)
    p12_vec = P12.ravel()
    rank1_term = (2.0 * inv_M) * np.outer(p12_vec, p12_vec)

    M_plus = np.diag(diag_term) + rank1_term - kron_term - exch_term
    M_minus = np.diag(diag_term) - kron_term + exch_term
    M_plus = 0.5 * (M_plus + M_plus.T)
    M_minus = 0.5 * (M_minus + M_minus.T)

    # Symmetric positive-definite Cholesky reduction whenever M_minus > 0
    try:
        L_chol = np.linalg.cholesky(M_minus)
        w2 = np.linalg.eigvalsh(L_chol.T @ M_plus @ L_chol)
        return np.sort(np.sqrt(np.maximum(w2, 0.0)))
    except np.linalg.LinAlgError:
        w2 = np.linalg.eigvals(M_minus @ M_plus)
        w = np.sqrt(w2.astype(np.complex128))
        return np.sort(np.abs(w.real))


def pair_correlator_1d(
    Gamma_or_X, k: Array, L: float, N: int, x_grid: Array
) -> Array:
    """Real-space impurity–fermion pair correlator ``G_2(x) = (L/N) ⟨c_x† c_x⟩``."""
    X, G = _as_orbitals_or_density(Gamma_or_X)
    k_arr = jnp.asarray(k)
    x_arr = jnp.asarray(x_grid)
    phase = jnp.exp(1j * x_arr[:, None] * k_arr[None, :])  # (Nx, N_sp)
    if X is not None:
        # Γ = X* Xᵀ ⇒ ⟨c_x† c_x⟩ = (1/L) ∑_a |∑_k e^{i k x} X_{ka}|²
        amp = phase @ X
        return jnp.sum(jnp.abs(amp) ** 2, axis=1) / float(N)
    # Dense fallback: (1/N) ∑_{k,k'} e^{-i(k - k')x} Γ_{kk'}
    # = (1/N) ∑_k (e^{-i k x}) (Γ e^{i k' x})_k
    return jnp.einsum("xk,kl,xl->x", phase.conj(), G, phase).real / float(N)


def momentum_distribution_1d(
    Gamma_or_X,
    k: Array,
    Q: float,
    L: float,
    *,
    n_quad: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Lab-frame impurity momentum distribution ``n_k(Q)`` (arXiv:2008.02416, Eq. A2).

    Evaluates ``n_k(Q) = ∫₀^L (dx/L) e^{i(k-Q)x} det[(e^{i K x} - I) Γ_Q + I]``
    using Sylvester's determinant identity ``det(Xᵀ e^{i K x} X*)`` in ``O(N³)``
    per quadrature point and exact FFT over the periodic interval ``[0, L)``.
    Returns ``(k_lab, n_k)`` sorted ascending in ``k_lab`` on the ring momentum grid.
    """
    X, G = _as_orbitals_or_density(Gamma_or_X)
    k_np = np.asarray(k, dtype=np.float64)
    n_modes = len(k_np)
    if X is None:
        G_np = np.asarray(G)
        evals, evecs = np.linalg.eigh(0.5 * (G_np + G_np.conj().T))
        X_np = evecs[:, evals > 0.5].conj()
    else:
        X_np = np.asarray(X)

    if n_quad is None:
        # Must resolve up to ±2 Λ with no aliasing
        n_quad = max(256, 2 * n_modes)
    xs = np.linspace(0.0, L, n_quad, endpoint=False)

    # Vectorized O(N^3) Sylvester determinant over x_j via JAX vmap
    k_j = jnp.asarray(k_np)
    X_j = jnp.asarray(X_np, dtype=jnp.complex128)
    xs_j = jnp.asarray(xs)

    @jax.jit
    def det_curve(x_arr):
        def one(x):
            eikx = jnp.exp(1j * k_j * x)
            M = X_j.T @ (eikx[:, None] * X_j.conj())
            return jnp.linalg.det(M)

        return jax.vmap(one)(x_arr)

    char_fn = np.asarray(det_curve(xs_j))  # C(x) = <exp(i P_f x)>, strictly L-periodic!
    # Evaluating on the exact shifted lab-frame grid k_m = Q + (2π/L) m avoids
    # Gibbs aliasing whenever Q is not an integer multiple of 2π/L:
    #   n_{k_m}(Q) = (1/M) ∑_j exp(i (k_m - Q) x_j) C(x_j) = ifft(C)[m] = <δ_{P_f, -2π m / L}>.
    m_vals = np.fft.fftshift(np.fft.fftfreq(n_quad, d=1.0 / n_quad))
    k_lab = Q + (2.0 * np.pi / L) * m_vals
    n_k = np.fft.fftshift(np.fft.ifft(char_fn)).real
    return k_lab, n_k


class Ramsey1DResult(NamedTuple):
    """Real-time 1D Ramsey interferometry trajectory and diagnostics."""

    t: np.ndarray
    S: np.ndarray
    X_final: Array
    theta_final: float
    energy_start: float
    energy_end: float
    energy_drift: float
    unitarity_error: float


@jax.jit(static_argnames=("n_steps", "n_fp", "is_static"))
def _evolve_1d_ramsey_kernel(
    k_j: Array,
    diag_stat_j: Array,
    inv_M: float,
    g_over_L: float,
    Q: float,
    X_init: Array,
    sub_dts: Array,
    *,
    n_steps: int,
    n_fp: int,
    is_static: bool,
):
    """Module-level JIT kernel for 1D average-density Woodbury Ramsey evolution."""
    n_modes, N_occ = X_init.shape
    ones_j = jnp.ones((n_modes, 1), dtype=jnp.complex128)
    weights = jnp.concatenate(
        [
            jnp.array([g_over_L], dtype=jnp.float64),
            jnp.full((2 * N_occ,), -0.5 * inv_M, dtype=jnp.float64),
        ]
    )
    r = 2 * N_occ + 1
    eye_r = jnp.eye(r, dtype=jnp.complex128)
    eye_N = jnp.eye(N_occ, dtype=jnp.complex128)

    def energy_and_dth(X):
        n = jnp.sum(jnp.abs(X) ** 2, axis=1)
        Pf = jnp.dot(k_j, n)
        sumX = jnp.sum(X, axis=0)
        M_k = X.conj().T @ (k_j[:, None] * X)
        E_one = jnp.sum(diag_stat_j * n) + g_over_L * jnp.sum(jnp.abs(sumX) ** 2)
        E_quad = 0.5 * inv_M * (Pf**2 - jnp.sum(jnp.abs(M_k) ** 2))
        E = (E_one + E_quad + 0.5 * inv_M * Q**2).real
        dth = (-E_quad + 0.5 * inv_M * Q**2).real
        return E, dth

    def substep(X, th, h):
        half = 0.5 * h
        if is_static:
            inv_a = 1.0 / (1.0 + 1j * half * diag_stat_j)
            c = 1j * half * g_over_L
            sumX = jnp.sum(X, axis=0)
            Y = (1.0 - 1j * half * diag_stat_j)[:, None] * X - c * sumX[None, :]
            Z = inv_a[:, None] * Y
            denom = 1.0 + c * jnp.sum(inv_a)
            X_n = Z - (c / denom) * inv_a[:, None] * jnp.sum(Z, axis=0)[None, :]
            return X_n, th

        na = jnp.sum(jnp.abs(X) ** 2, axis=1)
        Pf_a = jnp.dot(k_j, na)
        kX_a = k_j[:, None] * X
        c_vec = 1j * half * weights

        def fp_body(_, X_b):
            nb = jnp.sum(jnp.abs(X_b) ** 2, axis=1)
            Pf = 0.5 * (Pf_a + jnp.dot(k_j, nb))
            d = diag_stat_j + inv_M * Pf * k_j
            inv_a = 1.0 / (1.0 + 1j * half * d)
            W = jnp.concatenate([ones_j, kX_a, k_j[:, None] * X_b], axis=1)
            WX = W.conj().T @ X
            Y = (1.0 - 1j * half * d)[:, None] * X - (1j * half) * (
                W @ (weights[:, None] * WX)
            )
            Z = inv_a[:, None] * Y
            AW = inv_a[:, None] * W
            M = eye_r + c_vec[:, None] * (W.conj().T @ AW)
            rhs = c_vec[:, None] * (W.conj().T @ Z)
            sol = jnp.linalg.solve(M, rhs)
            return Z - AW @ sol

        X_n = jax.lax.fori_loop(0, n_fp + 1, fp_body, X)
        _, dth_0 = energy_and_dth(X)
        _, dth_1 = energy_and_dth(X_n)
        return X_n, th + 0.5 * h * (dth_0 + dth_1)

    def scan_step(carry, _):
        def sub_body(j, st):
            return substep(st[0], st[1], sub_dts[j])

        X, th = jax.lax.fori_loop(0, sub_dts.shape[0], sub_body, carry)
        det_ov = jnp.linalg.det(X_init.conj().T @ X)
        return (X, th), (th, det_ov)

    (Xf, thf), (ths, dets) = jax.lax.scan(
        scan_step,
        (X_init, jnp.asarray(0.0, dtype=jnp.float64)),
        None,
        length=n_steps,
    )
    E_s, _ = energy_and_dth(X_init)
    E_e, _ = energy_and_dth(Xf)
    u_err = jnp.max(jnp.abs(Xf.conj().T @ Xf - eye_N))
    return ths, dets, Xf, thf, E_s, E_e, u_err


def evolve_1d_ramsey(
    H: FermiPolaron1D,
    X0_or_Gamma0,
    dt: float,
    n_steps: int,
    *,
    E_ref: float | None = None,
    order: int = 4,
    n_fp: int = 6,
) -> Ramsey1DResult:
    """Real-time unitary Ramsey evolution for 1D LLP polaron (arXiv:2008.02416, Eqs. 5 & 11).

    Evolves ``i ∂_t X = h*[Γ] X`` and ``∂_t θ = E[Γ] - Tr(h Γ)`` using
    average-density coupled Woodbury implicit midpoint (``order=2``) or Yoshida
    4th-order Woodbury composition (``order=4``). Preserves ``X† X = I`` to
    ``~1e-13`` and conserves total energy to ``< 1e-10``.
    """
    X0, G0 = _as_orbitals_or_density(X0_or_Gamma0)
    if X0 is None:
        G_np = np.asarray(G0)
        evals, evecs = np.linalg.eigh(0.5 * (G_np + G_np.conj().T))
        X0 = jnp.asarray(evecs[:, evals > 0.5].conj(), dtype=jnp.complex128)
    else:
        X0 = jnp.asarray(X0, dtype=jnp.complex128)

    k_np = np.asarray(H.k, dtype=np.float64)
    m, inv_M, g, L, Q = float(H.m), float(H.inv_M), float(H.g), float(H.L), float(H.Q)
    diag_stat = k_np**2 / (2.0 * m) + 0.5 * inv_M * k_np**2 - inv_M * Q * k_np
    k_j = jnp.asarray(k_np, dtype=jnp.float64)
    diag_stat_j = jnp.asarray(diag_stat, dtype=jnp.float64)

    if order == 4:
        sub_dts = jnp.asarray(
            [_YOSHIDA_W1 * dt, _YOSHIDA_W0 * dt, _YOSHIDA_W1 * dt], dtype=jnp.float64
        )
    elif order == 2:
        sub_dts = jnp.asarray([dt], dtype=jnp.float64)
    else:
        raise ValueError("order must be 2 or 4.")

    ths, dets, Xf, thf, E_s, E_e, u_err = _evolve_1d_ramsey_kernel(
        k_j,
        diag_stat_j,
        inv_M,
        g / L,
        Q,
        X0,
        sub_dts,
        n_steps=int(n_steps),
        n_fp=int(n_fp),
        is_static=(inv_M == 0.0),
    )
    if E_ref is None:
        E_ref = float(H.with_g(0.0).energy_orbitals(X0))
    ts = np.arange(1, n_steps + 1, dtype=np.float64) * dt
    S_pos = np.exp(-1j * (np.asarray(ths) - E_ref * ts)) * np.asarray(dets)
    S = np.concatenate([[1.0 + 0.0j], S_pos])
    t_full = np.concatenate([[0.0], ts])
    return Ramsey1DResult(
        t=t_full,
        S=S,
        X_final=Xf,
        theta_final=float(thf),
        energy_start=float(E_s),
        energy_end=float(E_e),
        energy_drift=abs(float(E_e) - float(E_s)),
        unitarity_error=float(u_err),
    )


# ---------------------------------------------------------------------------
# 2. 2D LLP Fermi Polaron — Radial Angular-Momentum Reduction (arXiv:2209.10998)
# ---------------------------------------------------------------------------


def coupling_2d_radial(p_grid: Array, dp: float, E_B: float, m_r: float) -> float:
    """Exact 2D radial Lippmann–Schwinger renormalized coupling ``g``.

    ``1/g = -(δ_p / 2π) ∑_{p < k_Λ} p / (E_B + p² / (2 m_r))``.
    Guarantees that the 2-body s-wave Hamiltonian has exact bound eigenvalue ``-E_B``.
    """
    p = np.asarray(p_grid, dtype=np.float64)
    inv_g = -(dp / (2.0 * math.pi)) * float(np.sum(p / (E_B + p**2 / (2.0 * m_r))))
    return 1.0 / inv_g


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class FermiPolaron2DRadial:
    """2D LLP Fermi polaron at ``K_0 = 0`` in angular-momentum channels (arXiv:2209.10998).

    Active channels are ``n ∈ {-n_Λ, …, +n_Λ}``, with ``|n| > n_Λ`` frozen at the
    unperturbed Fermi sea ``Γ^n_{pp'} = δ_{pp'} θ(k_F - p)`` (Eqs. 16–22).
    Uses the exact minus sign ``-1/(2 m_imp)`` on the inter-channel exchange term
    in ``E_0`` so ``∂E_0/∂Γ^n_{pp'} = H^n_{pp'}`` identically.
    """

    p: Array
    dp: float = field(metadata={"static": True})
    m_b: float = field(metadata={"static": True})
    m_imp: float = field(metadata={"static": True})
    k_F: float = field(metadata={"static": True})
    n_lam: int = field(metadata={"static": True})
    N_F: int = field(metadata={"static": True})
    g: Array | float
    E_B: Array | float

    @classmethod
    def from_scattering(
        cls,
        inv_kFa: float,
        *,
        m_imp: float = 1.0,
        m_b: float = 1.0,
        k_F: float = 1.0,
        dp_over_kF: float = 1.0 / 20.0,
        k_lam_over_kF: float = 20.0,
        n_lam: int = 8,
    ) -> "FermiPolaron2DRadial":
        """Build 2D radial model from dimensionless ``(k_F a_2D)^{-1}`` on midpoint grid."""
        m_r = m_b * m_imp / (m_b + m_imp)
        dp = dp_over_kF * k_F
        N_p = int(round(k_lam_over_kF / dp_over_kF))
        p_np = (np.arange(N_p, dtype=np.float64) + 0.5) * dp
        N_F = int(np.sum(p_np < k_F))
        E_B = (inv_kFa * k_F) ** 2 / (2.0 * m_r)
        g = coupling_2d_radial(p_np, dp, E_B, m_r)
        return cls(
            p=jnp.asarray(p_np, dtype=jnp.float64),
            dp=float(dp),
            m_b=float(m_b),
            m_imp=float(m_imp),
            k_F=float(k_F),
            n_lam=int(n_lam),
            N_F=int(N_F),
            g=float(g),
            E_B=float(E_B),
        )

    def with_scattering(self, inv_kFa: float) -> "FermiPolaron2DRadial":
        """Return a copy at a new ``(k_F a_2D)^{-1}`` reusing the exact radial grid."""
        E_B = (inv_kFa * self.k_F) ** 2 / (2.0 * self.m_r)
        g = coupling_2d_radial(self.p, self.dp, E_B, self.m_r)
        return FermiPolaron2DRadial(
            p=self.p,
            dp=self.dp,
            m_b=self.m_b,
            m_imp=self.m_imp,
            k_F=self.k_F,
            n_lam=self.n_lam,
            N_F=self.N_F,
            g=float(g),
            E_B=float(E_B),
        )

    @property
    def n_p(self) -> int:
        return int(self.p.shape[0])

    @property
    def m_r(self) -> float:
        return self.m_b * self.m_imp / (self.m_b + self.m_imp)

    @property
    def E_F(self) -> float:
        return self.k_F**2 / (2.0 * self.m_b)

    @property
    def E_FS_ref(self) -> float:
        """Exact active-region Fermi-sea reference energy ``E_0^{(g=0)}[Γ_FS]``."""
        p_occ = np.asarray(self.p)[: self.N_F]
        E_kin = (2 * self.n_lam + 1) * float(np.sum(p_occ**2 / (2.0 * self.m_r)))
        E_ex = -(2 * self.n_lam + 2) / (2.0 * self.m_imp) * float(np.sum(p_occ**2))
        return E_kin + E_ex

    def fermi_sea_orbitals(self, extra_n0: int = 0, *, dtype=jnp.float64) -> tuple[Array, Array]:
        """Return ``(X0, X_rest)`` with ``N_F + extra_n0`` modes in ``n=0`` and ``N_F`` in ``n=1..n_Λ``."""
        N_p, N_F = self.n_p, self.N_F
        X_fs = jnp.zeros((N_p, N_F), dtype=dtype).at[
            jnp.arange(N_F), jnp.arange(N_F)
        ].set(1.0)
        X0 = jnp.zeros((N_p, N_F + extra_n0), dtype=dtype).at[
            jnp.arange(N_F + extra_n0), jnp.arange(N_F + extra_n0)
        ].set(1.0)
        Xr = jnp.broadcast_to(X_fs[None], (self.n_lam, N_p, N_F))
        return X0, Xr

    def energy(self, Gammas: Array) -> Array:
        """Full active-channel energy functional ``E_0`` (arXiv:2209.10998, Eq. 22).

        ``Gammas`` has shape ``(2*n_lam + 1, N_p, N_p)`` indexed by ``idx = n + n_lam``.
        Boundary channels ``±(n_lam + 1)`` are frozen at ``Γ_FS = diag(1_{p < k_F})``.
        """
        n_lam = self.n_lam
        diag_kin = self.p**2 / (2.0 * self.m_r)
        sqrt_p = jnp.sqrt(self.p)
        pp = self.p[:, None] * self.p[None, :]
        G_fs = jnp.diag(
            jnp.where(jnp.arange(self.n_p) < self.N_F, 1.0, 0.0).astype(Gammas.dtype)
        )
        E_kin = jnp.sum(diag_kin[None, :] * jnp.diagonal(Gammas, axis1=1, axis2=2))
        E_int = (self.g * self.dp / (2.0 * math.pi)) * jnp.sum(
            (sqrt_p[:, None] * sqrt_p[None, :]) * Gammas[n_lam]
        )
        # All 2*n_lam + 2 bonds touching active channels:
        E_ex = -(0.5 / self.m_imp) * jnp.sum(pp * G_fs * Gammas[0].T)
        E_ex = E_ex - (0.5 / self.m_imp) * jnp.sum(
            pp[None, :, :] * Gammas[:-1] * jnp.swapaxes(Gammas[1:], -1, -2)
        )
        E_ex = E_ex - (0.5 / self.m_imp) * jnp.sum(pp * Gammas[-1] * G_fs.T)
        return (E_kin + E_int + E_ex).real

    def hartree_fock(self, Gammas: Array) -> Array:
        """Channel mean-field Hamiltonians ``H^n_{pp'}`` (arXiv:2209.10998, Eq. 19).

        Returns shape ``(2*n_lam + 1, N_p, N_p)`` satisfying
        ``H^n_{pp'} = ∂E_0 / ∂Γ^n_{pp'}`` identically.
        """
        n_lam = self.n_lam
        diag_kin = self.p**2 / (2.0 * self.m_r)
        sqrt_p = jnp.sqrt(self.p)
        pp = self.p[:, None] * self.p[None, :]
        G_fs = jnp.diag(
            jnp.where(jnp.arange(self.n_p) < self.N_F, 1.0, 0.0).astype(Gammas.dtype)
        )
        # Pad left and right with G_fs
        padded = jnp.concatenate([G_fs[None], Gammas, G_fs[None]], axis=0)
        neighbors = padded[:-2] + padded[2:]  # Γ^{n-1} + Γ^{n+1}
        H = jnp.broadcast_to(jnp.diag(diag_kin)[None], Gammas.shape) - (
            0.5 / self.m_imp
        ) * pp[None, :, :] * jnp.swapaxes(neighbors, -1, -2)
        contact = (self.g * self.dp / (2.0 * math.pi)) * (
            sqrt_p[:, None] * sqrt_p[None, :]
        )
        return H.at[n_lam].add(contact)

    def energy_orbitals(self, X0: Array, Xr: Array) -> Array:
        """``O(n_Λ N_p N_F²)`` energy on symmetric radial orbitals ``(X0, X_{1..n_Λ})``."""
        diag_kin = self.p**2 / (2.0 * self.m_r)
        sqrt_p = jnp.sqrt(self.p)
        n0 = jnp.sum(jnp.abs(X0) ** 2, axis=1)
        nr = jnp.sum(jnp.abs(Xr) ** 2, axis=2)
        E_kin = jnp.sum(diag_kin * n0) + 2.0 * jnp.sum(diag_kin[None, :] * nr)
        v0 = jnp.sum(sqrt_p[:, None] * X0, axis=0)
        E_int = (self.g * self.dp / (2.0 * math.pi)) * jnp.sum(jnp.abs(v0) ** 2)

        pXr = self.p[None, :, None] * Xr
        A01 = pXr[0].conj().T @ X0
        E_ex = -(1.0 / self.m_imp) * jnp.sum(jnp.abs(A01) ** 2)
        if self.n_lam > 1:
            A_int = jnp.einsum("nji,njk->nik", pXr[1:].conj(), Xr[:-1])
            E_ex = E_ex - (1.0 / self.m_imp) * jnp.sum(jnp.abs(A_int) ** 2)
        Ab = self.p[: self.N_F, None] * Xr[-1, : self.N_F, :]
        E_ex = E_ex - (1.0 / self.m_imp) * jnp.sum(jnp.abs(Ab) ** 2)
        return (E_kin + E_int + E_ex).real


class Polaron2DRadialSolution(NamedTuple):
    """Converged 2D radial polaronic or molecular ground state."""

    X0: Array
    Xr: Array
    energy: float
    E_shift: float
    E_shifted_plus_EB_over_EF: float
    residual: float
    iters: int


@jax.jit(static_argnames=("n_lam", "N_F", "m_b", "m_imp", "dp", "k_F", "max_iter"))
def _solve_2d_radial_kernel(
    p: Array,
    g: Array,
    X0_init: Array,
    Xr_init: Array,
    tol: float,
    *,
    n_lam: int,
    N_F: int,
    m_b: float,
    m_imp: float,
    dp: float,
    k_F: float,
    max_iter: int,
):
    """Canonical-preconditioned Grassmannian RCG for 2D radial LLP polaron/molecule."""
    m_r = m_b * m_imp / (m_b + m_imp)
    EF = k_F**2 / (2.0 * m_b)
    diag_kin = p**2 / (2.0 * m_r)
    sqrt_p = jnp.sqrt(p)
    c_g = g * dp / (2.0 * math.pi)
    d_eff = diag_kin - jnp.where(p < k_F, p**2 / m_imp, 0.0)

    def energy_and_hX(X0, Xr):
        n0 = jnp.sum(X0 * X0, axis=1)
        v0 = jnp.sum(sqrt_p[:, None] * X0, axis=0)
        nr = jnp.sum(Xr * Xr, axis=2)
        E_kin = jnp.sum(diag_kin * n0) + 2.0 * jnp.sum(diag_kin[None, :] * nr)
        E_int = c_g * jnp.sum(v0 * v0)
        pX0 = p[:, None] * X0
        pXr = p[None, :, None] * Xr
        M01 = X0.T @ pXr[0]
        E_ex = -(1.0 / m_imp) * jnp.sum(M01 * M01)
        H0X0 = (
            diag_kin[:, None] * X0
            + c_g * sqrt_p[:, None] * v0[None, :]
            - (1.0 / m_imp) * (pXr[0] @ M01.T)
        )
        Mb = Xr[-1, :N_F, :] * p[:N_F, None]
        E_ex = E_ex - (1.0 / m_imp) * jnp.sum(Mb * Mb)
        right_last = jnp.zeros_like(Xr[-1]).at[:N_F, :].set(
            (p[:N_F] ** 2)[:, None] * Xr[-1, :N_F, :]
        )
        if n_lam > 1:
            M_int = jnp.einsum("nji,njk->nik", Xr[:-1], pXr[1:])
            E_ex = E_ex - (1.0 / m_imp) * jnp.sum(M_int * M_int)
            left_all = jnp.concatenate(
                [(pX0 @ M01)[None], jnp.einsum("nij,njk->nik", pXr[:-1], M_int)],
                axis=0,
            )
            right_all = jnp.concatenate(
                [jnp.einsum("nij,nkj->nik", pXr[1:], M_int), right_last[None]], axis=0
            )
        else:
            left_all = (pX0 @ M01)[None]
            right_all = right_last[None]
        HrXr = diag_kin[None, :, None] * Xr - (0.5 / m_imp) * (left_all + right_all)
        return E_kin + E_int + E_ex, H0X0, HrXr

    def precond_grad(X0, Xr, H0X0, HrXr):
        def one(X, HX):
            S = X.T @ HX
            S = 0.5 * (S + S.T)
            eps, V = jnp.linalg.eigh(S)
            Xv = X @ V
            HXv = HX @ V
            Gv = HXv - Xv * eps[None, :]
            PGv = Gv / jnp.maximum(d_eff[:, None] - eps[None, :], 0.15 * EF)
            PGv = PGv - Xv @ (Xv.T @ PGv)
            return Gv @ V.T, PGv @ V.T

        G0, PG0 = one(X0, H0X0)
        Gr, PGr = jax.vmap(one)(Xr, HrXr)
        return G0, Gr, PG0, PGr

    def body(carry):
        X0, Xr, G0_p, Gr_p, PG0_p, PGr_p, D0_p, Dr_p, E_c, dE_prev, it = carry
        _, H0X0, HrXr = energy_and_hX(X0, Xr)
        G0, Gr, PG0, PGr = precond_grad(X0, Xr, H0X0, HrXr)
        num = jnp.sum(PG0 * (G0 - G0_p)) + 2.0 * jnp.sum(PGr * (Gr - Gr_p))
        den = jnp.sum(PG0_p * G0_p) + 2.0 * jnp.sum(PGr_p * Gr_p) + 1e-30
        beta = jnp.where(it % 25 == 0, 0.0, jnp.maximum(0.0, num / den))
        D0_tr = D0_p - X0 @ (X0.T @ D0_p)
        Dr_tr = Dr_p - jnp.einsum(
            "nij,njk->nik", Xr, jnp.einsum("nji,njk->nik", Xr, Dr_p)
        )
        D0 = -PG0 + beta * D0_tr
        Dr = -PGr + beta * Dr_tr
        g0 = jnp.sum(G0 * D0) + 2.0 * jnp.sum(Gr * Dr)
        D0 = jnp.where(g0 < 0.0, D0, -PG0)
        Dr = jnp.where(g0 < 0.0, Dr, -PGr)
        g0 = jnp.where(g0 < 0.0, g0, -(jnp.sum(G0 * PG0) + 2.0 * jnp.sum(Gr * PGr)))
        slope = jnp.minimum(2.0 * g0, -1e-30)

        def retract_full(a):
            X0n = _chol_retract(X0 + a * D0)
            Xrn = jax.vmap(_chol_retract)(Xr + a * Dr)
            En, H0n, Hrn = energy_and_hX(X0n, Xrn)
            return X0n, Xrn, En, H0n, Hrn

        def ls_cond(ls):
            a, _, _, En, tries = ls
            return (En > E_c + 1e-4 * a * slope) & (tries < 12)

        def ls_body(ls):
            a, _, _, _, tries = ls
            an = 0.5 * a
            X0n, Xrn, En, _, _ = retract_full(an)
            return (an, X0n, Xrn, En, tries + 1)

        X01, Xr1, E1, H01, Hr1 = retract_full(1.0)
        G01 = H01 - X01 @ (X01.T @ H01)
        Gr1 = Hr1 - jnp.einsum(
            "nij,njk->nik", Xr1, jnp.einsum("nji,njk->nik", Xr1, Hr1)
        )
        g1 = jnp.sum(G01 * D0) + 2.0 * jnp.sum(Gr1 * Dr)
        a_sec = jnp.where(g1 > g0 + 1e-30, jnp.clip(-g0 / (g1 - g0), 0.05, 2.0), 0.5)
        asymp = jnp.abs(slope) <= 1e-11 * (1.0 + jnp.abs(E_c))

        def do_secant(_):
            X0s, Xrs, Es, _, _ = retract_full(a_sec)
            return X0s, Xrs, Es

        def do_armijo(_):
            _, X0a, Xra, Ea, _ = jax.lax.while_loop(
                ls_cond, ls_body, (1.0, X01, Xr1, E1, 0)
            )
            return X0a, Xra, Ea

        X0n, Xrn, En = jax.lax.cond(
            asymp & (E1 > E_c + 1e-4 * slope), do_secant, do_armijo, None
        )
        return (X0n, Xrn, G0, Gr, PG0, PGr, D0, Dr, En, jnp.abs(En - E_c), it + 1)

    def cond(carry):
        _, _, G0, Gr, _, _, _, _, E_c, dE_prev, it = carry
        res = jnp.maximum(jnp.max(jnp.abs(G0)), jnp.max(jnp.abs(Gr)))
        e_done = (
            (tol >= 1e-9)
            & (it > 8)
            & (dE_prev <= 1e-13 * (1.0 + jnp.abs(E_c)))
            & (res < 1e-5)
        )
        return (it < max_iter) & (res > tol) & (~e_done)

    E0, H0X0, HrXr = energy_and_hX(X0_init, Xr_init)
    G0, Gr, PG0, PGr = precond_grad(X0_init, Xr_init, H0X0, HrXr)
    return jax.lax.while_loop(
        cond,
        body,
        (
            X0_init,
            Xr_init,
            G0,
            Gr,
            PG0,
            PGr,
            jnp.zeros_like(X0_init),
            jnp.zeros_like(Xr_init),
            E0,
            jnp.asarray(1.0),
            0,
        ),
    )


def solve_2d_radial(
    H: FermiPolaron2DRadial,
    extra_n0: int = 0,
    *,
    X0_init: Array | None = None,
    Xr_init: Array | None = None,
    tol: float = 1e-9,
    max_iter: int = 250,
) -> Polaron2DRadialSolution:
    """Solve 2D radial polaronic (``extra_n0=0``) or molecular (``extra_n0=1``) ground state."""
    if X0_init is None or Xr_init is None:
        X0_d, Xr_d = H.fermi_sea_orbitals(extra_n0=extra_n0, dtype=jnp.float64)
        X0_init = X0_d if X0_init is None else X0_init
        Xr_init = Xr_d if Xr_init is None else Xr_init

    X0s, Xrs, G0s, Grs, _, _, _, _, Es, _, its = _solve_2d_radial_kernel(
        H.p,
        jnp.asarray(H.g, dtype=jnp.float64),
        jnp.asarray(X0_init, dtype=jnp.float64),
        jnp.asarray(Xr_init, dtype=jnp.float64),
        float(tol),
        n_lam=H.n_lam,
        N_F=H.N_F,
        m_b=H.m_b,
        m_imp=H.m_imp,
        dp=H.dp,
        k_F=H.k_F,
        max_iter=int(max_iter),
    )
    res = float(jnp.maximum(jnp.max(jnp.abs(G0s)), jnp.max(jnp.abs(Grs))))
    E_val = float(Es)
    E_shift = E_val - H.E_FS_ref - extra_n0 * H.E_F
    return Polaron2DRadialSolution(
        X0=X0s,
        Xr=Xrs,
        energy=E_val,
        E_shift=E_shift,
        E_shifted_plus_EB_over_EF=(E_shift + float(H.E_B)) / H.E_F,
        residual=res,
        iters=int(its),
    )


def molecular_wavefunction_radial(
    H: FermiPolaron2DRadial,
    *,
    kind: str = "B",
    inv_kFa_X: float = 4.0,
    inv_kFa: float | None = None,
) -> tuple[Array, Array]:
    """Build radial Gaussian molecular reference ``|Ψ̄_B⟩`` or Yosida ``|Ψ̄_M⟩`` (Eqs. 32–34).

    Returns orthonormal orbital frames ``(X0_ref, Xr_ref)`` with ``N_F + 1``
    orbitals in ``n = 0`` (the Fermi sea plus the radial s-wave pair orbital
    supported on ``p > k_F``) and ``N_F`` Fermi-sea orbitals in ``n = 1..n_Λ``.
    """
    p_np = np.asarray(H.p, dtype=np.float64)
    out_mask = np.arange(H.n_p) >= H.N_F
    if kind == "B":
        aX_inv = inv_kFa_X * H.k_F
        raw = np.where(out_mask, np.sqrt(p_np) / (aX_inv**2 + p_np**2), 0.0)
    elif kind == "M":
        if inv_kFa is None:
            a2d_inv = math.sqrt(2.0 * H.m_r * float(H.E_B))
        else:
            a2d_inv = inv_kFa * H.k_F
        denom = p_np**2 + a2d_inv**2 - H.k_F**2
        # Guard against denominator touching zero for very small (k_F a_2D)^{-1} < 1
        raw = np.where(out_mask, np.sqrt(p_np) / np.maximum(denom, 1e-12), 0.0)
    else:
        raise ValueError(f"Unknown molecular wavefunction kind {kind!r}; use 'B' or 'M'.")
    psi = raw / np.linalg.norm(raw)
    X_fs, Xr_fs = H.fermi_sea_orbitals(extra_n0=0, dtype=jnp.float64)
    X0_ref = jnp.asarray(np.column_stack([np.asarray(X_fs), psi]), dtype=jnp.float64)
    return X0_ref, Xr_fs


def residue_radial(X0: Array, Xr: Array, X0_ref: Array, Xr_ref: Array) -> float:
    """Overlap squared ``|⟨ref|state⟩|²`` across all radial channels ``|n| ≤ n_Λ``."""
    z0 = residue(X0, X0_ref)
    # Channels n = 1..n_lam each appear twice (±n)
    zr = jnp.prod(
        jax.vmap(lambda a, b: jnp.abs(jnp.linalg.det(b.conj().T @ a)) ** 4)(Xr, Xr_ref)
    )
    return float(z0 * zr)


class Ramsey2DRadialResult(NamedTuple):
    """Real-time 2D radial Ramsey / molecular RF evolution result."""

    t: np.ndarray
    S: np.ndarray
    X0_final: Array
    Xr_final: Array
    energy_start: float
    energy_end: float
    energy_drift: float
    unitarity_error: float
    density_r: np.ndarray | None = None


@jax.jit(static_argnames=("n_steps", "n_fp", "n_lam", "compute_rho"))
def _evolve_2d_radial_ramsey_kernel(
    p_j: Array,
    eps0_j: Array,
    U0_j: Array,
    pU0_j: Array,
    diag_r: Array,
    inv_m_imp: float,
    X0_i: Array,
    Xr_i: Array,
    sub_dts: Array,
    J0_eig: Array,
    Jr_j: Array,
    *,
    n_steps: int,
    n_fp: int,
    n_lam: int,
    compute_rho: bool,
):
    """Module-level JIT kernel for 2D radial average-density Woodbury evolution."""
    N0 = X0_i.shape[1]
    N_F = Xr_i.shape[2]
    eye_N0 = jnp.eye(N0, dtype=jnp.complex128)
    eye_NF = jnp.eye(N_F, dtype=jnp.complex128)

    def dth_and_energy(X0_e, Xr):
        pXr = p_j[None, :, None] * Xr
        Q1 = U0_j.T @ pXr[0]
        A01 = Q1.conj().T @ X0_e
        E_ex_int = -inv_m_imp * jnp.sum(jnp.abs(A01) ** 2)
        if n_lam > 1:
            A_int = jnp.einsum("nji,njk->nik", pXr[1:].conj(), Xr[:-1])
            E_ex_int = E_ex_int - inv_m_imp * jnp.sum(jnp.abs(A_int) ** 2)
        E0_stat = jnp.sum(eps0_j[:, None] * (jnp.abs(X0_e) ** 2))
        Er_stat = 2.0 * jnp.sum(diag_r[:, :, None] * (jnp.abs(Xr) ** 2))
        return (-E_ex_int).real, (E0_stat + Er_stat + E_ex_int).real

    def substep(X0, Xr, th, h):
        # Precompute current-step half-density factors once across all n_fp iterations
        pXr_a = p_j[None, :, None] * Xr
        Q1_a = U0_j.T @ pXr_a[0]
        pX0_a = pU0_j @ X0

        def fp_body(_, pair):
            X0_b, Xr_b = pair
            pXr_b = p_j[None, :, None] * Xr_b
            Q1 = jnp.concatenate([Q1_a, U0_j.T @ pXr_b[0]], axis=1)
            X0_new = _cayley_woodbury(eps0_j, Q1, 0.5 * inv_m_imp, h, X0)
            pX0_b = pU0_j @ X0_b
            if n_lam == 1:
                W1 = jnp.concatenate([pX0_a, pX0_b], axis=1)
                X1_new = _cayley_woodbury(diag_r[0], W1, 0.25 * inv_m_imp, h, Xr[0])
                return X0_new, X1_new[None]
            W1 = jnp.concatenate([pX0_a, pX0_b, pXr_a[1], pXr_b[1]], axis=1)
            X1_new = _cayley_woodbury(diag_r[0], W1, 0.25 * inv_m_imp, h, Xr[0])
            if n_lam > 2:
                W_mid = jnp.concatenate(
                    [pXr_a[:-2], pXr_b[:-2], pXr_a[2:], pXr_b[2:]], axis=2
                )
                X_mid_new = jax.vmap(
                    lambda d, W, X: _cayley_woodbury(d, W, 0.25 * inv_m_imp, h, X)
                )(diag_r[1:-1], W_mid, Xr[1:-1])
            else:
                X_mid_new = Xr[1:1]
            W_last = jnp.concatenate([pXr_a[-2], pXr_b[-2]], axis=1)
            X_last_new = _cayley_woodbury(
                diag_r[-1], W_last, 0.25 * inv_m_imp, h, Xr[-1]
            )
            Xr_new = jnp.concatenate([X1_new[None], X_mid_new, X_last_new[None]], axis=0)
            return X0_new, Xr_new

        X0_n, Xr_n = jax.lax.fori_loop(0, n_fp + 1, fp_body, (X0, Xr))
        dth_0, _ = dth_and_energy(X0, Xr)
        dth_1, _ = dth_and_energy(X0_n, Xr_n)
        return X0_n, Xr_n, th + 0.5 * h * (dth_0 + dth_1)

    def scan_step(carry, _):
        def sub_body(j, st):
            return substep(st[0], st[1], st[2], sub_dts[j])

        X0, Xr, th = jax.lax.fori_loop(0, sub_dts.shape[0], sub_body, carry)
        d0 = jnp.linalg.det(X0_i.conj().T @ X0)
        dr = jnp.prod(
            jax.vmap(lambda a, b: jnp.linalg.det(a.conj().T @ b) ** 2)(Xr_i, Xr)
        )
        if compute_rho:
            amp0 = J0_eig @ X0
            ampr = jnp.einsum("nrp,npa->nra", Jr_j, Xr)
            rho = jnp.sum(jnp.abs(amp0) ** 2, axis=1) + 2.0 * jnp.sum(
                jnp.abs(ampr) ** 2, axis=(0, 2)
            )
        else:
            rho = jnp.zeros((), dtype=jnp.float64)
        return (X0, Xr, th), (th, d0 * dr, rho)

    (X0f, Xrf, _), (ths, dets, rhos) = jax.lax.scan(
        scan_step,
        (X0_i, Xr_i, jnp.asarray(0.0, dtype=jnp.float64)),
        None,
        length=n_steps,
    )
    _, Es = dth_and_energy(X0_i, Xr_i)
    _, Ee = dth_and_energy(X0f, Xrf)
    u0 = jnp.max(jnp.abs(X0f.conj().T @ X0f - eye_N0))
    ur = jnp.max(
        jnp.abs(jnp.einsum("nji,njk->nik", Xrf.conj(), Xrf) - eye_NF[None])
    )
    return ths, dets, rhos, X0f, Xrf, Es, Ee, jnp.maximum(u0, ur)


def evolve_2d_radial_ramsey(
    H: FermiPolaron2DRadial,
    X0_init: Array,
    Xr_init: Array,
    dt: float,
    n_steps: int,
    *,
    extra_n0: int = 0,
    order: int = 4,
    n_fp: int = 6,
    r_grid: Array | None = None,
    density_stride: int = 1,
) -> Ramsey2DRadialResult:
    """Unitary real-time 2D radial evolution via coupled Woodbury midpoint (order 2 or 4).

    Works in the exact eigenbasis of the static two-body s-wave operator
    ``H_0^{stat} = diag(p²/2m_r) + (g δ_p / 2π) √p √pᵀ`` so the tightly bound
    molecular pole at ``-E_B`` and high-momentum kinetic tail ``k_Λ²/(2m_r)`` are
    treated simultaneously with the inter-channel exchange via exact low-rank
    Woodbury Cayley solves. Preserves unitarity to ``~1e-13`` and energy to ``< 1e-9``.
    """
    p_np = np.asarray(H.p, dtype=np.float64)
    N_p, N_F, n_lam = H.n_p, H.N_F, H.n_lam
    m_r, m_imp = H.m_r, H.m_imp
    c_g = float(H.g) * H.dp / (2.0 * math.pi)

    diag_kin_np = p_np**2 / (2.0 * m_r)
    H0_stat = np.diag(diag_kin_np) + c_g * np.outer(np.sqrt(p_np), np.sqrt(p_np))
    eps0_stat, U0_stat = np.linalg.eigh(H0_stat)
    diag_last_np = diag_kin_np - np.where(np.arange(N_p) < N_F, p_np**2 / (2.0 * m_imp), 0.0)

    p_j = H.p
    U0_j = jnp.asarray(U0_stat, dtype=jnp.float64)
    eps0_j = jnp.asarray(eps0_stat, dtype=jnp.float64)
    pU0_j = jnp.asarray(p_np[:, None] * U0_stat, dtype=jnp.float64)
    diag_r = jnp.broadcast_to(
        jnp.asarray(diag_kin_np, dtype=jnp.float64)[None, :], (n_lam, N_p)
    ).at[-1].set(jnp.asarray(diag_last_np, dtype=jnp.float64))

    X0_e_init = U0_j.T @ jnp.asarray(X0_init, dtype=jnp.complex128)
    Xr_c_init = jnp.asarray(Xr_init, dtype=jnp.complex128)

    if order == 4:
        sub_dts = jnp.asarray(
            [_YOSHIDA_W1 * dt, _YOSHIDA_W0 * dt, _YOSHIDA_W1 * dt], dtype=jnp.float64
        )
    elif order == 2:
        sub_dts = jnp.asarray([dt], dtype=jnp.float64)
    else:
        raise ValueError("order must be 2 or 4.")

    compute_rho = r_grid is not None
    if compute_rho:
        r_np = np.asarray(r_grid, dtype=np.float64)
        th_q = (np.arange(64, dtype=np.float64) + 0.5) * (math.pi / 64.0)
        sin_th = np.sin(th_q)
        z = r_np[:, None] * p_np[None, :]
        pref = np.sqrt(p_np * H.dp / (2.0 * math.pi))
        J_all = np.empty((n_lam + 1, len(r_np), N_p), dtype=np.float64)
        for n in range(n_lam + 1):
            J_n = np.mean(
                np.cos(n * th_q[None, None, :] - z[:, :, None] * sin_th[None, None, :]),
                axis=-1,
            )
            J_all[n] = J_n * pref[None, :]
        J0_eig = jnp.asarray(J_all[0] @ U0_stat, dtype=jnp.float64)
        Jr_j = jnp.asarray(J_all[1:], dtype=jnp.float64)
    else:
        J0_eig = jnp.zeros((1, 1), dtype=jnp.float64)
        Jr_j = jnp.zeros((1, 1, 1), dtype=jnp.float64)

    ths, dets, rhos, X0f_e, Xrf, Es, Ee, uerr = _evolve_2d_radial_ramsey_kernel(
        p_j,
        eps0_j,
        U0_j,
        pU0_j,
        diag_r,
        1.0 / m_imp,
        X0_e_init,
        Xr_c_init,
        sub_dts,
        J0_eig,
        Jr_j,
        n_steps=int(n_steps),
        n_fp=int(n_fp),
        n_lam=int(n_lam),
        compute_rho=bool(compute_rho),
    )
    E_ref = H.E_FS_ref + extra_n0 * H.E_F
    ts = np.arange(1, n_steps + 1, dtype=np.float64) * dt
    S_pos = np.exp(-1j * (np.asarray(ths) - E_ref * ts)) * np.asarray(dets)
    S = np.concatenate([[1.0 + 0.0j], S_pos])
    t_full = np.concatenate([[0.0], ts])

    density_out = None
    if compute_rho:
        amp0 = J0_eig @ X0_e_init
        ampr = jnp.einsum("nrp,npa->nra", Jr_j, Xr_c_init)
        rho0 = np.asarray(
            jnp.sum(jnp.abs(amp0) ** 2, axis=1)
            + 2.0 * jnp.sum(jnp.abs(ampr) ** 2, axis=(0, 2))
        )
        rho_all = np.vstack([rho0[None, :], np.asarray(rhos)])
        density_out = rho_all[::density_stride]

    return Ramsey2DRadialResult(
        t=t_full,
        S=S,
        X0_final=U0_j @ X0f_e,
        Xr_final=Xrf,
        energy_start=float(Es),
        energy_end=float(Ee),
        energy_drift=abs(float(Ee) - float(Es)),
        unitarity_error=float(uerr),
        density_r=density_out,
    )


# ---------------------------------------------------------------------------
# 3. 2D LLP Fermi Polaron — Cartesian Finite-K_0 Solver (arXiv:2209.10998)
# ---------------------------------------------------------------------------


def coupling_2d_cartesian(k2_grid: Array, L: float, E_B: float, m_r: float) -> float:
    """2D Cartesian Lippmann–Schwinger coupling ``1/g = -(1/L²) ∑_{|k|<k_Λ} 1/(E_B + k²/2m_r)``."""
    k2 = np.asarray(k2_grid, dtype=np.float64)
    inv_g = -(1.0 / (L * L)) * float(np.sum(1.0 / (E_B + k2 / (2.0 * m_r))))
    return 1.0 / inv_g


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class FermiPolaron2DCartesian:
    """2D LLP Fermi polaron on a periodic square box at arbitrary total momentum ``K_0``."""

    kx: Array
    ky: Array
    L: Array | float
    m_b: Array | float
    inv_M: Array | float
    g: Array | float
    K0x: Array | float
    K0y: Array | float
    E_B: Array | float
    N_F: int = field(metadata={"static": True})
    sector: str = field(default="fermion", metadata={"static": True})

    @classmethod
    def box(
        cls,
        inv_kFa: float,
        *,
        m_imp: float = 5.0,
        m_b: float = 1.0,
        k_F: float = 1.0,
        dp_over_kF: float = 1.0 / 6.0,
        k_lam_over_kF: float = 4.5,
        K0: tuple[float, float] = (0.0, 0.0),
    ) -> "FermiPolaron2DCartesian":
        """Build 2D Cartesian disk ``|k| < k_Λ`` with momentum spacing ``δ_p = 2π/L``."""
        dp = dp_over_kF * k_F
        L = 2.0 * math.pi / dp
        k_lam = k_lam_over_kF * k_F
        n_max = int(math.floor(k_lam / dp + 1e-12))
        ns = np.arange(-n_max, n_max + 1, dtype=np.float64) * dp
        KX, KY = np.meshgrid(ns, ns, indexing="ij")
        K2 = KX**2 + KY**2
        mask = K2 < k_lam**2 - 1e-12
        kx = KX[mask]
        ky = KY[mask]
        k2 = K2[mask]
        N_F = int(np.sum(k2 <= k_F**2 + 1e-12))
        inv_M = 0.0 if math.isinf(m_imp) else 1.0 / m_imp
        m_r = m_b if inv_M == 0.0 else m_b * m_imp / (m_b + m_imp)
        E_B = (inv_kFa * k_F) ** 2 / (2.0 * m_r)
        g = coupling_2d_cartesian(k2, L, E_B, m_r)
        return cls(
            kx=jnp.asarray(kx, dtype=jnp.float64),
            ky=jnp.asarray(ky, dtype=jnp.float64),
            L=float(L),
            m_b=float(m_b),
            inv_M=float(inv_M),
            g=float(g),
            K0x=float(K0[0]),
            K0y=float(K0[1]),
            E_B=float(E_B),
            N_F=int(N_F),
        )

    def with_params(
        self, *, inv_kFa: float | None = None, K0: tuple[float, float] | None = None
    ) -> "FermiPolaron2DCartesian":
        """Return a copy with updated scattering strength and/or total momentum."""
        K0x = self.K0x if K0 is None else float(K0[0])
        K0y = self.K0y if K0 is None else float(K0[1])
        if inv_kFa is None:
            g, E_B = self.g, self.E_B
        else:
            k2 = np.asarray(self.kx) ** 2 + np.asarray(self.ky) ** 2
            m_r = 1.0 / (1.0 / float(self.m_b) + float(self.inv_M))
            E_B = (inv_kFa * self.k_F_grid) ** 2 / (2.0 * m_r)
            g = coupling_2d_cartesian(k2, float(self.L), E_B, m_r)
        return FermiPolaron2DCartesian(
            kx=self.kx,
            ky=self.ky,
            L=self.L,
            m_b=self.m_b,
            inv_M=self.inv_M,
            g=float(g),
            K0x=K0x,
            K0y=K0y,
            E_B=float(E_B),
            N_F=self.N_F,
        )

    @property
    def n_modes(self) -> int:
        return int(self.kx.shape[0])

    @property
    def k2(self) -> Array:
        return self.kx**2 + self.ky**2

    @property
    def k_F_grid(self) -> float:
        """Nominal Fermi wavevector ``√(4π N_F / L²)`` (matches ``k_F`` in continuum)."""
        # Recover exact disk k_F from max occupied |k|
        k2_np = np.asarray(self.k2)
        return float(np.sqrt(np.sort(k2_np)[self.N_F - 1]))

    @property
    def E_F(self) -> float:
        return self.k_F_grid**2 / (2.0 * float(self.m_b))

    @property
    def fermi_sea_indices(self) -> np.ndarray:
        k2_np = np.asarray(self.k2)
        return np.sort(np.argsort(k2_np)[: self.N_F])

    def fermi_sea_orbitals(self, *, dtype=jnp.float64) -> Array:
        idx = self.fermi_sea_indices
        return jnp.zeros((self.n_modes, self.N_F), dtype=dtype).at[
            idx, jnp.arange(self.N_F)
        ].set(1.0)

    def energy(self, state_or_Gamma) -> Array:
        """Exact Wick energy ``⟨H_LLP⟩`` on ``FermionGaussian`` or density matrix ``Γ``."""
        k2 = self.k2
        if isinstance(state_or_Gamma, FermionGaussian):
            G = state_or_Gamma.Gamma_f
            rho = state_or_Gamma.density_matrix
            n, D = fermions.density_correlations(G)
            Px = jnp.dot(self.kx, n)
            Py = jnp.dot(self.ky, n)
            E_kin = jnp.sum((k2 / (2.0 * self.m_b)) * n)
            E_int = (self.g / (self.L * self.L)) * jnp.sum(rho).real
            E_rec = 0.5 * self.inv_M * (
                (self.K0x - Px) ** 2
                + (self.K0y - Py) ** 2
                + self.kx @ D @ self.kx
                + self.ky @ D @ self.ky
            )
            return E_kin + E_int + E_rec

        Gamma = jnp.asarray(state_or_Gamma)
        n = jnp.diag(Gamma).real
        Px = jnp.dot(self.kx, n)
        Py = jnp.dot(self.ky, n)
        diag_e = (
            k2 / (2.0 * self.m_b)
            + 0.5 * self.inv_M * k2
            - self.inv_M * (self.K0x * self.kx + self.K0y * self.ky)
        )
        E_one = jnp.sum(diag_e * n) + (self.g / (self.L * self.L)) * jnp.sum(Gamma).real
        kdot = self.kx[:, None] * self.kx[None, :] + self.ky[:, None] * self.ky[None, :]
        E_ex = -0.5 * self.inv_M * jnp.sum(kdot * Gamma * Gamma.T).real
        return (
            E_one
            + E_ex
            + 0.5 * self.inv_M * (Px**2 + Py**2 + self.K0x**2 + self.K0y**2)
        )

    def energy_orbitals(self, X: Array) -> Array:
        """``O(N_modes N_F²)`` energy on orthonormal ``(N_modes, N_F)`` orbitals ``X``."""
        k2 = self.k2
        n = jnp.sum(jnp.abs(X) ** 2, axis=1)
        Px = jnp.dot(self.kx, n)
        Py = jnp.dot(self.ky, n)
        sumX = jnp.sum(X, axis=0)
        diag_e = (
            k2 / (2.0 * self.m_b)
            + 0.5 * self.inv_M * k2
            - self.inv_M * (self.K0x * self.kx + self.K0y * self.ky)
        )
        Mx = X.conj().T @ (self.kx[:, None] * X)
        My = X.conj().T @ (self.ky[:, None] * X)
        return (
            jnp.sum(diag_e * n)
            + (self.g / (self.L * self.L)) * jnp.sum(jnp.abs(sumX) ** 2)
            - 0.5 * self.inv_M * (jnp.sum(jnp.abs(Mx) ** 2) + jnp.sum(jnp.abs(My) ** 2))
            + 0.5 * self.inv_M * (Px**2 + Py**2 + self.K0x**2 + self.K0y**2)
        ).real

    def hartree_fock(self, Gamma: Array) -> Array:
        """Mean-field Hamiltonian ``h_{kk'} = ∂E/∂Γ_{k'k}``."""
        n = jnp.diag(Gamma).real
        Px = jnp.dot(self.kx, n)
        Py = jnp.dot(self.ky, n)
        diag = (
            self.k2 / (2.0 * self.m_b)
            + 0.5 * self.inv_M * self.k2
            + self.inv_M * ((Px - self.K0x) * self.kx + (Py - self.K0y) * self.ky)
        )
        kdot = self.kx[:, None] * self.kx[None, :] + self.ky[:, None] * self.ky[None, :]
        return jnp.diag(diag) + (self.g / (self.L * self.L)) - self.inv_M * kdot * Gamma


class Polaron2DCartesianSolution(NamedTuple):
    """Converged 2D Cartesian finite-momentum ground state."""

    X: Array
    energy: float
    P_b: tuple[float, float]
    residue: float
    residual: float
    iters: int


@jax.jit(static_argnames=("max_iter",))
def _solve_2d_cart_kernel(
    kx: Array,
    ky: Array,
    m_b: float,
    inv_M: float,
    g_over_L2: Array,
    K0x: Array,
    K0y: Array,
    X0: Array,
    tol: float,
    max_iter: int,
):
    """Canonical-preconditioned Grassmannian RCG for 2D Cartesian LLP polaron."""
    k2 = kx**2 + ky**2
    inv_mr = 1.0 / m_b + inv_M
    d_eff = 0.5 * inv_mr * k2

    def energy_and_hX(X):
        n = jnp.sum(X * X, axis=1)
        Px = jnp.dot(kx, n)
        Py = jnp.dot(ky, n)
        sumX = jnp.sum(X, axis=0)
        diag_e = 0.5 * inv_mr * k2 - inv_M * (K0x * kx + K0y * ky)
        Mx = X.T @ (kx[:, None] * X)
        My = X.T @ (ky[:, None] * X)
        E = (
            jnp.sum(diag_e * n)
            + g_over_L2 * jnp.sum(sumX * sumX)
            - 0.5 * inv_M * (jnp.sum(Mx * Mx) + jnp.sum(My * My))
            + 0.5 * inv_M * (Px**2 + Py**2 + K0x**2 + K0y**2)
        )
        diag_h = 0.5 * inv_mr * k2 + inv_M * ((Px - K0x) * kx + (Py - K0y) * ky)
        HX = (
            diag_h[:, None] * X
            + g_over_L2 * sumX[None, :]
            - inv_M * (kx[:, None] * (X @ Mx) + ky[:, None] * (X @ My))
        )
        return E, HX

    def pg(X, HX):
        S = X.T @ HX
        S = 0.5 * (S + S.T)
        eps, V = jnp.linalg.eigh(S)
        Xv = X @ V
        HXv = HX @ V
        Gv = HXv - Xv * eps[None, :]
        PGv = Gv / jnp.maximum(d_eff[:, None] - eps[None, :], 0.15)
        PGv = PGv - Xv @ (Xv.T @ PGv)
        return Gv @ V.T, PGv @ V.T

    def body(carry):
        X, G_p, PG_p, D_p, E_c, dE_prev, it = carry
        _, HX = energy_and_hX(X)
        G, PG = pg(X, HX)
        num = jnp.sum(PG * (G - G_p))
        den = jnp.sum(PG_p * G_p) + 1e-30
        beta = jnp.where(it % 25 == 0, 0.0, jnp.maximum(0.0, num / den))
        D_tr = D_p - X @ (X.T @ D_p)
        D = -PG + beta * D_tr
        g0 = jnp.sum(G * D)
        D = jnp.where(g0 < 0.0, D, -PG)
        g0 = jnp.where(g0 < 0.0, g0, jnp.sum(G * (-PG)))
        slope = jnp.minimum(2.0 * g0, -1e-30)

        def ls_cond(ls):
            a, _, En, tries = ls
            return (En > E_c + 1e-4 * a * slope) & (tries < 12)

        def ls_body(ls):
            a, _, _, tries = ls
            an = 0.5 * a
            Xn = _chol_retract(X + an * D)
            En, _ = energy_and_hX(Xn)
            return (an, Xn, En, tries + 1)

        X1 = _chol_retract(X + 1.0 * D)
        E1, HX1 = energy_and_hX(X1)
        G1 = HX1 - X1 @ (X1.T @ HX1)
        g1 = jnp.sum(G1 * D)
        a_sec = jnp.where(g1 > g0 + 1e-30, jnp.clip(-g0 / (g1 - g0), 0.05, 2.0), 0.5)
        asymp = jnp.abs(slope) <= 1e-11 * (1.0 + jnp.abs(E_c))

        def do_secant(_):
            Xs = _chol_retract(X + a_sec * D)
            Es, _ = energy_and_hX(Xs)
            return Xs, Es

        def do_armijo(_):
            _, Xa, Ea, _ = jax.lax.while_loop(ls_cond, ls_body, (1.0, X1, E1, 0))
            return Xa, Ea

        Xn, En = jax.lax.cond(
            asymp & (E1 > E_c + 1e-4 * slope), do_secant, do_armijo, None
        )
        return (Xn, G, PG, D, En, jnp.abs(En - E_c), it + 1)

    def cond(carry):
        _, G, _, _, E_c, dE_prev, it = carry
        res = jnp.max(jnp.abs(G))
        e_done = (
            (tol >= 1e-9)
            & (it > 8)
            & (dE_prev <= 1e-13 * (1.0 + jnp.abs(E_c)))
            & (res < 1e-5)
        )
        return (it < max_iter) & (res > tol) & (~e_done)

    E0, HX0 = energy_and_hX(X0)
    G0, PG0 = pg(X0, HX0)
    return jax.lax.while_loop(
        cond, body, (X0, G0, PG0, jnp.zeros_like(X0), E0, jnp.asarray(1.0), 0)
    )


def solve_2d_cartesian(
    H: FermiPolaron2DCartesian,
    *,
    X_init: Array | None = None,
    try_molecular_seed: bool = True,
    tol: float = 1e-9,
    max_iter: int = 300,
) -> Polaron2DCartesianSolution:
    """Solve 2D Cartesian LLP Fermi polaron at arbitrary ``(K0x, K0y)``."""
    X_fs = H.fermi_sea_orbitals(dtype=jnp.float64)
    seeds = [X_fs if X_init is None else jnp.asarray(X_init, dtype=jnp.float64)]

    K0_norm = math.hypot(float(H.K0x), float(H.K0y))
    if X_init is None and try_molecular_seed and K0_norm > 0.35 * H.k_F_grid:
        # Molecular seed: remove fermion near -K0 on Fermi surface and occupy s-wave bound orbital outside FS
        kx_np = np.asarray(H.kx)
        ky_np = np.asarray(H.ky)
        k2_np = kx_np**2 + ky_np**2
        idx_fs = H.fermi_sea_indices
        ux, uy = float(H.K0x) / K0_norm, float(H.K0y) / K0_norm
        hole_pos = int(
            np.argmin(
                (kx_np[idx_fs] + H.k_F_grid * ux) ** 2
                + (ky_np[idx_fs] + H.k_F_grid * uy) ** 2
            )
        )
        out_mask = np.ones(H.n_modes, dtype=bool)
        out_mask[idx_fs] = False
        out_idx = np.where(out_mask)[0]
        m_r = 1.0 / (1.0 / float(H.m_b) + float(H.inv_M))
        psi_b = 1.0 / (float(H.E_B) + k2_np[out_idx] / (2.0 * m_r))
        psi_b = psi_b / np.linalg.norm(psi_b)
        X_mol = np.asarray(X_fs).copy()
        X_mol[:, hole_pos] = 0.0
        X_mol[out_idx, hole_pos] = psi_b
        seeds.append(jnp.asarray(X_mol, dtype=jnp.float64))

    g_over_L2 = jnp.asarray(float(H.g) / (float(H.L) ** 2), dtype=jnp.float64)
    K0x_j = jnp.asarray(float(H.K0x), dtype=jnp.float64)
    K0y_j = jnp.asarray(float(H.K0y), dtype=jnp.float64)

    best = None
    for seed in seeds:
        Xs, Gs, _, _, Es, _, its = _solve_2d_cart_kernel(
            H.kx,
            H.ky,
            float(H.m_b),
            float(H.inv_M),
            g_over_L2,
            K0x_j,
            K0y_j,
            seed,
            float(tol),
            int(max_iter),
        )
        E_val = float(Es)
        if best is None or E_val < best[2]:
            best = (Xs, Gs, E_val, int(its))

    Xs, Gs, E_val, its = best
    n = jnp.sum(Xs * Xs, axis=1)
    Px = float(jnp.dot(H.kx, n))
    Py = float(jnp.dot(H.ky, n))
    Z = float(residue(Xs, X_fs))
    res = float(jnp.max(jnp.abs(Gs)))
    return Polaron2DCartesianSolution(
        X=Xs,
        energy=E_val,
        P_b=(Px, Py),
        residue=Z,
        residual=res,
        iters=its,
    )


__all__ = [
    "FermiPolaron1D",
    "FermiPolaron2DCartesian",
    "FermiPolaron2DRadial",
    "Polaron1DSolution",
    "Polaron2DCartesianSolution",
    "Polaron2DRadialSolution",
    "Ramsey1DResult",
    "Ramsey2DRadialResult",
    "broadened_dos",
    "coupling_2d_cartesian",
    "coupling_2d_radial",
    "evolve_1d_ramsey",
    "evolve_2d_radial_ramsey",
    "mcguire_1d_dispersion",
    "mcguire_1d_ground_energy",
    "molecular_wavefunction_radial",
    "momentum_distribution_1d",
    "pair_correlator_1d",
    "plasmon_1d_dispersion",
    "ramsey_spectrum",
    "residue",
    "residue_radial",
    "rpa_collective_modes_1d",
    "solve_1d_polaron",
    "solve_2d_cartesian",
    "solve_2d_radial",
]
