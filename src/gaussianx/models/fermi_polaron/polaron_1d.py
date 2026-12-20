"""1D Lee–Low–Pines Fermi polaron: McGuire Bethe ansatz, RPA, correlations, and Ramsey dynamics."""

from dataclasses import dataclass, field
import math
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from copy import replace

from ... import dynamics, solvers
from ...gaussian import fermion_overlap, fermions
from ...vqs.gaussian import FermionGaussian
from ._common import (
    _as_orbitals_or_density,
    _llp_contact_apply_hartree_fock,
    _llp_contact_energy,
    _llp_contact_energy_orbitals,
    _llp_contact_hartree_fock,
    _solve_llp_contact,
    ramsey_spectrum,
    residue,
    rpa_frequencies,
)


# ---------------------------------------------------------------------------
# 1. 1D LLP Fermi Polaron (arXiv:2008.02416) & Exact McGuire Bethe Ansatz
# ---------------------------------------------------------------------------


def plasmon_1d_dispersion(Q_over_kF: Array | np.ndarray) -> np.ndarray:
    """Free 1D Fermi-sea plasmon dispersion $E_p(Q)/E_F = 2(Q/k_F) - (Q/k_F)^2$."""
    q = np.asarray(Q_over_kF, dtype=np.float64)
    # Fold modulo 2 k_F for convenience on [0, 2]
    qf = np.mod(q, 2.0)
    return 2.0 * qf - qf**2


def _mcguire_I0_jax(lam: Array, c: Array) -> Array:
    r"""Pure-JAX $\frac{1}{\pi} \int_{-1}^{1} \arctan\!\big((k - \lambda)/c\big)\,\mathrm{d}k$."""

    def F(u: Array) -> Array:
        return u * jnp.arctan(u) - 0.5 * jnp.log1p(u * u)

    return (c / jnp.pi) * (F((1.0 - lam) / c) - F((-1.0 - lam) / c))


def _mcguire_I1_jax(lam: Array, c: Array) -> Array:
    r"""Pure-JAX $\frac{2}{\pi} \int_{-1}^{1} k \arctan\!\big((k - \lambda)/c\big)\,\mathrm{d}k$."""

    def G(u: Array) -> Array:
        f = u * jnp.arctan(u) - 0.5 * jnp.log1p(u * u)
        return lam * f + 0.5 * c * ((u * u + 1.0) * jnp.arctan(u) - u)

    return (2.0 * c / jnp.pi) * (G((1.0 - lam) / c) - G((-1.0 - lam) / c))


def _mcguire_rep_residual(lam: Array, q: Array, c: Array) -> Array:
    return -_mcguire_I0_jax(lam, c) - q


def _mcguire_att_residual(lam: Array, q: Array, c: Array) -> Array:
    return 2.0 * lam + _mcguire_I0_jax(lam, c) - q


@jax.jit
def _mcguire_dispersion_rep(q_fold: Array, c: Array, E0: Array) -> Array:
    def _one(q: Array) -> Array:
        q_safe = jnp.clip(q, 1e-12, 1.0 - 1e-12)
        lo, hi, _ = solvers.expand_bracket(
            _mcguire_rep_residual, 0.0, 1.0, q_safe, c, max_expansions=32, direction="right"
        )
        lam, _, _ = solvers.bracketed(_mcguire_rep_residual, lo, hi, q_safe, c, xtol=1e-13, max_steps=100)
        val = (1.0 - _mcguire_I1_jax(lam, c)) - E0
        return jnp.where(q <= 1e-14, 0.0, jnp.where(q >= 1.0 - 1e-13, 1.0 - E0, val))

    return jax.vmap(_one)(q_fold)


@jax.jit
def _mcguire_dispersion_att(q_fold: Array, c: Array, E0: Array) -> Array:
    def _one(q: Array) -> Array:
        q_safe = jnp.maximum(q, 1e-12)
        lo, hi, _ = solvers.expand_bracket(_mcguire_att_residual, 0.0, 1.0, q_safe, c, direction="right")
        lam, _, _ = solvers.bracketed(_mcguire_att_residual, lo, hi, q_safe, c, xtol=1e-13, max_steps=100)
        E_lam = 2.0 * (lam * lam - c * c) - 1.0 + _mcguire_I1_jax(lam, c)
        return jnp.where(q <= 1e-14, 0.0, E_lam - E0)

    return jax.vmap(_one)(q_fold)


def mcguire_1d_ground_energy(gamma: float) -> float:
    r"""Exact McGuire (1965, 1966) 1D ground-state energy $(E_{\mathrm{GS}}(0) - E_{\mathrm{FS}})/E_F$ at $M = m$.

    Uses $\gamma = \pi m g / k_F$ (so $c/k_F = m g / (2 k_F) = \gamma / (2\pi)$).
    """
    if abs(gamma) < 1e-14:
        return 0.0
    c = abs(gamma) / (2.0 * math.pi)
    with jax.enable_x64():
        i1 = float(
            _mcguire_I1_jax(
                jnp.asarray(0.0, dtype=jnp.float64),
                jnp.asarray(c, dtype=jnp.float64),
            )
        )
    if gamma > 0.0:
        return 1.0 - i1
    return -2.0 * c * c - 1.0 + i1


def mcguire_1d_dispersion(
    Q_over_kF: Array | np.ndarray, gamma: float
) -> np.ndarray:
    r"""Exact McGuire (1965, 1966) 1D magnon dispersion $E_m(Q)/E_F$ at $M = m$.

    Returns $(E_{\mathrm{GS}}(Q) - E_{\mathrm{GS}}(0)) / E_F$ in the thermodynamic limit $N \to \infty$
    for both repulsive ($\gamma > 0$) and attractive ($\gamma < 0$) contact
    interactions with $\gamma = \pi m g / k_F$ via `solvers.bracketed`.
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
    with jax.enable_x64():
        q_j = jnp.asarray(q_fold, dtype=jnp.float64)
        c_j = jnp.asarray(c, dtype=jnp.float64)
        E0_j = jnp.asarray(E0, dtype=jnp.float64)
        out_j = (
            _mcguire_dispersion_rep(q_j, c_j, E0_j)
            if gamma > 0.0
            else _mcguire_dispersion_att(q_j, c_j, E0_j)
        )
        out = np.asarray(out_j, dtype=np.float64)

    return float(out[0]) if scalar else out


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class FermiPolaron1D:
    r"""1D Lee–Low–Pines Fermi polaron Hamiltonian $H_Q$ (`arXiv:2008.02416`, Eq. 1).

    Compatible with `FermionGaussian` (via `sector = "fermion"` and
    `energy(state)` using exact Wick contractions), dense density matrices
    $\Gamma_{kk'} = \langle c_k^\dagger c_{k'}\rangle$, and $O(N_{\mathrm{sp}} N^2)$ orthonormal orbital frames.
    Set `inv_M = 0.0` (i.e. `M = math.inf`) for the static-impurity limit.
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
        r"""Construct 1D ring with PBC $k_n = (2\pi/L) n$, $|k_n| \le \Lambda$, $L = \pi N / k_F$.

        Dimensionless coupling is $\gamma = \pi m g / k_F$ (`arXiv:2008.02416`, Sec. II).
        Pass `M = math.inf` for an infinitely heavy static impurity.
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
        """Return a copy of this Hamiltonian at total momentum $Q$."""
        return replace(self, Q=Q)

    def with_g(self, g: float | Array) -> "FermiPolaron1D":
        """Return a copy of this Hamiltonian with bare coupling $g$."""
        return replace(self, g=g)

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
        """Orthonormal `(N_sp, N)` Slater frame of the filled Fermi sea."""
        idx = self.fermi_sea_indices
        return jnp.zeros((self.n_modes, self.N), dtype=dtype).at[
            idx, jnp.arange(self.N)
        ].set(1.0)

    def fermi_sea_density(self, *, dtype=jnp.float64) -> Array:
        r"""Diagonal `(N_sp, N_sp)` Fermi-sea density matrix $\Gamma_{\mathrm{FS}}$."""
        idx = self.fermi_sea_indices
        diag = jnp.zeros(self.n_modes, dtype=dtype).at[idx].set(1.0)
        return jnp.diag(diag)

    def fermi_sea_state(self, *, dtype=jnp.float64) -> FermionGaussian:
        """`FermionGaussian` state of the unperturbed Fermi sea."""
        return FermionGaussian.from_density(self.fermi_sea_density(dtype=dtype))

    @property
    def E_FS(self) -> float:
        k_fs = np.asarray(self.k)[self.fermi_sea_indices]
        return float(np.sum(k_fs**2 / (2.0 * float(self.m))))

    def _llp_params(self) -> tuple[Array, Array, Array | float, Array | float, Array | float]:
        return (
            self.k[None, :],
            jnp.stack((jnp.asarray(self.Q, dtype=self.k.dtype),)),
            self.m,
            self.inv_M,
            self.g / self.L,
        )

    def energy(self, state_or_Gamma) -> Array:
        r"""Exact Wick expectation value $\langle H_Q\rangle$ on `FermionGaussian` or $\Gamma$.

        For `FermionGaussian`, uses `fermions.density_correlations` so
        anomalous pairing terms (if present) are included exactly and JAX AD
        yields the exact particle–hole odd Nambu field $h_f$.
        """
        return _llp_contact_energy(state_or_Gamma, *self._llp_params())

    def energy_orbitals(self, X: Array) -> Array:
        r"""$O(N_{\mathrm{sp}} N^2)$ energy $E[\Gamma = X^* X^{\mathsf{T}}]$ on orthonormal orbitals $X$."""
        return _llp_contact_energy_orbitals(X, *self._llp_params())

    def hartree_fock(self, Gamma: Array) -> Array:
        r"""Mean-field matrix $h_{kk'} = \partial E / \partial \Gamma_{k'k}$ (`arXiv:2008.02416`, Eq. 4)."""
        return _llp_contact_hartree_fock(Gamma, *self._llp_params())

    def apply_hartree_fock(self, X: Array) -> Array:
        r"""$O(N_{\mathrm{sp}} N^2)$ action $h^*[\Gamma] X$ where $\Gamma = X^* X^{\mathsf{T}}$."""
        return _llp_contact_apply_hartree_fock(X, *self._llp_params())

    def imaginary_time_rhs(self, Gamma: Array) -> Array:
        r"""Imaginary-time EOM $\partial_\tau \Gamma = 2\Gamma h \Gamma - \{h, \Gamma\}$ (Eq. 3)."""
        h = self.hartree_fock(Gamma)
        return 2.0 * (Gamma @ h @ Gamma) - (h @ Gamma + Gamma @ h)

    def real_time_rhs(self, Gamma: Array) -> Array:
        r"""Real-time EOM $\partial_t \Gamma = i[h, \Gamma]$ (Eq. 6)."""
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


def solve_1d_polaron(
    H: FermiPolaron1D,
    *,
    X_init: Array | None = None,
    tol: float = 1e-11,
    max_iter: int = 1200,
) -> Polaron1DSolution:
    """Solve for the 1D LLP Fermi polaron ground state at momentum `H.Q`."""
    X_fs = H.fermi_sea_orbitals(dtype=jnp.float64)
    X0 = X_fs if X_init is None else jnp.asarray(X_init, dtype=jnp.float64)
    kF_est = math.pi * X0.shape[-1] / H.L
    floor = 0.25 * (kF_est**2 / (2.0 * H.m))
    sol = _solve_llp_contact(
        H, X0, float(tol), int(max_iter), floor, multistart=False, shifted_diag=True
    )
    Xs, E_val = sol.value, float(sol.objective)
    Gamma = Xs @ Xs.T
    P_f = float(jnp.dot(H.k, jnp.sum(Xs * Xs, axis=1)))
    R = float(residue(Xs, X_fs))
    return Polaron1DSolution(
        X=Xs,
        Gamma=Gamma,
        state=FermionGaussian.from_density(Gamma),
        energy=E_val,
        E_rel=E_val - H.E_FS,
        P_f=P_f,
        residue=R,
        residual=0.5 * float(sol.residual),
        iters=int(sol.steps),
    )


def find_zero_velocity_momentum(
    H_base: FermiPolaron1D,
    X_seed: Array,
    *,
    lo_over_kF: float = 0.98,
    hi_over_kF: float = 1.12,
    pre_sweep: bool = False,
    q_tol: float | None = None,
    n_bisect: int = 7,
    tol: float = 1e-9,
    max_iter: int = 350,
    check_converged: bool = False,
) -> tuple[float, Polaron1DSolution]:
    r"""Locate the finite-$N$ zero-group-velocity momentum $Q^*$ where $P_f(Q^*) = Q^*$.

    Bisects on the sign of $P_f(Q) - Q$ across `[lo_over_kF * k_F, hi_over_kF * k_F]`,
    warm-starting each ground-state solve from the previous orbital frame.

    Parameters
    ----------
    H_base : FermiPolaron1D
        Base 1D LLP polaron model (its `Q` is varied via `H_base.with_Q(...)`).
    X_seed : Array
        Initial orthonormal orbital frame used to warm-start the search.
    lo_over_kF, hi_over_kF : float, optional
        Lower and upper bisection bracket endpoints in units of $k_F$.
    pre_sweep : bool, optional
        When `True`, adiabatically continues `X_seed` through $Q / k_F = (0.35, 0.70, 1.02)$
        before entering bisection.
    q_tol : float or None, optional
        If `None` (default), performs `n_bisect` fixed bisection steps and returns the midpoint
        together with the last evaluated solution. If given, bisects until
        `hi - lo <= q_tol * k_F` and evaluates the final solution at `0.5 * (lo + hi)`.
    n_bisect : int, optional
        Number of fixed bisection iterations used when `q_tol is None`.
    tol, max_iter : float, int, optional
        Convergence tolerance and iteration limit passed to `solve_1d_polaron`.
    check_converged : bool, optional
        When `True`, raises `RuntimeError` if any intermediate solve fails to reach
        `sol.residual <= tol` strictly before `max_iter`.
    """
    kF = H_base.k_F
    X_cur = X_seed

    def _solve(q_val: float, X_init: Array) -> Polaron1DSolution:
        sol = solve_1d_polaron(H_base.with_Q(q_val), X_init=X_init, tol=tol, max_iter=max_iter)
        if check_converged and not (sol.residual <= tol and sol.iters < max_iter):
            raise RuntimeError(
                f"Unconverged polaron at Q = {q_val / kF:.6f} k_F: "
                f"residual {sol.residual:.1e} after {sol.iters} iterations."
            )
        return sol

    if pre_sweep:
        for qf in (0.35, 0.70, 1.02):
            X_cur = _solve(qf * kF, X_cur).X

    lo, hi = float(lo_over_kF) * kF, float(hi_over_kF) * kF
    if q_tol is None:
        sol_mid: Polaron1DSolution | None = None
        for _ in range(int(n_bisect)):
            mid = 0.5 * (lo + hi)
            sol_mid = _solve(mid, X_cur)
            X_cur = sol_mid.X
            if sol_mid.P_f < mid:
                lo = mid
            else:
                hi = mid
        q_star = 0.5 * (lo + hi)
        if sol_mid is None:
            sol_mid = _solve(q_star, X_cur)
        return q_star, sol_mid

    while hi - lo > float(q_tol) * kF:
        mid = 0.5 * (lo + hi)
        sol_mid = _solve(mid, X_cur)
        X_cur = sol_mid.X
        if sol_mid.P_f < mid:
            lo = mid
        else:
            hi = mid
    q_star = 0.5 * (lo + hi)
    return q_star, _solve(q_star, X_cur)


def rpa_collective_modes_1d(
    H: FermiPolaron1D,
    Gamma_or_X,
    *,
    max_empty: int | None = None,
) -> np.ndarray:
    r"""Exact linearized collective-mode RPA spectrum (`arXiv:2008.02416`, Eq. 9).

    Diagonalizes the mean-field Hamiltonian $h_Q$ and partitions its eigenbasis
    strictly by the occupation eigenvalues of $\Gamma_Q$ ($\mathrm{diag}(U^\dagger \Gamma_Q U) > 0.5$),
    which properly handles exchange-inverted local minima at $M > m$.
    Returns ascending positive collective-mode frequencies $\omega_i$ (in energy units).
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
    return rpa_frequencies(M_plus, M_minus)


def pair_correlator_1d(
    Gamma_or_X, k: Array, L: float, N: int, x_grid: Array
) -> Array:
    r"""Real-space impurity–fermion pair correlator $G_2(x) = (L/N)\langle c_x^\dagger c_x\rangle$."""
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


@jax.jit
def _sylvester_det_curve_1d(k_j: Array, X_j: Array, x_arr: Array) -> Array:
    r"""Vectorized $O(N^3)$ Sylvester determinant $\det(X^{\mathsf{T}} e^{i K x} X^*)$ over `x_arr`."""

    def one(x: Array) -> Array:
        eikx = jnp.exp(1j * k_j * x)
        return fermion_overlap.slater_overlap(X_j.conj(), eikx[:, None] * X_j.conj())

    return jax.vmap(one)(x_arr)


def momentum_distribution_1d(
    Gamma_or_X,
    k: Array,
    Q: float,
    L: float,
    *,
    n_quad: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Lab-frame impurity momentum distribution $n_k(Q)$ (`arXiv:2008.02416`, Eq. A2).

    Evaluates $n_k(Q) = \int_0^L \frac{\mathrm{d}x}{L}\, e^{i(k-Q)x} \det[(e^{i K x} - I)\Gamma_Q + I]$
    using Sylvester's determinant identity $\det(X^{\mathsf{T}} e^{i K x} X^*)$ in $O(N^3)$
    per quadrature point and exact FFT over the periodic interval $[0, L)$.
    Returns `(k_lab, n_k)` sorted ascending in `k_lab` on the ring momentum grid.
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

    # Vectorized O(N^3) Sylvester determinant over x_j via hoisted module-level JIT
    k_j = jnp.asarray(k_np)
    X_j = jnp.asarray(X_np, dtype=jnp.complex128)
    xs_j = jnp.asarray(xs)

    char_fn = np.asarray(_sylvester_det_curve_1d(k_j, X_j, xs_j))  # C(x) = <exp(i P_f x)>, strictly L-periodic!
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
    observed: Any = None


@jax.jit(static_argnames=("n_steps", "n_fp", "is_static", "observer", "observer_stride"))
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
    observer: Callable[[Array, Array], Any] | None = None,
    observer_stride: int = 1,
):
    """Module-level JIT kernel for 1D average-density Woodbury Ramsey evolution.

    The phase and overlap are recorded after every step and `observer(X, t)` at $t = 0$
    and after every `observer_stride` steps (no samples without an observer).
    """
    n_modes, N_occ = X_init.shape
    ones_j = jnp.ones((n_modes, 1), dtype=jnp.complex128)
    weights = jnp.concatenate(
        [
            jnp.array([g_over_L], dtype=jnp.float64),
            jnp.full((2 * N_occ,), -0.5 * inv_M, dtype=jnp.float64),
        ]
    )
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
        if is_static:
            return fermions.cayley_woodbury(diag_stat_j, ones_j, g_over_L, h, X), th

        na = jnp.sum(jnp.abs(X) ** 2, axis=1)
        Pf_a = jnp.dot(k_j, na)
        kX_a = k_j[:, None] * X

        def update(X_b):
            nb = jnp.sum(jnp.abs(X_b) ** 2, axis=1)
            Pf = 0.5 * (Pf_a + jnp.dot(k_j, nb))
            d = diag_stat_j + inv_M * Pf * k_j
            W = jnp.concatenate([ones_j, kX_a, k_j[:, None] * X_b], axis=1)
            return fermions.cayley_woodbury(d, W, weights, h, X)

        X_n = dynamics.fixed_point_step(update, X, fixed_iters=n_fp + 1)
        _, dth_0 = energy_and_dth(X)
        _, dth_1 = energy_and_dth(X_n)
        return X_n, th + 0.5 * h * (dth_0 + dth_1)

    def step(carry, _):
        X, th = jax.lax.fori_loop(
            0, sub_dts.shape[0], lambda j, st: substep(*st, sub_dts[j]), carry[:2]
        )
        return X, th, carry[2] + 1

    def sample(carry):
        X, th, k = carry
        ramsey = th, fermion_overlap.slater_overlap(X_init, X)
        if observer is None:
            return ramsey, None
        t = k * jnp.sum(sub_dts)
        skip = jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), jax.eval_shape(observer, X, t))
        return ramsey, jax.lax.cond(k % observer_stride == 0, observer, lambda *_: skip, X, t)

    start = (X_init, jnp.asarray(0.0, dtype=jnp.float64), jnp.zeros((), jnp.int32))
    xs = dynamics.strided(n_steps)[0]
    (Xf, thf, _), ((ths, dets), observed) = dynamics.record_steps(step, start, xs, sample)
    ths, dets = ths[1:], dets[1:]
    if observer is not None:
        observed = jax.tree.map(lambda a: a[::observer_stride], observed)
    E_s, _ = energy_and_dth(X_init)
    E_e, _ = energy_and_dth(Xf)
    u_err = jnp.max(jnp.abs(Xf.conj().T @ Xf - eye_N))
    return ths, dets, Xf, thf, E_s, E_e, u_err, observed


def evolve_1d_ramsey(
    H: FermiPolaron1D,
    X0_or_Gamma0,
    dt: float,
    n_steps: int,
    *,
    E_ref: float | None = None,
    order: int = 4,
    n_fp: int = 6,
    observer: Callable | None = None,
    observer_stride: int = 1,
) -> Ramsey1DResult:
    r"""Real-time unitary Ramsey evolution for 1D LLP polaron (`arXiv:2008.02416`, Eqs. 5 & 11).

    Evolves $i \partial_t X = h^*[\Gamma] X$ and $\partial_t \theta = E[\Gamma] - \mathrm{Tr}(h \Gamma)$ using
    average-density coupled Woodbury implicit midpoint (`order=2`) or Yoshida
    4th-order Woodbury composition (`order=4`). Preserves $X^\dagger X = I$ to
    $\sim 10^{-13}$ and conserves total energy to $< 10^{-10}$.

    Parameters
    ----------
    observer : callable or None, optional
        Pure-JAX trajectory hook `observer(X, t)` evaluated on the orbital frame at $t = 0$
        and every `observer_stride` steps inside the compiled scan. It may return any
        PyTree of arrays, stored on `Ramsey1DResult.observed` with a leading time axis
        aligned to `t[::observer_stride]`. With `None` (default), `observed` is `None`.
    observer_stride : int, optional
        Sampling stride for `observer` (must be $\ge 1$, default `1`).
    """
    if observer_stride < 1:
        raise ValueError(f"observer_stride must be >= 1, got {observer_stride!r}.")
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
        sub_dts = jnp.asarray(dynamics.yoshida4_weights(dt), dtype=jnp.float64)
    elif order == 2:
        sub_dts = jnp.asarray([dt], dtype=jnp.float64)
    else:
        raise ValueError("order must be 2 or 4.")

    ths, dets, Xf, thf, E_s, E_e, u_err, observed = _evolve_1d_ramsey_kernel(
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
        observer=observer,
        observer_stride=int(observer_stride),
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
        observed=observed,
    )

