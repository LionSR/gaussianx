r"""Bound states in boson impurity models (Shi, Wu, González-Tudela & Cirac, PRX 6, 021027 (2016)).

Implements the general boson-impurity Hamiltonian, exact single-excitation bound states,
perturbative weak- and strong-coupling regimes (PG, PE, JC, and Table I scaling relations),
the non-Gaussian two-collective-mode variational ansatz for arbitrary $N$-excitation bound
states (Eqs. 11–14 and Appendix C of `arXiv:1512.07238`), exact Appendix B $N = 2$ and
$N = 3$ Green-function / $T$-matrix solvers, and exact finite-bath `gaussianx.fock`
diagonalization.

The general Hamiltonian is

$$
H = \Delta |e\rangle\langle e|
  + \sum_{\mathbf{k}} \varepsilon_{\mathbf{k}} a_{\mathbf{k}}^\dagger a_{\mathbf{k}}
  + \frac{\Omega}{\sqrt{V}} \sum_{\mathbf{k}} \eta_{\mathbf{k}}
    \bigl(a_{\mathbf{k}}^\dagger |g\rangle\langle e| + \mathrm{h.c.}\bigr),
$$

which conserves total excitation number
$\hat{N} = |e\rangle\langle e| + \sum_{\mathbf{k}} a_{\mathbf{k}}^\dagger a_{\mathbf{k}}$.
In each $N$-excitation subspace, the two-collective-mode variational wavefunction reads

$$
|B_N\rangle =
  \alpha \frac{A^{\dagger (N-1)}}{\sqrt{(N-1)!}} |0\rangle |e\rangle
  + \left[
      \beta \frac{A^{\dagger N}}{\sqrt{N!}}
      + \gamma \frac{A^{\dagger (N-1)} B^\dagger}{\sqrt{(N-1)!}}
    \right] |0\rangle |g\rangle,
$$

with orthonormal collective bath modes $[A, A^\dagger] = [B, B^\dagger] = 1$,
$[A, B^\dagger] = 0$, and normalized amplitudes $\alpha^2 + \beta^2 + \gamma^2 = 1$.

Layer-4 pure-JAX/NumPy physics module (zero `tn`, `ed`, `quimb`, or top-level `scipy`
imports). Reuses `gaussianx.lattice`, `gaussianx.solvers.bracketed`,
`gaussianx.minimizers.lbfgs`, `gaussianx.fock`, and
`gaussianx.geometry.krylov.lanczos_ground_state_restarted`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import jax
from jax import Array
import jax.numpy as jnp
import numpy as np

from .. import fock, lattice, minimizers, solvers
from ..geometry.krylov import lanczos_ground_state_restarted

# Exact 3D simple-cubic Watson integral divided by 2:
#   I_0^(3D) = int_{[-pi, pi]^3} (d^3k / (2pi)^3) / [2 * sum_a (1 - cos k_a)]
#            = 0.505462019717326... / 2 = 0.252731009858663...
WATSON_3D_I0 = 0.25273100985866305

# Exact integer coefficient matrix of the cancellation-free numerator polynomial
# Q_X22(d1, d2) = sum_{i,j} C_X22[i, j] d1^i d2^j for the infinite-1D second-moment
# matrix element <u_2 | j^2 | u_2> = Q_X22(d1, d2) / (c * b1 * b2^2 * m1^2),
# where d_mu = 1 - x_mu in (0, 1), b_mu = d_mu (2 - d_mu), c = 1 + (x1 x2)^2,
# m1 = d1 + d2 - d1 d2. Exact even at d1 == d2 and as d_mu -> 0+.
_C_X22_INT = (
    (0, 0, 0, 32, -80, 80, -40, 10, -1),
    (0, 0, 136, -504, 764, -608, 268, -62, 6),
    (0, 48, -508, 1492, -2070, 1574, -675, 154, -15),
    (8, -128, 764, -1956, 2608, -1968, 850, -198, 20),
    (-12, 132, -596, 1358, -1737, 1306, -576, 140, -15),
    (8, -68, 248, -498, 600, -446, 202, -52, 6),
    (-2, 14, -43, 76, -85, 62, -29, 8, -1),
)


# ---------------------------------------------------------------------------
# Model specification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BosonImpurityModel:
    r"""General boson-impurity Hamiltonian in $d$ spatial dimensions.

    Parameters
    ----------
    Delta : float
        Impurity detuning $\Delta$ relative to the lower bath band edge
        $\min_{\mathbf{k}} \varepsilon_{\mathbf{k}} = 0$.
    Omega : float
        Impurity-bath coupling strength $\Omega \ge 0$.
    J : float, optional
        Nearest-neighbor tight-binding hopping scale $J > 0$ (default `1.0`).
    bandwidth : float, optional
        Total bath bandwidth $W = \max \varepsilon_{\mathbf{k}} - \min \varepsilon_{\mathbf{k}}$.
    dim : int, optional
        Spatial dimension $d \in \{1, 2, 3\}$ (default `1`).
    kind : str, optional
        Bath model family: `"infinite_1d_tb"`, `"finite_1d_open"`,
        `"finite_periodic"`, or `"custom_dispersion"`.
    dispersion : Array or None, optional
        Discrete bath dispersion values $\varepsilon_{\mathbf{k}} \ge 0$ of shape
        `(n_modes,)` when using a finite or discretized bath.
    mode_fn : Array or None, optional
        Bath coupling mode function $\eta_{\mathbf{k}}$ of shape `(n_modes,)` (real or complex).
    weights : Array or None, optional
        Normalized Brillouin-zone quadrature weights $w_{\mathbf{k}} \ge 0$ with
        $\sum_{\mathbf{k}} w_{\mathbf{k}} = 1$.
    hopping_matrix : Array or None, optional
        Real-space single-particle bath Hamiltonian $h_{ij}$ of shape `(L, L)`
        for finite-bath exact diagonalization.
    coupling_vector : Array or None, optional
        Real-space impurity coupling vector $\eta_j$ of shape `(L,)` with
        $\sum_j |\eta_j|^2 = 1$ (e.g., $\eta_j = \delta_{j, j_0}$).
    site_coords : Array or None, optional
        Real-space site displacements $\mathbf{r}_j - \mathbf{r}_0$ of shape `(L, dim)`.
    """

    Delta: float
    Omega: float
    J: float = 1.0
    bandwidth: float = 4.0
    dim: int = 1
    kind: str = "infinite_1d_tb"
    dispersion: Array | None = None
    mode_fn: Array | None = None
    weights: Array | None = None
    hopping_matrix: Array | None = None
    coupling_vector: Array | None = None
    site_coords: Array | None = None

    def __post_init__(self):
        if float(self.Omega) < 0.0:
            raise ValueError(f"Omega must be non-negative, got {self.Omega}.")
        if float(self.J) <= 0.0:
            raise ValueError(f"J must be positive, got {self.J}.")

    @property
    def n_modes(self) -> int | None:
        """Number of discrete bath modes (or `None` for analytic infinite baths)."""
        if self.dispersion is not None:
            return int(self.dispersion.shape[0])
        if self.hopping_matrix is not None:
            return int(self.hopping_matrix.shape[0])
        return None

    def with_params(
        self,
        *,
        Delta: float | None = None,
        Omega: float | None = None,
    ) -> BosonImpurityModel:
        """Return a copy of this model with updated `Delta` and/or `Omega`."""
        return BosonImpurityModel(
            Delta=float(self.Delta if Delta is None else Delta),
            Omega=float(self.Omega if Omega is None else Omega),
            J=self.J,
            bandwidth=self.bandwidth,
            dim=self.dim,
            kind=self.kind,
            dispersion=self.dispersion,
            mode_fn=self.mode_fn,
            weights=self.weights,
            hopping_matrix=self.hopping_matrix,
            coupling_vector=self.coupling_vector,
            site_coords=self.site_coords,
        )

    @classmethod
    def chain_1d(
        cls,
        *,
        Delta: float = 0.0,
        Omega: float = 0.5,
        J: float = 1.0,
        L: int | None = None,
        boundary: str = "infinite",
    ) -> BosonImpurityModel:
        r"""Construct the 1D tight-binding boson-impurity model $\varepsilon_k = 2J(1 - \cos k)$, $\eta_j = \delta_{j,0}$.

        Parameters
        ----------
        Delta : float, optional
            Impurity detuning $\Delta$ (default `0.0`).
        Omega : float, optional
            Impurity-bath coupling strength $\Omega \ge 0$ (default `0.5`).
        J : float, optional
            Nearest-neighbor hopping amplitude $J > 0$ (default `1.0`).
        L : int or None, optional
            Number of bath sites. When `None` (or `boundary == "infinite"`), returns the
            exact infinite-bath analytic model.
        boundary : {"infinite", "periodic", "open"}, optional
            Boundary condition when `L` is specified (default `"infinite"` when `L is None`,
            else `"periodic"` if `boundary == "infinite"`).
        """
        J_f = float(J)
        if L is None or boundary == "infinite":
            return cls(
                Delta=float(Delta),
                Omega=float(Omega),
                J=J_f,
                bandwidth=4.0 * J_f,
                dim=1,
                kind="infinite_1d_tb",
            )
        L_i = int(L)
        if L_i < 2:
            raise ValueError(f"Finite 1D bath requires L >= 2, got {L}.")
        with jax.enable_x64():
            if boundary == "periodic":
                lat = lattice.PeriodicLattice.chain(L_i)
                # Shift band bottom to 0: H_bath = 2J I - J sum_<jm> (a_j^dag a_m + h.c.)
                h_hop = lat.hopping_matrix(t=J_f) + 2.0 * J_f * jnp.eye(L_i, dtype=jnp.float64)
                k_grid = 2.0 * jnp.pi * jnp.arange(L_i, dtype=jnp.float64) / L_i
                eps_k = 2.0 * J_f * (1.0 - jnp.cos(k_grid))
                eta_k = jnp.ones((L_i,), dtype=jnp.float64)
                weights = jnp.full((L_i,), 1.0 / L_i, dtype=jnp.float64)
                eta_j = jnp.zeros((L_i,), dtype=jnp.float64).at[0].set(1.0)
                idx = np.arange(L_i, dtype=np.float64)
                # Signed shortest distance on periodic ring around site 0
                dist = np.where(idx <= L_i / 2.0, idx, idx - L_i)
                coords = jnp.asarray(dist[:, None], dtype=jnp.float64)
                return cls(
                    Delta=float(Delta),
                    Omega=float(Omega),
                    J=J_f,
                    bandwidth=4.0 * J_f,
                    dim=1,
                    kind="finite_periodic",
                    dispersion=eps_k,
                    mode_fn=eta_k,
                    weights=weights,
                    hopping_matrix=h_hop,
                    coupling_vector=eta_j,
                    site_coords=coords,
                )
            if boundary == "open":
                h_hop = lattice.open_chain_hopping(L_i, t=J_f) + 2.0 * J_f * jnp.eye(
                    L_i, dtype=jnp.float64
                )
                center = L_i // 2
                eta_j = jnp.zeros((L_i,), dtype=jnp.float64).at[center].set(1.0)
                evals, evecs = jnp.linalg.eigh(h_hop)
                # Mode couplings in bath eigenbasis: eta_lambda = sqrt(L) * (U^T eta_j)_lambda
                eta_eig = jnp.sqrt(float(L_i)) * (evecs.T @ eta_j)
                weights = jnp.full((L_i,), 1.0 / L_i, dtype=jnp.float64)
                coords = jnp.asarray(
                    (np.arange(L_i, dtype=np.float64) - center)[:, None],
                    dtype=jnp.float64,
                )
                return cls(
                    Delta=float(Delta),
                    Omega=float(Omega),
                    J=J_f,
                    bandwidth=float(jnp.max(evals) - jnp.min(evals)),
                    dim=1,
                    kind="finite_1d_open",
                    dispersion=evals,
                    mode_fn=eta_eig,
                    weights=weights,
                    hopping_matrix=h_hop,
                    coupling_vector=eta_j,
                    site_coords=coords,
                )
            raise ValueError(
                f"Unknown boundary {boundary!r}; expected 'infinite', 'periodic', or 'open'."
            )

    @classmethod
    def hypercube(
        cls,
        shape: tuple[int, ...],
        *,
        Delta: float = 0.0,
        Omega: float = 0.5,
        J: float = 1.0,
    ) -> BosonImpurityModel:
        r"""Construct a $d$-dimensional periodic tight-binding bath via `gaussianx.lattice.PeriodicLattice`.

        The dispersion is $\varepsilon_{\mathbf{k}} = 2J \sum_{\alpha=1}^d (1 - \cos k_\alpha)$
        with bandwidth $W = 4 d J$ and local coupling $\eta_{\mathbf{r}} = \delta_{\mathbf{r}, \mathbf{0}}$.
        """
        dims = tuple(int(s) for s in shape)
        d = len(dims)
        J_f = float(J)
        with jax.enable_x64():
            lat = lattice.PeriodicLattice.hypercube(dims)
            n_sites = lat.n_sites
            h_hop = lat.hopping_matrix(t=J_f) + (2.0 * d * J_f) * jnp.eye(
                n_sites, dtype=jnp.float64
            )
            # PeriodicLattice.dispersion(J=J, mu=0) = -2J sum_a cos(k_a)
            eps_k = lat.dispersion(J=J_f, mu=0.0) + 2.0 * d * J_f
            eps_k = jnp.maximum(eps_k, 0.0)
            eta_k = jnp.ones((n_sites,), dtype=jnp.float64)
            weights = jnp.full((n_sites,), 1.0 / n_sites, dtype=jnp.float64)
            eta_j = jnp.zeros((n_sites,), dtype=jnp.float64).at[0].set(1.0)
            coords_raw = np.asarray(lat.coords, dtype=np.float64)
            coords_wrapped = np.empty_like(coords_raw)
            for ax, L_ax in enumerate(dims):
                c = coords_raw[:, ax]
                coords_wrapped[:, ax] = np.where(c <= L_ax / 2.0, c, c - L_ax)
            return cls(
                Delta=float(Delta),
                Omega=float(Omega),
                J=J_f,
                bandwidth=4.0 * d * J_f,
                dim=d,
                kind="finite_periodic",
                dispersion=eps_k,
                mode_fn=eta_k,
                weights=weights,
                hopping_matrix=h_hop,
                coupling_vector=eta_j,
                site_coords=jnp.asarray(coords_wrapped, dtype=jnp.float64),
            )

    @classmethod
    def from_dispersion(
        cls,
        dispersion: Array | np.ndarray,
        *,
        Delta: float = 0.0,
        Omega: float = 0.5,
        mode_fn: Array | np.ndarray | None = None,
        weights: Array | np.ndarray | None = None,
        dim: int = 1,
        J: float = 1.0,
    ) -> BosonImpurityModel:
        r"""Construct a boson-impurity model from an arbitrary discretized dispersion $\varepsilon_{\mathbf{k}}$.

        Shifted so that $\min_{\mathbf{k}} \varepsilon_{\mathbf{k}} = 0$ if necessary.
        """
        with jax.enable_x64():
            eps = jnp.asarray(dispersion, dtype=jnp.float64).ravel()
            eps_min = jnp.min(eps)
            eps = eps - eps_min
            n_m = int(eps.shape[0])
            eta = (
                jnp.ones((n_m,), dtype=jnp.float64)
                if mode_fn is None
                else jnp.asarray(mode_fn).ravel()
            )
            if weights is None:
                w = jnp.full((n_m,), 1.0 / n_m, dtype=jnp.float64)
            else:
                w = jnp.asarray(weights, dtype=jnp.float64).ravel()
                w = w / jnp.sum(w)
            bw = float(jnp.max(eps) - jnp.min(eps))
            return cls(
                Delta=float(Delta),
                Omega=float(Omega),
                J=float(J),
                bandwidth=bw,
                dim=int(dim),
                kind="custom_dispersion",
                dispersion=eps,
                mode_fn=eta,
                weights=w,
            )


def folded_half_chain_hamiltonian(
    M: int,
    *,
    J: float = 1.0,
) -> tuple[Array, Array, Array]:
    r"""Build the exact reflection-folded even-parity half-chain bath Hamiltonian.

    For a symmetric 1D tight-binding chain $j \in \{-M, \dots, M\}$ ($L = 2M + 1$ sites)
    coupled to the impurity at $j = 0$, the unitary even/odd transformation
    $c_0 = a_0$, $c_r = (a_r + a_{-r})/\sqrt{2}$, $d_r = (a_r - a_{-r})/\sqrt{2}$
    ($r = 1, \dots, M$) decouples all odd modes $d_r$ from the impurity.
    The exact ground state in every $N$-excitation sector lives purely in the $(M + 1)$-site
    even half-chain with nearest-neighbor couplings $t_0 = \sqrt{2} J$ between $c_0$ and
    $c_1$ and $t_r = J$ for $r \ge 1$.

    Returns
    -------
    h_half : Array
        Single-particle bath Hamiltonian of shape `(M + 1, M + 1)` with band bottom shifted
        by $+2J$.
    eta_half : Array
        Impurity coupling vector $(1, 0, \dots, 0)^\top$ of shape `(M + 1,)`.
    radii : Array
        Radial site distances $r = (0, 1, \dots, M)$ of shape `(M + 1,)`.
    """
    M_i = int(M)
    if M_i < 1:
        raise ValueError(f"M must be >= 1, got {M}.")
    J_f = float(J)
    with jax.enable_x64():
        n = M_i + 1
        diag = jnp.full((n,), 2.0 * J_f, dtype=jnp.float64)
        off = jnp.full((n - 1,), -J_f, dtype=jnp.float64).at[0].set(-math.sqrt(2.0) * J_f)
        h_half = jnp.diag(diag) + jnp.diag(off, k=1) + jnp.diag(off, k=-1)
        eta_half = jnp.zeros((n,), dtype=jnp.float64).at[0].set(1.0)
        radii = jnp.arange(n, dtype=jnp.float64)
        return h_half, eta_half, radii


# ---------------------------------------------------------------------------
# Single-excitation bound state (Section III.A) & Regime Analysis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SingleBoundStateResult:
    r"""Exact single-excitation bound state $|B_1\rangle$ (Section III.A, Eq. 4)."""

    energy: float
    binding_energy: float
    u_e: float
    x_decay: float | None
    xi_1: float
    I0: float
    exists: bool
    residual: float
    bath_amplitudes: Array | None = None


def binding_energy_tilde(E_N: float, Delta: float) -> float:
    r"""Modified ground-state binding energy $\widetilde{E}_N = |E_N - \Theta(-\Delta)\Delta|$ (Section IV)."""
    shift = float(Delta) if float(Delta) < 0.0 else 0.0
    return abs(float(E_N) - shift)


def infrared_integral(model: BosonImpurityModel) -> float:
    r"""Evaluate the infrared existence integral $I_0 = \int \frac{d^d\mathbf{k}}{(2\pi)^d} \frac{|\eta_{\mathbf{k}}|^2}{\varepsilon_{\mathbf{k}}}$ (Eq. 5)."""
    if model.kind == "infinite_1d_tb":
        return math.inf
    if model.dispersion is None or model.mode_fn is None or model.weights is None:
        return math.inf
    eps = np.asarray(model.dispersion, dtype=np.float64)
    eta2 = np.abs(np.asarray(model.mode_fn)) ** 2
    w = np.asarray(model.weights, dtype=np.float64)
    zero_mask = eps <= 1e-14
    if np.any(zero_mask & (eta2 > 1e-14)):
        return math.inf
    pos = ~zero_mask
    return float(np.sum(w[pos] * eta2[pos] / eps[pos]))


def f1_secular(model: BosonImpurityModel, E: float | Array) -> Array:
    r"""Evaluate the single-excitation secular function $F_1(E)$ (Eq. 4) for $E < 0$.

    $$
    F_1(E) = E - \Delta - \Omega^2 \int \frac{d^d\mathbf{k}}{(2\pi)^d}
             \frac{|\eta_{\mathbf{k}}|^2}{E - \varepsilon_{\mathbf{k}}}.
    $$
    """
    E_j = jnp.asarray(E, dtype=jnp.float64)
    if model.kind == "infinite_1d_tb":
        # int dk/(2pi) 1/(E - 2J(1 - cos k)) = -1 / sqrt((-E)(4J - E)) for E < 0
        u = -E_j
        self_energy = -(model.Omega**2) / jnp.sqrt(u * (4.0 * model.J + u))
        return E_j - model.Delta - self_energy
    if model.dispersion is None or model.mode_fn is None or model.weights is None:
        raise ValueError("Discrete model requires dispersion, mode_fn, and weights.")
    eta2 = jnp.abs(model.mode_fn) ** 2
    self_energy = (model.Omega**2) * jnp.sum(model.weights * eta2 / (E_j - model.dispersion))
    return E_j - model.Delta - self_energy


def solve_single_bound_state(
    model: BosonImpurityModel,
    *,
    xtol: float = 1e-13,
) -> SingleBoundStateResult:
    r"""Solve $F_1(E_1) = 0$ for the exact lower single-excitation bound state ($E_1 < 0$).

    Uses `gaussianx.solvers.bracketed` (Chandrupatla's method) on a guaranteed sign-changing
    interval $[E_{\mathrm{lo}}, E_{\mathrm{hi}}] \subset (-\infty, 0)$.
    """
    with jax.enable_x64():
        I0 = infrared_integral(model)
        if model.Omega == 0.0:
            if model.Delta < 0.0:
                return SingleBoundStateResult(
                    energy=float(model.Delta),
                    binding_energy=0.0,
                    u_e=1.0,
                    x_decay=0.0 if model.kind == "infinite_1d_tb" else None,
                    xi_1=0.0,
                    I0=I0,
                    exists=True,
                    residual=0.0,
                )
            return SingleBoundStateResult(
                energy=0.0,
                binding_energy=0.0,
                u_e=0.0,
                x_decay=None,
                xi_1=math.inf,
                I0=I0,
                exists=False,
                residual=0.0,
            )

        # Existence test: F_1(0^-) = -Delta + Omega^2 * I_0 > 0
        if math.isfinite(I0):
            f0 = -model.Delta + (model.Omega**2) * I0
            if f0 <= 0.0:
                return SingleBoundStateResult(
                    energy=0.0,
                    binding_energy=0.0,
                    u_e=0.0,
                    x_decay=None,
                    xi_1=math.inf,
                    I0=I0,
                    exists=False,
                    residual=float(abs(f0)),
                )

        # Lower bracket strictly below the Jaynes-Cummings lower bound
        e_jc = 0.5 * (model.Delta - math.sqrt(model.Delta**2 + 4.0 * model.Omega**2))
        lo = min(e_jc - 1.0, -1.0)
        while float(f1_secular(model, lo)) >= 0.0:
            lo *= 2.0

        # Upper bracket close enough to 0^- that F_1(hi) > 0
        hi = -min(1e-12, 0.25 * abs(e_jc))
        if hi == 0.0:
            hi = -1e-12
        for _ in range(120):
            if float(f1_secular(model, hi)) > 0.0:
                break
            hi *= 0.1

        if float(f1_secular(model, hi)) <= 0.0:
            return SingleBoundStateResult(
                energy=0.0,
                binding_energy=0.0,
                u_e=0.0,
                x_decay=None,
                xi_1=math.inf,
                I0=I0,
                exists=False,
                residual=abs(float(f1_secular(model, hi))),
            )

        E1_arr, _, res_arr = solvers.bracketed(
            lambda e: f1_secular(model, e),
            jnp.asarray(lo, dtype=jnp.float64),
            jnp.asarray(hi, dtype=jnp.float64),
            xtol=xtol,
            max_steps=200,
        )
        E1 = float(E1_arr)
        res = abs(float(res_arr))

        if model.kind == "infinite_1d_tb":
            u = -E1
            # dSigma/dE = -Omega^2 * (2J + u) / (u(4J + u))^(3/2)
            denom_int = (model.Omega**2) * (2.0 * model.J + u) / ((u * (4.0 * model.J + u)) ** 1.5)
            u_e = 1.0 / math.sqrt(1.0 + denom_int)
            # x + x^{-1} = 2 - E1/J = 2 + u/J
            s = 1.0 + 0.5 * u / model.J
            x_decay = s - math.sqrt(s * s - 1.0)
            # Single exponential phi(j) propto x^{|j|} => xi_1 = sqrt(2) * x / (1 - x^2)
            xi_1 = math.sqrt(2.0) * x_decay / max(1.0 - x_decay * x_decay, 1e-300)
            return SingleBoundStateResult(
                energy=E1,
                binding_energy=binding_energy_tilde(E1, model.Delta),
                u_e=u_e,
                x_decay=x_decay,
                xi_1=xi_1,
                I0=I0,
                exists=True,
                residual=res,
                bath_amplitudes=None,
            )

        # Finite / general dispersion
        eta2 = jnp.abs(model.mode_fn) ** 2
        denom_int = float(
            (model.Omega**2) * jnp.sum(model.weights * eta2 / ((E1 - model.dispersion) ** 2))
        )
        u_e = 1.0 / math.sqrt(1.0 + denom_int)
        f_k = model.Omega * jnp.sqrt(model.weights) * model.mode_fn * u_e / (E1 - model.dispersion)

        # Real-space amplitudes and localization length when hopping_matrix is available
        xi_1 = math.nan
        bath_amp = f_k
        if model.hopping_matrix is not None and model.coupling_vector is not None:
            n_b = int(model.hopping_matrix.shape[0])
            f_r = jnp.linalg.solve(
                E1 * jnp.eye(n_b, dtype=jnp.float64) - model.hopping_matrix,
                model.Omega * u_e * model.coupling_vector,
            )
            bath_amp = f_r
            if model.site_coords is not None:
                r2 = jnp.sum(model.site_coords**2, axis=-1)
                p_r = jnp.abs(f_r) ** 2
                p_tot = float(jnp.sum(p_r))
                xi_1 = float(jnp.sqrt(jnp.sum(r2 * p_r) / p_tot)) if p_tot > 1e-30 else 0.0

        return SingleBoundStateResult(
            energy=E1,
            binding_energy=binding_energy_tilde(E1, model.Delta),
            u_e=u_e,
            x_decay=None,
            xi_1=xi_1,
            I0=I0,
            exists=True,
            residual=res,
            bath_amplitudes=bath_amp,
        )


# ---------------------------------------------------------------------------
# Strong-coupling (JC), weak-coupling (PG/PE), and Table I scaling regimes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JaynesCummingsResult:
    r"""Strong-coupling Jaynes–Cummings bound state ($\Omega \gg |\Delta|, W$, Section III.B)."""

    N: int
    energy: float
    binding_energy: float
    alpha: float
    beta: float


def jaynes_cummings_bound_state(N: int, Delta: float, Omega: float) -> JaynesCummingsResult:
    r"""Exact strong-coupling Jaynes–Cummings limit $E_N = (\Delta - \sqrt{\Delta^2 + 4 N \Omega^2}) / 2$."""
    N_i = int(N)
    if N_i < 1:
        raise ValueError(f"Excitation number N must be >= 1, got {N}.")
    D = float(Delta)
    W_c = float(Omega)
    root = math.sqrt(D * D + 4.0 * N_i * W_c * W_c)
    E_N = 0.5 * (D - root)
    if W_c == 0.0:
        alpha, beta = (1.0, 0.0) if D <= 0.0 else (0.0, 1.0)
    else:
        a_raw = abs(E_N)
        b_raw = -math.sqrt(N_i) * W_c
        nrm = math.hypot(a_raw, b_raw)
        alpha, beta = a_raw / nrm, b_raw / nrm
    return JaynesCummingsResult(
        N=N_i,
        energy=E_N,
        binding_energy=binding_energy_tilde(E_N, D),
        alpha=alpha,
        beta=beta,
    )


@dataclass(frozen=True)
class PerturbativeBoundStateResult:
    r"""Weak-coupling Fröhlich-transformed PG ($\Delta < 0$) or PE ($\Delta > W$) bound state (App. A)."""

    N: int
    regime: str
    energy: float
    binding_energy: float
    E1_single: float
    E1_eff: float
    exists: bool
    F_N_zero: float


def _frohlich_effective_secular(
    model: BosonImpurityModel,
    E: float | Array,
) -> Array:
    r"""Exact Fröhlich-transformed $2 \times 2$ determinant $F_N^s(E) = (1 - J_1(E))^2 - J_0(E) J_2(E)$ (App. A).

    Valid for both PG ($\Delta < 0$) and PE ($\Delta > W$) with $E < 0$, where all three
    integrals $J_m(E) = \frac{\Omega^2}{2}\int \frac{|\eta_{\mathbf{k}}|^2}{(\varepsilon_{\mathbf{k}} - E)|\Delta - \varepsilon_{\mathbf{k}}|^m}$
    are strictly positive and evaluated without $I_0^2$ cancellation.
    """
    E_j = jnp.asarray(E, dtype=jnp.float64)
    D = float(model.Delta)
    if model.kind == "infinite_1d_tb":
        # g(u) = int dk/(2pi) 1/(eps_k - u) for u < 0 or u > 4J
        # For u < 0:  g(u) = +1 / sqrt((-u)(4J - u))
        # For u > 4J: g(u) = -1 / sqrt(u(u - 4J))
        # Let sgn = -1 if D < 0 (PG: |D - eps| = eps - D) else +1 (PE: |D - eps| = D - eps)
        u_E = -E_j
        g_E = 1.0 / jnp.sqrt(u_E * (4.0 * model.J + u_E))
        J0_E = 0.5 * (model.Omega**2) * g_E
        if D < 0.0:
            u_D = -D
            g_D = 1.0 / math.sqrt(u_D * (4.0 * model.J + u_D))
            # g'(D) = int 1/(eps - D)^2 = (2J + u_D) / (u_D(4J + u_D))^(3/2)
            gp_D = (2.0 * model.J + u_D) / ((u_D * (4.0 * model.J + u_D)) ** 1.5)
            delta = u_D + E_j  # = |D| + E = E - D
            a = 0.5 * (model.Omega**2) * g_D
            b = 0.5 * (model.Omega**2) * gp_D
            # Exact algebraic identity cancelling J0(E)^2:
            # (1 - J1)^2 - J0*J2 = (1 + a/delta)^2 - (J0/delta)*(2 + a/delta - b)
            return (1.0 + a / delta) ** 2 - (J0_E / delta) * (2.0 + a / delta - b)
        else:
            # PE: D > 4J, |D - eps| = D - eps = -(eps - D) > 0
            # 1/((eps - E)(D - eps)) = 1/(D - E) * (1/(eps - E) + 1/(D - eps))
            g_D_pos = 1.0 / math.sqrt(D * (D - 4.0 * model.J))  # int 1/(D - eps) > 0
            gp_D_pos = (D - 2.0 * model.J) / ((D * (D - 4.0 * model.J)) ** 1.5)  # int 1/(D - eps)^2 > 0
            delta = D - E_j
            a = 0.5 * (model.Omega**2) * g_D_pos
            b = 0.5 * (model.Omega**2) * gp_D_pos
            # J1 = (J0 + a)/delta, J2 = (J1 + b)/delta -> (1 - J1)^2 - J0 J2 = (1 - a/delta)^2 - (J0/delta)*(2 - a/delta + b)
            return (1.0 - a / delta) ** 2 - (J0_E / delta) * (2.0 - a / delta + b)

    if model.dispersion is None or model.mode_fn is None or model.weights is None:
        raise ValueError("Discrete model requires dispersion, mode_fn, and weights.")
    eta2 = jnp.abs(model.mode_fn) ** 2
    denom_E = model.dispersion - E_j
    denom_D = jnp.abs(D - model.dispersion)
    pref = 0.5 * (model.Omega**2) * model.weights * eta2
    J0 = jnp.sum(pref / denom_E)
    J1 = jnp.sum(pref / (denom_E * denom_D))
    J2 = jnp.sum(pref / (denom_E * (denom_D**2)))
    return (1.0 - J1) ** 2 - J0 * J2


def perturbative_pg_pe_bound_state(
    model: BosonImpurityModel,
    N: int,
    *,
    xtol: float = 1e-12,
) -> PerturbativeBoundStateResult:
    r"""Solve the weak-coupling Fröhlich effective Hamiltonian (Section III.B & Appendix A).

    Applies in the Perturbative Ground (PG, $\Delta < 0$) and Perturbative Excited
    (PE, $\Delta > W$) regimes where $|\Delta - \varepsilon_{\mathbf{k}}| > 0$ across
    the entire bath spectrum.

    - PG ($\Delta < 0$): $E_N^e = E_1 + (N - 1) E_1^e$.
    - PE ($\Delta > W$): $E_N^g = N E_1^g$.
    """
    N_i = int(N)
    if N_i < 1:
        raise ValueError(f"Excitation number N must be >= 1, got {N}.")
    D = float(model.Delta)
    if D < 0.0:
        regime = "PG"
    elif D > model.bandwidth:
        regime = "PE"
    else:
        raise ValueError(
            f"Fröhlich PG/PE expansion requires Delta < 0 (PG) or Delta > W={model.bandwidth} (PE); "
            f"got Delta={D}."
        )

    with jax.enable_x64():
        s1 = solve_single_bound_state(model, xtol=xtol)
        I0 = s1.I0
        if model.Omega == 0.0:
            E_N = D if regime == "PG" else 0.0
            return PerturbativeBoundStateResult(
                N=N_i,
                regime=regime,
                energy=E_N,
                binding_energy=binding_energy_tilde(E_N, D),
                E1_single=s1.energy,
                E1_eff=0.0,
                exists=(regime == "PG"),
                F_N_zero=1.0,
            )

        if math.isfinite(I0):
            F_zero = float(_frohlich_effective_secular(model, -1e-15))
            if F_zero >= 0.0:
                return PerturbativeBoundStateResult(
                    N=N_i,
                    regime=regime,
                    energy=s1.energy if regime == "PG" else 0.0,
                    binding_energy=binding_energy_tilde(
                        s1.energy if regime == "PG" else 0.0, D
                    ),
                    E1_single=s1.energy,
                    E1_eff=0.0,
                    exists=False,
                    F_N_zero=F_zero,
                )
        else:
            F_zero = -math.inf

        # Bracket the root E1_eff < 0 of F_N^s(E) = 0 where F_N^s(-inf) = +1, F_N^s(0^-) < 0.
        # In PG, the pole at delta = |D| + E = 0 sits at E = D < 0, so restrict lo > D!
        hi = -1e-14
        for _ in range(80):
            if float(_frohlich_effective_secular(model, hi)) < 0.0:
                break
            hi *= 0.1

        if regime == "PG":
            # Look between (1 - eps) * D and hi for the root where F > 0 on left
            lo = max(0.5 * D, -max(1.0, model.Omega**2 / max(abs(D), 1e-6)))
            for _ in range(100):
                if float(_frohlich_effective_secular(model, lo)) > 0.0:
                    break
                lo = 0.5 * (lo + D)
        else:
            lo = -max(1.0, model.Omega**2 / max(D - model.bandwidth, 1e-6))
            for _ in range(100):
                if float(_frohlich_effective_secular(model, lo)) > 0.0:
                    break
                lo *= 2.0

        E_eff_arr, _, _ = solvers.bracketed(
            lambda e: _frohlich_effective_secular(model, e),
            jnp.asarray(lo, dtype=jnp.float64),
            jnp.asarray(hi, dtype=jnp.float64),
            xtol=xtol,
            max_steps=200,
        )
        E_eff = float(E_eff_arr)
        E_N = s1.energy + (N_i - 1) * E_eff if regime == "PG" else N_i * E_eff
        return PerturbativeBoundStateResult(
            N=N_i,
            regime=regime,
            energy=E_N,
            binding_energy=binding_energy_tilde(E_N, D),
            E1_single=s1.energy,
            E1_eff=E_eff,
            exists=True,
            F_N_zero=F_zero,
        )


def classify_regime(Delta: float, Omega: float, W: float = 4.0) -> str:
    r"""Classify $(\Delta, \Omega)$ into the five Fig. 1(b) scaling regimes (`PG`, `NP_I`, `NP_II`, `PE`, `JC`).

    Boundaries follow Fig. 1(b) of `arXiv:1512.07238`:

    - `JC`: $\Omega > \max(W, -\Delta, \Delta - W)$ (strong coupling, Jaynes–Cummings).
    - `PG`: $\Delta < 0$ and $\Omega \le -\Delta$ (perturbative ground, $\Omega < W$).
    - `NP_I`: $\Omega \le W$ and $|\Delta| < \Omega$ (non-perturbative I, $\widetilde{E}_N \propto \Omega^{4/3}$).
    - `NP_II`: $\Omega \le W$, $\Delta \ge \Omega$, and $\Omega > \Delta - W$ (non-perturbative II, Gutzwiller condensate).
    - `PE`: $\Delta > W$ and $\Omega \le \Delta - W$ (perturbative excited).
    """
    D = float(Delta)
    Om = float(Omega)
    W_f = float(W)
    if Om > W_f and Om > -D and Om > D - W_f:
        return "JC"
    if D < 0.0 and Om <= -D:
        return "PG"
    if D > W_f and Om <= D - W_f:
        return "PE"
    if abs(D) < Om:
        return "NP_I"
    return "NP_II"


def table1_asymptotics_1d(N: int, Delta: float, Omega: float, *, J: float = 1.0) -> dict[str, float]:
    r"""Weak-coupling ($\Omega \ll W = 4J$) analytical asymptotics for the 1D tight-binding model (Table I).

    Corrects two typographical slips in published Table I of `arXiv:1512.07238`:

    - PG leading energy shift is $-\Omega^2 / \sqrt{|\Delta|(|\Delta| + 4J)}$ (published Table I
      prints an extra factor of 4 inside the square root).
    - PG second decay scale is $1 - x_2 = \frac{|\Delta|}{2J}(\sqrt{1 + 4J/|\Delta|} - 1)$
      (published Table I prints $\frac{\Delta}{2J}(1 + \sqrt{1 - 4J^2/\Delta^2})$).
    - Normalization factors in $|\alpha|$ (PG) and $|\beta|$ (PE/NP$_{\mathrm{II}}$) carry
      the exact $1/2$ Taylor factor from $\sqrt{1 - c^2}$.
    """
    N_i = int(N)
    D = float(Delta)
    Om = float(Omega)
    J_f = float(J)
    out: dict[str, float] = {}
    if D < 0.0:
        ad = abs(D)
        e_shift = (Om**2) / math.sqrt(ad * (ad + 4.0 * J_f))
        e_eff = (Om**4) / (4.0 * ad * ad * J_f)
        out["E_tilde_PG"] = e_shift + (N_i - 1) * e_eff
        out["E_tilde_PG_leading"] = e_shift
        out["one_minus_x1_PG"] = (Om**2) / (2.0 * ad * J_f)
        out["one_minus_x2_PG"] = (ad / (2.0 * J_f)) * (math.sqrt(1.0 + 4.0 * J_f / ad) - 1.0)
        # d_gamma^2 = int dk/(2pi) 1/(Delta - eps_k)^2 = (2J + |Delta|) / (|Delta|(|Delta|+4J))^(3/2)
        d_gamma2 = (2.0 * J_f + ad) / ((ad * (ad + 4.0 * J_f)) ** 1.5)
        out["gamma_PG"] = math.sqrt(d_gamma2) * Om
        out["alpha_PG"] = 1.0 - 0.5 * d_gamma2 * (Om**2)
    elif D > 0.0:
        out["E_tilde_NPII_PE"] = N_i * (Om**4) / (4.0 * D * D * J_f)
        out["one_minus_x1_NPII_PE"] = (Om**2) / (2.0 * D * J_f)
        # In NP_II / PE, <e| amplitude alpha ~ sqrt(N) * Omega * I_A / Delta ~ sqrt(N) * Omega^2 / (Delta^(3/2) J^(1/2))
        d_alpha = math.sqrt(N_i) / (math.sqrt(2.0 * J_f) * (D**1.5))
        out["alpha_NPII_PE"] = d_alpha * (Om**2)
        out["beta_NPII_PE"] = 1.0 - 0.5 * (d_alpha**2) * (Om**4)
    # Resonant NP_I single-excitation exact scaling E_1 = -(Omega^4 / (4J))^(1/3)
    out["E1_NPI_exact"] = (Om**4 / (4.0 * J_f)) ** (1.0 / 3.0)
    out["xi1_NPI_exact"] = (J_f / Om) ** (2.0 / 3.0) / (2.0 ** (1.0 / 6.0))
    return out


# ---------------------------------------------------------------------------
# Non-Gaussian Two-Collective-Mode Variational Ansatz (Eqs. 11–14, App. C)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VariationalBoundState:
    r"""Optimized two-collective-mode variational $N$-excitation bound state $|B_N\rangle$.

    Attributes
    ----------
    N : int
        Total excitation number $N \ge 1$.
    energy : float
        Variational ground-state energy $E_N = (N - 1) h_{AA} + \lambda_0$.
    binding_energy : float
        Modified binding energy $\widetilde{E}_N = |E_N - \Theta(-\Delta)\Delta|$.
    alpha, beta, gamma : float
        Normalized Rayleigh–Ritz eigenvector $v = (\alpha, \beta, \gamma)^\top$
        with $\alpha \ge 0$ and $\alpha^2 + \beta^2 + \gamma^2 = 1$.
    e1, e2 : float
        Variational pole energies $e_1, e_2 < 0$ defining the two basis modes
        $\eta_{\mathbf{k}} / (e_\mu - \varepsilon_{\mathbf{k}})$.
    x1, x2 : float or None
        For the 1D tight-binding bath, exponential decay factors $x_\mu \in (0, 1)$
        satisfying $x_\mu + x_\mu^{-1} = 2 - e_\mu / J$ (ordered $x_1 \le x_2$).
    t_A, t_B : float
        Mixing ratios $t_M = c_{M,2} / c_{M,1}$ in Eq. (C10)–(C11).
    c_A, c_B : tuple[float, float]
        Normalized basis expansion coefficients $(c_{M,1}, c_{M,2})$ for $M \in \{A, B\}$.
    xi_g, xi_e : float
        Localization lengths $\xi_g$ and $\xi_e$ (Eq. 15). For $N = 1$, $\xi_e = 0.0$.
    p_plus, p_minus : float
        Exact two nonzero eigenvalues $p_\pm = \frac{1}{2}[N \pm \sqrt{N^2 - 4(N-1)(1-\beta^2)^2}]$
        of the full bath + impurity correlation matrix $G_{jm}$ (Eq. 16).
    bath_trace : float
        Trace of the bath-only correlation matrix $\mathrm{Tr}\,\langle a_i^\dagger a_j\rangle = N - \alpha^2$.
    h_AA, h_AB, h_BB, I_A, I_B : float
        Single-particle matrix elements entering $\mathcal{E}_0$ (Eq. C2).
    residual : float
        Stationarity residual $\max|\nabla E|$ returned by `gaussianx.minimizers.lbfgs`.
    converged : bool
        Whether the L-BFGS optimizer reached `gtol`.
    phi_A, phi_B : Array or None
        Discrete normalized mode amplitudes on finite baths (when applicable).
    """

    N: int
    energy: float
    binding_energy: float
    alpha: float
    beta: float
    gamma: float
    e1: float
    e2: float
    x1: float | None
    x2: float | None
    t_A: float
    t_B: float
    c_A: tuple[float, float]
    c_B: tuple[float, float]
    xi_g: float
    xi_e: float
    p_plus: float
    p_minus: float
    bath_trace: float
    h_AA: float
    h_AB: float
    h_BB: float
    I_A: float
    I_B: float
    residual: float
    converged: bool
    phi_A: Array | None = None
    phi_B: Array | None = None


def _infinite_1d_orthonormal_elements(
    d1: Array,
    d2: Array,
    J: float = 1.0,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    r"""Singularity-free closed-form Gram–Schmidt matrix elements for the infinite 1D bath.

    Parameterizes $x_\mu = 1 - d_\mu \in (0, 1)$ with $d_\mu = 1 - x_\mu \in (0, 1)$.
    With basis modes $\phi_\mu(j) = \sqrt{(1 - x_\mu^2)/(1 + x_\mu^2)} x_\mu^{|j|}$,
    sets $u_1 = \phi_1$ and $u_2 = (\phi_2 - s_{12} \phi_1) / [(x_2 - x_1) D_{12}]$ where
    the exact factor $(x_2 - x_1)$ is cancelled analytically in every matrix element.

    Returns `(I1, I2, K11, K12, K22, X11, X12, X22)` with zero subtraction cancellation
    even as $d_1 \to d_2$ or $d_\mu \to 0^+$.
    """
    x1 = 1.0 - d1
    x2 = 1.0 - d2
    a1 = 1.0 + x1 * x1
    b1 = d1 * (2.0 - d1)  # 1 - x1^2
    b2 = d2 * (2.0 - d2)  # 1 - x2^2
    p = x1 * x2
    c = 1.0 + p * p
    m1 = d1 + d2 - d1 * d2  # 1 - x1 * x2

    I1 = jnp.sqrt(b1 / a1)
    I2 = -x1 * jnp.sqrt(2.0 * b2 / (a1 * c))

    K11 = 2.0 * J * (d1 * d1) / a1
    K12 = -J * (b1**1.5) * jnp.sqrt(2.0 * b2) / (a1 * jnp.sqrt(c))
    # Strictly positive sum of products — zero cancellation!
    K22 = (
        2.0
        * J
        * d2
        / (a1 * c)
        * (d2 * (1.0 + x1 + d1 * x1 * x1) + d1 * x2 * ((1.0 + x1) ** 3))
    )

    # Exact second-moment matrix elements <u_a | j^2 | u_b>
    X11 = 2.0 * x1 * x1 / (b1 * b1)
    q_x12 = d2 + d1 * x2 * (1.0 + x1 + x1 * x1)  # = 1 - x1^3 * x2 > 0
    X12 = jnp.sqrt(2.0 * b2 / (c * (b1**3))) * x1 * (1.0 + p) * q_x12 / (m1 * m1)

    C_mat = jnp.asarray(_C_X22_INT, dtype=jnp.float64)
    pows_d1 = jnp.power(d1, jnp.arange(7, dtype=jnp.float64))
    pows_d2 = jnp.power(d2, jnp.arange(9, dtype=jnp.float64))
    q_x22 = pows_d1 @ C_mat @ pows_d2
    X22 = q_x22 / (c * b1 * (b2 * b2) * (m1 * m1))

    return I1, I2, K11, K12, K22, X11, X12, X22


def infinite_1d_overlaps(e1: float | Array, e2: float | Array, *, J: float = 1.0) -> Array:
    r"""Exact infinite-1D bath overlap matrix $\mathcal{N}_{\mu\nu}(e_1, e_2)$ (Eq. C9).

    $$
    \mathcal{N}_{\mu\nu} = \int_{-\pi}^{\pi} \frac{dk}{2\pi}
      \frac{1}{(e_\mu - 2J(1 - \cos k))(e_\nu - 2J(1 - \cos k))}.
    $$
    """
    e1_j = jnp.asarray(e1, dtype=jnp.float64)
    e2_j = jnp.asarray(e2, dtype=jnp.float64)
    u1, u2 = -e1_j / J, -e2_j / J
    s1, s2 = 1.0 + 0.5 * u1, 1.0 + 0.5 * u2
    x1 = s1 - jnp.sqrt(s1 * s1 - 1.0)
    x2 = s2 - jnp.sqrt(s2 * s2 - 1.0)
    n11 = (x1 * x1 * (1.0 + x1 * x1)) / ((J * J) * ((1.0 - x1 * x1) ** 3))
    n22 = (x2 * x2 * (1.0 + x2 * x2)) / ((J * J) * ((1.0 - x2 * x2) ** 3))
    n12 = (x1 * x2 * (1.0 + x1 * x2)) / (
        (J * J) * (1.0 - x1 * x1) * (1.0 - x2 * x2) * (1.0 - x1 * x2)
    )
    return jnp.array([[n11, n12], [n12, n22]], dtype=jnp.float64)


def _infinite_1d_variational_energy_raw(
    params: Array,
    N_f: float | Array,
    Delta: float | Array,
    Omega: float | Array,
    J: float | Array,
) -> Array:
    """Smooth, compiled infinite-1D variational energy as a function of `(w1, w2, theta)`."""
    w1, w2, theta = params[0], params[1], params[2]
    # Clip logits softly to avoid float64 underflow at d < 1e-13
    w1_c = jnp.clip(w1, -30.0, 20.0)
    w2_c = jnp.clip(w2, -30.0, 20.0)
    d1 = jax.nn.sigmoid(w1_c)
    d2 = jax.nn.sigmoid(w2_c)
    I1, I2, K11, K12, K22, _, _, _ = _infinite_1d_orthonormal_elements(d1, d2, J=J)

    ct, st = jnp.cos(theta), jnp.sin(theta)
    IA = ct * I1 + st * I2
    IB = -st * I1 + ct * I2
    hAA = ct * ct * K11 + 2.0 * ct * st * K12 + st * st * K22
    hBB = st * st * K11 - 2.0 * ct * st * K12 + ct * ct * K22
    hAB = ct * st * (K22 - K11) + (ct * ct - st * st) * K12

    sN = jnp.sqrt(N_f)
    E0 = jnp.array(
        [
            [Delta, sN * Omega * IA, Omega * IB],
            [sN * Omega * IA, hAA, sN * hAB],
            [Omega * IB, sN * hAB, hBB],
        ],
        dtype=jnp.float64,
    )
    evals = jnp.linalg.eigvalsh(E0)
    return (N_f - 1.0) * hAA + evals[0]


def _general_orthonormal_elements(
    dispersion: Array,
    mode_fn: Array,
    weights: Array,
    e1: Array,
    e2: Array,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    r"""General arbitrary-dispersion Gram–Schmidt basis $(u_1, u_2)$ from $(e_1, e_2)$.

    Handles $e_1 \to e_2$ smoothly by switching seamlessly to the analytic derivative
    mode $\partial_e [\eta_{\mathbf{k}} / (e - \varepsilon_{\mathbf{k}})] = -\eta_{\mathbf{k}} / (e - \varepsilon_{\mathbf{k}})^2$
    whenever $|e_2 - e_1|$ is small, preventing division by zero in $\sqrt{1 - s_{12}^2}$.
    """
    eta = mode_fn
    sqrt_w = jnp.sqrt(weights)
    # Raw normalized mode 1
    raw1 = sqrt_w * eta / (e1 - dispersion)
    n1 = jnp.sqrt(jnp.sum(jnp.abs(raw1) ** 2))
    u1 = raw1 / n1

    # Mode 2: use divided difference (1/(e2-eps) - 1/(e1-eps))/(e2-e1) = -1/((e1-eps)(e2-eps))!
    # Notice: span{1/(e1-eps), 1/(e2-eps)} == span{1/(e1-eps), 1/((e1-eps)(e2-eps))} ALWAYS,
    # and the second generator NEVER becomes collinear with the first even when e1 == e2!!
    raw2 = sqrt_w * eta / ((e1 - dispersion) * (e2 - dispersion))
    proj = jnp.vdot(u1, raw2)
    orth2 = raw2 - proj * u1
    n2 = jnp.sqrt(jnp.maximum(jnp.sum(jnp.abs(orth2) ** 2), 1e-300))
    u2 = orth2 / n2

    # Note: for real eta, I_a = sum_k sqrt(w_k) * eta_k^* * u_a(k)
    I1 = jnp.real(jnp.sum(sqrt_w * jnp.conj(eta) * u1))
    I2 = jnp.real(jnp.sum(sqrt_w * jnp.conj(eta) * u2))
    K11 = jnp.real(jnp.sum(dispersion * (jnp.abs(u1) ** 2)))
    K22 = jnp.real(jnp.sum(dispersion * (jnp.abs(u2) ** 2)))
    K12 = jnp.real(jnp.sum(dispersion * jnp.conj(u1) * u2))
    return I1, I2, K11, K12, K22, u1, u2


def _general_variational_energy_raw(
    params: Array,
    N_f: float | Array,
    Delta: float | Array,
    Omega: float | Array,
    dispersion: Array,
    mode_fn: Array,
    weights: Array,
) -> Array:
    """Smooth, compiled general-dispersion variational energy over `(log_u1, log_u2, theta)`."""
    z1, z2, theta = params[0], params[1], params[2]
    e1 = -jnp.exp(jnp.clip(z1, -28.0, 12.0))
    e2 = -jnp.exp(jnp.clip(z2, -28.0, 12.0))
    I1, I2, K11, K12, K22, _, _ = _general_orthonormal_elements(
        dispersion, mode_fn, weights, e1, e2
    )
    ct, st = jnp.cos(theta), jnp.sin(theta)
    IA = ct * I1 + st * I2
    IB = -st * I1 + ct * I2
    hAA = ct * ct * K11 + 2.0 * ct * st * K12 + st * st * K22
    hBB = st * st * K11 - 2.0 * ct * st * K12 + ct * ct * K22
    hAB = ct * st * (K22 - K11) + (ct * ct - st * st) * K12

    sN = jnp.sqrt(N_f)
    E0 = jnp.array(
        [
            [Delta, sN * Omega * IA, Omega * IB],
            [sN * Omega * IA, hAA, sN * hAB],
            [Omega * IB, sN * hAB, hBB],
        ],
        dtype=jnp.float64,
    )
    return (N_f - 1.0) * hAA + jnp.linalg.eigvalsh(E0)[0]


def _correlation_eigs_from_beta(N: int, beta: float) -> tuple[float, float]:
    r"""Exact two nonzero eigenvalues $p_\pm$ of the variational full correlation matrix $G_{jm}$ (Eq. 16)."""
    disc = max(float(N * N) - 4.0 * (N - 1) * ((1.0 - beta * beta) ** 2), 0.0)
    sq = math.sqrt(disc)
    return 0.5 * (N + sq), 0.5 * (N - sq)


def _c_and_t_from_angle_1d(
    d1: float,
    d2: float,
    theta: float,
) -> tuple[tuple[float, float], tuple[float, float], float, float]:
    """Convert `(d1, d2, theta)` back to paper basis coefficients `(c_A, c_B, t_A, t_B)`."""
    x1, x2 = 1.0 - d1, 1.0 - d2
    a1, a2 = 1.0 + x1 * x1, 1.0 + x2 * x2
    b1, b2 = d1 * (2.0 - d1), d2 * (2.0 - d2)
    m1 = d1 + d2 - d1 * d2
    s12 = math.sqrt(b1 * b2 / (a1 * a2)) * (1.0 + x1 * x2) / m1
    c_val = 1.0 + (x1 * x2) ** 2
    D12 = math.sqrt(2.0 * c_val / (a1 * a2)) / m1
    dx = x2 - x1
    ct, st = math.cos(theta), math.sin(theta)
    if abs(dx) < 1e-12:
        # Degenerate poles limit: report finite limit
        return (ct, st), (-st, ct), (st / ct if abs(ct) > 1e-15 else math.inf), (
            -ct / st if abs(st) > 1e-15 else math.inf
        )
    # u1 = phi1, u2 = (phi2 - s12*phi1) / (dx * D12)
    inv_den = 1.0 / (dx * D12)
    cA1 = ct - st * s12 * inv_den
    cA2 = st * inv_den
    cB1 = -st - ct * s12 * inv_den
    cB2 = ct * inv_den
    tA = cA2 / cA1 if abs(cA1) > 1e-15 else math.copysign(math.inf, cA2)
    tB = cB2 / cB1 if abs(cB1) > 1e-15 else math.copysign(math.inf, cB2)
    return (cA1, cA2), (cB1, cB2), tA, tB


def _default_starts_1d() -> Array:
    """Deterministic multi-start grid in `(w1, w2, theta)` covering PG, NP_I, NP_II, PE, and JC."""
    pts = [
        [w1, w2, th]
        for w1 in (-15.0, -9.0, -5.0, -2.0, 0.5, 3.0)
        for w2 in (-10.0, -4.5, -1.5, 1.0)
        for th in (0.0, 0.7, -0.7)
    ]
    return jnp.asarray(pts, dtype=jnp.float64)


def _default_starts_general(bandwidth: float) -> Array:
    """Deterministic multi-start grid in `(log(-e1), log(-e2), theta)` for general dispersions."""
    scale = math.log(max(bandwidth, 1.0))
    pts = [
        [z1, z2, th]
        for z1 in (scale - 14.0, scale - 8.0, scale - 4.0, scale - 1.0, scale + 1.5)
        for z2 in (scale - 9.0, scale - 3.5, scale - 0.5, scale + 2.0)
        for th in (0.0, 0.7, -0.7)
    ]
    return jnp.asarray(pts, dtype=jnp.float64)


@jax.jit(static_argnames=("gtol", "max_steps"))
def _solve_1d_batch_jit(
    N_f: Array,
    Delta: Array,
    Omegas: Array,
    J: Array,
    starts: Array,
    *,
    gtol: float = 1e-12,
    max_steps: int = 400,
) -> tuple[Array, Array, Array, Array]:
    """Compiled `jax.vmap` multi-start L-BFGS solver over an array of `Omegas`."""

    def solve_one(Omega_i):
        def loss(p):
            return _infinite_1d_variational_energy_raw(p, N_f, Delta, Omega_i, J)

        res = jax.vmap(
            lambda x0: minimizers.lbfgs(loss, x0, gtol=gtol, max_steps=max_steps)
        )(starts)
        vals = jnp.where(jnp.isfinite(res.value), res.value, jnp.inf)
        best = jnp.argmin(vals)
        return vals[best], res.x[best], res.gradient[best], res.converged[best]

    return jax.vmap(solve_one)(Omegas)


def _assemble_1d_state(
    N: int,
    Delta: float,
    Omega: float,
    J: float,
    opt_params: np.ndarray,
    residual: float,
    converged: bool,
) -> VariationalBoundState:
    """Reconstruct full physical observables from optimal infinite-1D `(w1, w2, theta)`."""
    w1, w2, theta = float(opt_params[0]), float(opt_params[1]), float(opt_params[2])
    w1_c = min(max(w1, -30.0), 20.0)
    w2_c = min(max(w2, -30.0), 20.0)
    d1 = 1.0 / (1.0 + math.exp(-w1_c))
    d2 = 1.0 / (1.0 + math.exp(-w2_c))

    with jax.enable_x64():
        I1, I2, K11, K12, K22, X11, X12, X22 = [
            float(v)
            for v in _infinite_1d_orthonormal_elements(
                jnp.asarray(d1, dtype=jnp.float64),
                jnp.asarray(d2, dtype=jnp.float64),
                J=J,
            )
        ]

    ct, st = math.cos(theta), math.sin(theta)
    IA = ct * I1 + st * I2
    IB = -st * I1 + ct * I2
    hAA = ct * ct * K11 + 2.0 * ct * st * K12 + st * st * K22
    hBB = st * st * K11 - 2.0 * ct * st * K12 + ct * ct * K22
    hAB = ct * st * (K22 - K11) + (ct * ct - st * st) * K12

    XAA = ct * ct * X11 + 2.0 * ct * st * X12 + st * st * X22
    XBB = st * st * X11 - 2.0 * ct * st * X12 + ct * ct * X22
    XAB = ct * st * (X22 - X11) + (ct * ct - st * st) * X12

    sN = math.sqrt(float(N))
    E0 = np.array(
        [
            [Delta, sN * Omega * IA, Omega * IB],
            [sN * Omega * IA, hAA, sN * hAB],
            [Omega * IB, sN * hAB, hBB],
        ],
        dtype=np.float64,
    )
    evals, evecs = np.linalg.eigh(E0)
    v = evecs[:, 0]
    if v[0] < 0.0:
        v = -v
    alpha, beta, gamma = float(v[0]), float(v[1]), float(v[2])
    energy = (N - 1) * hAA + float(evals[0])

    # Exact localization lengths (Eq. 15):
    # <Psi_e | j^2 a_j^dag a_j | Psi_e> / <Psi_e | a_j^dag a_j | Psi_e> = XAA (for N >= 2)
    xi_e = math.sqrt(max(XAA, 0.0)) if N >= 2 else 0.0
    # <Psi_g | j^2 a_j^dag a_j | Psi_g> = (N beta^2 + (N-1) gamma^2) XAA + gamma^2 XBB + 2 sqrt(N) beta gamma XAB
    # <Psi_g | a_j^dag a_j | Psi_g> = N (beta^2 + gamma^2)
    g_weight = beta * beta + gamma * gamma
    if g_weight > 1e-30:
        num_g = (
            (N * beta * beta + (N - 1) * gamma * gamma) * XAA
            + (gamma * gamma) * XBB
            + 2.0 * sN * beta * gamma * XAB
        )
        xi_g = math.sqrt(max(num_g / (N * g_weight), 0.0))
    else:
        xi_g = 0.0

    # Pole energies e_mu = -J * d_mu^2 / x_mu
    x1, x2 = 1.0 - d1, 1.0 - d2
    e1 = -J * (d1 * d1) / x1
    e2 = -J * (d2 * d2) / x2
    c_A, c_B, t_A, t_B = _c_and_t_from_angle_1d(d1, d2, theta)

    # Canonical ordering x_small <= x_large for reported (x1, x2) and (e1, e2)
    if x1 > x2:
        x1_rep, x2_rep = x2, x1
        e1_rep, e2_rep = e2, e1
        c_A = (c_A[1], c_A[0])
        c_B = (c_B[1], c_B[0])
        t_A = 1.0 / t_A if abs(t_A) > 1e-15 else math.inf
        t_B = 1.0 / t_B if abs(t_B) > 1e-15 else math.inf
    else:
        x1_rep, x2_rep = x1, x2
        e1_rep, e2_rep = e1, e2

    p_plus, p_minus = _correlation_eigs_from_beta(N, beta)
    return VariationalBoundState(
        N=N,
        energy=energy,
        binding_energy=binding_energy_tilde(energy, Delta),
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        e1=e1_rep,
        e2=e2_rep,
        x1=x1_rep,
        x2=x2_rep,
        t_A=t_A,
        t_B=t_B,
        c_A=c_A,
        c_B=c_B,
        xi_g=xi_g,
        xi_e=xi_e,
        p_plus=p_plus,
        p_minus=p_minus,
        bath_trace=float(N) - alpha * alpha,
        h_AA=hAA,
        h_AB=hAB,
        h_BB=hBB,
        I_A=IA,
        I_B=IB,
        residual=residual,
        converged=converged,
    )


def solve_variational_bound_state(
    model: BosonImpurityModel,
    N: int,
    *,
    gtol: float = 1e-12,
    max_steps: int = 400,
    multistart: bool = True,
    init_params: Array | np.ndarray | None = None,
) -> VariationalBoundState:
    r"""Minimize the two-collective-mode variational energy $E_{\mathrm{GS}}(t_A, e_1, e_2)$ via `gaussianx.minimizers.lbfgs`.

    For the infinite 1D tight-binding model, uses the exact closed-form singularity-free
    $(d_1, d_2, \theta)$ formulation with compiled multi-start `jax.vmap`. For arbitrary
    1D/2D/3D finite or discretized baths, optimizes the general dispersion integral
    representation $\varphi_M(\mathbf{k}) \in \mathrm{span}\{\eta_{\mathbf{k}} / (e_\mu - \varepsilon_{\mathbf{k}})\}$.
    """
    N_i = int(N)
    if N_i < 1:
        raise ValueError(f"Excitation number N must be >= 1, got {N}.")

    with jax.enable_x64():
        if model.kind == "infinite_1d_tb":
            if init_params is not None and not multistart:
                starts = jnp.asarray(init_params, dtype=jnp.float64).reshape(1, 3)
            else:
                starts = _default_starts_1d()
                if init_params is not None:
                    starts = jnp.concatenate(
                        [starts, jnp.asarray(init_params, dtype=jnp.float64).reshape(1, 3)],
                        axis=0,
                    )
            _, xs, grads, convs = _solve_1d_batch_jit(
                jnp.asarray(float(N_i), dtype=jnp.float64),
                jnp.asarray(float(model.Delta), dtype=jnp.float64),
                jnp.asarray([float(model.Omega)], dtype=jnp.float64),
                jnp.asarray(float(model.J), dtype=jnp.float64),
                starts,
                gtol=gtol,
                max_steps=max_steps,
            )
            return _assemble_1d_state(
                N=N_i,
                Delta=float(model.Delta),
                Omega=float(model.Omega),
                J=float(model.J),
                opt_params=np.asarray(xs[0], dtype=np.float64),
                residual=float(grads[0]),
                converged=bool(convs[0]),
            )

        # General dispersion / finite lattice
        if model.dispersion is None or model.mode_fn is None or model.weights is None:
            raise ValueError("Discrete model requires dispersion, mode_fn, and weights.")
        eps = jnp.asarray(model.dispersion, dtype=jnp.float64)
        eta = jnp.asarray(model.mode_fn)
        w = jnp.asarray(model.weights, dtype=jnp.float64)
        N_f = jnp.asarray(float(N_i), dtype=jnp.float64)
        D_f = jnp.asarray(float(model.Delta), dtype=jnp.float64)
        Om_f = jnp.asarray(float(model.Omega), dtype=jnp.float64)

        if init_params is not None and not multistart:
            starts = jnp.asarray(init_params, dtype=jnp.float64).reshape(1, 3)
        else:
            starts = _default_starts_general(model.bandwidth)
            if init_params is not None:
                starts = jnp.concatenate(
                    [starts, jnp.asarray(init_params, dtype=jnp.float64).reshape(1, 3)],
                    axis=0,
                )

        def loss_gen(p):
            return _general_variational_energy_raw(p, N_f, D_f, Om_f, eps, eta, w)

        res = jax.jit(
            jax.vmap(lambda x0: minimizers.lbfgs(loss_gen, x0, gtol=gtol, max_steps=max_steps))
        )(starts)
        vals = jnp.where(jnp.isfinite(res.value), res.value, jnp.inf)
        best = int(jnp.argmin(vals))
        opt_p = np.asarray(res.x[best], dtype=np.float64)
        grad_res = float(res.gradient[best])
        conv = bool(res.converged[best])

        z1, z2, theta = float(opt_p[0]), float(opt_p[1]), float(opt_p[2])
        e1 = -math.exp(min(max(z1, -28.0), 12.0))
        e2 = -math.exp(min(max(z2, -28.0), 12.0))
        I1, I2, K11, K12, K22, u1, u2 = _general_orthonormal_elements(
            eps, eta, w, jnp.asarray(e1), jnp.asarray(e2)
        )
        I1_f, I2_f = float(I1), float(I2)
        K11_f, K12_f, K22_f = float(K11), float(K12), float(K22)
        ct, st = math.cos(theta), math.sin(theta)
        IA = ct * I1_f + st * I2_f
        IB = -st * I1_f + ct * I2_f
        hAA = ct * ct * K11_f + 2.0 * ct * st * K12_f + st * st * K22_f
        hBB = st * st * K11_f - 2.0 * ct * st * K12_f + ct * ct * K22_f
        hAB = ct * st * (K22_f - K11_f) + (ct * ct - st * st) * K12_f

        phiA_k = ct * u1 + st * u2
        phiB_k = -st * u1 + ct * u2

        sN = math.sqrt(float(N_i))
        E0 = np.array(
            [
                [model.Delta, sN * model.Omega * IA, model.Omega * IB],
                [sN * model.Omega * IA, hAA, sN * hAB],
                [model.Omega * IB, sN * hAB, hBB],
            ],
            dtype=np.float64,
        )
        evals, evecs = np.linalg.eigh(E0)
        v = evecs[:, 0]
        if v[0] < 0.0:
            v = -v
        alpha, beta, gamma = float(v[0]), float(v[1]), float(v[2])
        energy = (N_i - 1) * hAA + float(evals[0])

        # Compute real-space modes & localization lengths when finite lattice is present
        phiA_out = phiA_k
        phiB_out = phiB_k
        xi_g, xi_e = math.nan, math.nan
        if model.hopping_matrix is not None and model.coupling_vector is not None:
            # Map from eigenbasis / momentum space back to real space via (e_mu I - h)^{-1} eta
            n_b = int(model.hopping_matrix.shape[0])
            eye_b = jnp.eye(n_b, dtype=jnp.float64)
            r1 = jnp.linalg.solve(e1 * eye_b - model.hopping_matrix, model.coupling_vector)
            u1_r = r1 / jnp.linalg.norm(r1)
            r2 = jnp.linalg.solve(e2 * eye_b - model.hopping_matrix, r1)
            orth2_r = r2 - jnp.vdot(u1_r, r2) * u1_r
            u2_r = orth2_r / jnp.maximum(jnp.linalg.norm(orth2_r), 1e-300)
            # Align signs with (I1, I2)
            if float(jnp.real(jnp.vdot(model.coupling_vector, u1_r))) * I1_f < 0.0:
                u1_r = -u1_r
            if float(jnp.real(jnp.vdot(model.coupling_vector, u2_r))) * I2_f < 0.0:
                u2_r = -u2_r
            phiA_r = ct * u1_r + st * u2_r
            phiB_r = -st * u1_r + ct * u2_r
            phiA_out, phiB_out = phiA_r, phiB_r
            if model.site_coords is not None:
                r2_coords = jnp.sum(model.site_coords**2, axis=-1)
                n_e_r = (N_i - 1) * (alpha**2) * (jnp.abs(phiA_r) ** 2)
                n_g_r = (
                    (N_i * beta**2 + (N_i - 1) * gamma**2) * (jnp.abs(phiA_r) ** 2)
                    + (gamma**2) * (jnp.abs(phiB_r) ** 2)
                    + 2.0 * sN * beta * gamma * jnp.real(jnp.conj(phiA_r) * phiB_r)
                )
                se = float(jnp.sum(n_e_r))
                sg = float(jnp.sum(n_g_r))
                xi_e = float(jnp.sqrt(jnp.sum(r2_coords * n_e_r) / se)) if (N_i >= 2 and se > 1e-30) else 0.0
                xi_g = float(jnp.sqrt(jnp.sum(r2_coords * n_g_r) / sg)) if sg > 1e-30 else 0.0

        # Express (phiA, phiB) in normalized (phi1, phi2) coordinates when e1 != e2
        raw_p1 = jnp.sqrt(w) * eta / (e1 - eps)
        raw_p2 = jnp.sqrt(w) * eta / (e2 - eps)
        p1_hat = raw_p1 / jnp.linalg.norm(raw_p1)
        p2_hat = raw_p2 / jnp.linalg.norm(raw_p2)
        s12 = float(jnp.real(jnp.vdot(p1_hat, p2_hat)))
        if abs(1.0 - s12 * s12) > 1e-12:
            gram = np.array([[1.0, s12], [s12, 1.0]], dtype=np.float64)
            rhs_A = np.array(
                [float(jnp.real(jnp.vdot(p1_hat, phiA_k))), float(jnp.real(jnp.vdot(p2_hat, phiA_k)))]
            )
            rhs_B = np.array(
                [float(jnp.real(jnp.vdot(p1_hat, phiB_k))), float(jnp.real(jnp.vdot(p2_hat, phiB_k)))]
            )
            cA_vec = np.linalg.solve(gram, rhs_A)
            cB_vec = np.linalg.solve(gram, rhs_B)
            c_A = (float(cA_vec[0]), float(cA_vec[1]))
            c_B = (float(cB_vec[0]), float(cB_vec[1]))
            t_A = c_A[1] / c_A[0] if abs(c_A[0]) > 1e-15 else math.inf
            t_B = c_B[1] / c_B[0] if abs(c_B[0]) > 1e-15 else math.inf
        else:
            c_A = (ct, st)
            c_B = (-st, ct)
            t_A = st / ct if abs(ct) > 1e-15 else math.inf
            t_B = -ct / st if abs(st) > 1e-15 else math.inf

        p_plus, p_minus = _correlation_eigs_from_beta(N_i, beta)
        return VariationalBoundState(
            N=N_i,
            energy=energy,
            binding_energy=binding_energy_tilde(energy, model.Delta),
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            e1=min(e1, e2),
            e2=max(e1, e2),
            x1=None,
            x2=None,
            t_A=t_A,
            t_B=t_B,
            c_A=c_A,
            c_B=c_B,
            xi_g=xi_g,
            xi_e=xi_e,
            p_plus=p_plus,
            p_minus=p_minus,
            bath_trace=float(N_i) - alpha * alpha,
            h_AA=hAA,
            h_AB=hAB,
            h_BB=hBB,
            I_A=IA,
            I_B=IB,
            residual=grad_res,
            converged=conv,
            phi_A=phiA_out,
            phi_B=phiB_out,
        )


def solve_variational_sweep_1d(
    N: int,
    Delta: float,
    Omegas: Array | np.ndarray,
    *,
    J: float = 1.0,
    gtol: float = 1e-12,
    max_steps: int = 400,
) -> list[VariationalBoundState]:
    r"""Vectorized (`jax.jit` + `jax.vmap`) variational sweep across $\Omega$ for the infinite 1D bath."""
    N_i = int(N)
    Om_arr = np.asarray(Omegas, dtype=np.float64)
    with jax.enable_x64():
        starts = _default_starts_1d()
        _, xs, grads, convs = _solve_1d_batch_jit(
            jnp.asarray(float(N_i), dtype=jnp.float64),
            jnp.asarray(float(Delta), dtype=jnp.float64),
            jnp.asarray(Om_arr, dtype=jnp.float64),
            jnp.asarray(float(J), dtype=jnp.float64),
            starts,
            gtol=gtol,
            max_steps=max_steps,
        )
        xs_np = np.asarray(xs, dtype=np.float64)
        grads_np = np.asarray(grads, dtype=np.float64)
        convs_np = np.asarray(convs, dtype=bool)
    return [
        _assemble_1d_state(
            N=N_i,
            Delta=float(Delta),
            Omega=float(Om_arr[i]),
            J=float(J),
            opt_params=xs_np[i],
            residual=float(grads_np[i]),
            converged=bool(convs_np[i]),
        )
        for i in range(len(Om_arr))
    ]


def variational_real_space_modes_1d(
    state: VariationalBoundState,
    half_width: int,
    *,
    folded: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Evaluate orthonormal real-space collective modes $(\varphi_A, \varphi_B)$ on $j \in [-M, M]$ or folded $r \in [0, M]$.

    Re-orthonormalizes on the truncated finite window so that
    $\|\varphi_A\| = \|\varphi_B\| = 1$ and $\langle \varphi_A | \varphi_B \rangle = 0$
    to machine precision (preserving the infinite-bath values of $I_A, I_B$ when
    $M \gg \xi$).
    """
    if state.x1 is None or state.x2 is None:
        raise ValueError("variational_real_space_modes_1d requires a 1D infinite-bath state.")
    M = int(half_width)
    x1, x2 = float(state.x1), float(state.x2)
    cA1, cA2 = state.c_A
    cB1, cB2 = state.c_B
    if folded:
        r = np.arange(M + 1, dtype=np.float64)
        w = np.ones_like(r)
        w[1:] = math.sqrt(2.0)
        p1 = math.sqrt((1.0 - x1 * x1) / (1.0 + x1 * x1)) * (x1**r) * w
        p2 = math.sqrt((1.0 - x2 * x2) / (1.0 + x2 * x2)) * (x2**r) * w
    else:
        j = np.arange(-M, M + 1, dtype=np.float64)
        p1 = math.sqrt((1.0 - x1 * x1) / (1.0 + x1 * x1)) * (x1 ** np.abs(j))
        p2 = math.sqrt((1.0 - x2 * x2) / (1.0 + x2 * x2)) * (x2 ** np.abs(j))
    phiA = cA1 * p1 + cA2 * p2
    phiB = cB1 * p1 + cB2 * p2
    phiA = phiA / np.linalg.norm(phiA)
    phiB = phiB - np.dot(phiA, phiB) * phiA
    phiB = phiB / np.linalg.norm(phiB)
    # Match sign of I_A, I_B at origin
    idx0 = 0 if folded else M
    if phiA[idx0] * state.I_A < 0.0:
        phiA = -phiA
    if phiB[idx0] * state.I_B < 0.0:
        phiB = -phiB
    return phiA, phiB


def variational_correlation_matrices(
    state: VariationalBoundState,
    *,
    half_width: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Construct explicit bath-only and full (bath + impurity) one-body correlation matrices.

    Returns
    -------
    G_bath : ndarray, shape `(L, L)`
        Bath-only correlation matrix $\langle B_N | a_i^\dagger a_j | B_N \rangle$
        with exact trace $\mathrm{Tr}(G_{\mathrm{bath}}) = N - |\alpha|^2$.
    G_full : ndarray, shape `(L + 1, L + 1)`
        Full correlation matrix $G_{jm}$ (index 0 = hard-core impurity $a_{\mathrm{hc}} = \sigma_{ge}$,
        indices $1 \dots L$ = bath sites) with exact trace $N$ and exactly two nonzero
        eigenvalues $p_\pm$.
    eigenvalues : ndarray, shape `(L + 1,)`
        Descending eigenvalues of `G_full`.
    """
    if state.phi_A is not None and state.phi_B is not None:
        phiA = np.asarray(state.phi_A)
        phiB = np.asarray(state.phi_B)
    else:
        if half_width is None:
            xi_ref = max(state.xi_g, state.xi_e, 4.0)
            half_width = min(400, max(20, int(math.ceil(8.0 * xi_ref))))
        phiA, phiB = variational_real_space_modes_1d(state, half_width, folded=False)

    N = state.N
    a, b, g = state.alpha, state.beta, state.gamma
    sN = math.sqrt(float(N))

    # G_bath = (N - 1 + b^2) |phiA><phiA| + g^2 |phiB><phiB| + sqrt(N) b g (|phiA><phiB| + |phiB><phiA|)
    G_bath = (
        (N - 1.0 + b * b) * np.outer(np.conj(phiA), phiA)
        + (g * g) * np.outer(np.conj(phiB), phiB)
        + sN * b * g * (np.outer(np.conj(phiA), phiB) + np.outer(np.conj(phiB), phiA))
    )
    L = phiA.shape[0]
    G_full = np.zeros((L + 1, L + 1), dtype=G_bath.dtype)
    G_full[0, 0] = a * a
    imp_bath = sN * b * a * phiA + g * a * phiB
    G_full[0, 1:] = imp_bath
    G_full[1:, 0] = np.conj(imp_bath)
    G_full[1:, 1:] = G_bath
    evals = np.sort(np.linalg.eigvalsh(G_full))[::-1]
    return G_bath, G_full, evals


# ---------------------------------------------------------------------------
# Exact Few-Excitation Solvers (Appendix B N=2, N=3 & gaussianx.fock ED)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExactBoundStateResult:
    r"""Exact finite-bath $N$-excitation bound state (Appendix B $T$-matrix or `gaussianx.fock` ED)."""

    N: int
    energy: float
    binding_energy: float
    imp_occupation: float
    xi_g: float
    xi_e: float
    p_plus: float
    p_minus: float
    residual_weight: float
    bath_trace: float
    full_trace: float
    correlation_eigenvalues: np.ndarray
    method: str


def _single_particle_block(
    model: BosonImpurityModel,
    *,
    L_bath: int | None = None,
    boundary: str = "open",
    folded: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble `(H0, r2_bath, site_weights)` for Appendix B exact solvers."""
    if model.kind == "infinite_1d_tb":
        L_use = 201 if L_bath is None else int(L_bath)
        if folded and boundary == "open":
            M = L_use // 2
            h_b, eta_b, rad = folded_half_chain_hamiltonian(M, J=model.J)
            h_b_np = np.asarray(h_b, dtype=np.float64)
            eta_np = np.asarray(eta_b, dtype=np.float64)
            r2_np = np.asarray(rad**2, dtype=np.float64)
        else:
            fin = BosonImpurityModel.chain_1d(
                Delta=model.Delta, Omega=model.Omega, J=model.J, L=L_use, boundary=boundary
            )
            h_b_np = np.asarray(fin.hopping_matrix, dtype=np.float64)
            eta_np = np.asarray(fin.coupling_vector, dtype=np.float64)
            r2_np = np.sum(np.asarray(fin.site_coords, dtype=np.float64) ** 2, axis=-1)
    else:
        if model.hopping_matrix is None or model.coupling_vector is None:
            raise ValueError("Appendix B exact solver requires a lattice model with hopping_matrix.")
        h_b_np = np.asarray(model.hopping_matrix, dtype=np.float64)
        eta_np = np.asarray(model.coupling_vector, dtype=np.float64)
        r2_np = (
            np.sum(np.asarray(model.site_coords, dtype=np.float64) ** 2, axis=-1)
            if model.site_coords is not None
            else np.zeros((h_b_np.shape[0],), dtype=np.float64)
        )

    n_b = h_b_np.shape[0]
    H0 = np.zeros((n_b + 1, n_b + 1), dtype=np.float64)
    H0[0, 0] = model.Delta
    H0[0, 1:] = model.Omega * eta_np
    H0[1:, 0] = model.Omega * eta_np
    H0[1:, 1:] = h_b_np
    return H0, r2_np, eta_np


def exact_two_excitation_bound_state(
    model: BosonImpurityModel,
    *,
    L_bath: int | None = None,
    boundary: str = "open",
    folded: bool = True,
    xtol: float = 1e-13,
) -> ExactBoundStateResult:
    r"""Exact $N = 2$ bound state via the Appendix B.1 hard-core $T$-matrix equation $\Pi_{bb}(E_2) = 0$.

    Diagonalizes the single-excitation Hamiltonian $\mathcal{H}_0$ (size $M + 2$ on the
    reflection-folded half-chain for 1D open baths of size $L = 2M + 1$, or $L + 1$ in
    general), solves $\Pi_{bb}(E_2) = 0$ in $(2E_{1,0}, E_{1,0} + E_{1,1})$ via
    `gaussianx.solvers.bracketed`, and reconstructs the exact two-body wavefunction
    $\Psi = U C U^\top$, localization lengths $\xi_g, \xi_e$, and full $(L+1)\times(L+1)$
    correlation spectrum $(p_+, p_-, 2 - p_+ - p_-)$.
    """
    H0, r2_bath, _ = _single_particle_block(
        model, L_bath=L_bath, boundary=boundary, folded=folded
    )
    evals, evecs = np.linalg.eigh(H0)
    u = evecs[0, :]
    u2 = u * u
    # Keep only modes with non-negligible impurity overlap to avoid numerical 0/0 poles
    active = u2 > 1e-28
    e_act = evals[active]
    u2_act = u2[active]
    e_sum = e_act[:, None] + e_act[None, :]
    w_pair = u2_act[:, None] * u2_act[None, :]

    with jax.enable_x64():
        e_sum_j = jnp.asarray(e_sum, dtype=jnp.float64)
        w_pair_j = jnp.asarray(w_pair, dtype=jnp.float64)

        def pi_bb(omega):
            return jnp.sum(w_pair_j / (omega - e_sum_j))

        # Unique root sits strictly between lowest pole 2*e_act[0] and second pole e_act[0] + e_act[1]
        p_low = float(2.0 * e_act[0])
        p_high = float(e_act[0] + e_act[1])
        span = p_high - p_low
        # Shrink inward safely so both endpoints have guaranteed opposite signs
        eps_l = 1e-12 * span
        eps_r = 1e-12 * span
        lo = p_low + eps_l
        hi = p_high - eps_r
        while float(pi_bb(lo)) <= 0.0 and eps_l > 1e-30 * span:
            eps_l *= 0.1
            lo = p_low + eps_l
        while float(pi_bb(hi)) >= 0.0 and eps_r > 1e-30 * span:
            eps_r *= 0.1
            hi = p_high - eps_r

        E2_arr, _, _ = solvers.bracketed(
            pi_bb,
            jnp.asarray(lo, dtype=jnp.float64),
            jnp.asarray(hi, dtype=jnp.float64),
            xtol=xtol,
            max_steps=200,
        )
        E2 = float(E2_arr)

    # Exact symmetric eigenbasis amplitude matrix C_{ll'} = sqrt(Z_2B) u_l u_l' / (E2 - E_l - E_l')
    denom = E2 - (evals[:, None] + evals[None, :])
    C_raw = np.outer(u, u) / denom
    # Zero out inactive decoupled modes cleanly
    C_raw[~active, :] = 0.0
    C_raw[:, ~active] = 0.0
    Z_2B = 1.0 / float(np.sum(C_raw * C_raw))
    C = math.sqrt(Z_2B) * C_raw

    # Transform to site basis: Psi = U C U^T (shape (n_b + 1, n_b + 1), symmetric, ||Psi||_F = 1)
    Psi = evecs @ C @ evecs.T
    # Impurity occupation <sigma_ee> = 2 sum_{j>=1} |Psi_{0,j}|^2
    p_e_site = 2.0 * (Psi[0, 1:] ** 2)
    imp_occ = float(np.sum(p_e_site))
    xi_e = math.sqrt(float(np.sum(r2_bath * p_e_site)) / imp_occ) if imp_occ > 1e-30 else 0.0

    # Bath |g> density: <Psi_g | n_j | Psi_g> = 2 sum_{m>=1} |Psi_{j,m}|^2
    Psi_bb = Psi[1:, 1:]
    p_g_site = 2.0 * np.sum(Psi_bb * Psi_bb, axis=1)
    g_norm = float(np.sum(p_g_site))
    xi_g = math.sqrt(float(np.sum(r2_bath * p_g_site)) / g_norm) if g_norm > 1e-30 else 0.0

    # Exact full correlation matrix G = 2 Psi^dag Psi (same eigenvalues as 2 C^dag C!)
    svals = np.linalg.svd(C, compute_uv=False)
    corr_eigs = np.sort(2.0 * (svals * svals))[::-1]
    p_plus = float(corr_eigs[0])
    p_minus = float(corr_eigs[1]) if len(corr_eigs) > 1 else 0.0
    full_tr = float(np.sum(corr_eigs))
    res_w = max(full_tr - p_plus - p_minus, 0.0)

    return ExactBoundStateResult(
        N=2,
        energy=E2,
        binding_energy=binding_energy_tilde(E2, model.Delta),
        imp_occupation=imp_occ,
        xi_g=xi_g,
        xi_e=xi_e,
        p_plus=p_plus,
        p_minus=p_minus,
        residual_weight=res_w,
        bath_trace=full_tr - imp_occ,
        full_trace=full_tr,
        correlation_eigenvalues=corr_eigs,
        method="exact_tmatrix_N2",
    )


def exact_three_excitation_energy(
    model: BosonImpurityModel,
    *,
    L_bath: int | None = None,
    boundary: str = "open",
    folded: bool = True,
    xtol: float = 1e-11,
) -> float:
    r"""Exact $N = 3$ bound-state energy $E_3$ via the Appendix B.2 Faddeev / $T$-matrix secular equation $\det M(E_3) = 0$.

    Evaluates Eq. (B22) in the hard-core limit $U_0 \to \infty$ ($T_2(\omega) = -1 / \Pi_{bb}(\omega)$):

    $$
    M_{\lambda\lambda'}(E_3) = 2 |u_{\lambda'}|^2 G_b^{(0)}(E_3 - E_{1\lambda} - E_{1\lambda'})
                               T_2(E_3 - E_{1\lambda'}) - \delta_{\lambda\lambda'},
    $$

    symmetrized via similarity transformation and solved via `gaussianx.solvers.bracketed`
    for the unique bound-state root in $(E_2 + E_{1,0}, \min(E_2 + E_{1,1}, 0))$.
    """
    H0, _, _ = _single_particle_block(
        model, L_bath=L_bath, boundary=boundary, folded=folded
    )
    evals, evecs = np.linalg.eigh(H0)
    u2 = evecs[0, :] ** 2
    active = u2 > 1e-24
    e_act = evals[active]
    u2_act = u2[active]
    e_sum = e_act[:, None] + e_act[None, :]
    w_pair = u2_act[:, None] * u2_act[None, :]

    # First obtain exact E2 to set the exact pole bracket for E3!
    res2 = exact_two_excitation_bound_state(
        model, L_bath=L_bath, boundary=boundary, folded=folded, xtol=1e-13
    )
    E2 = res2.energy
    # Upper bound: continuum threshold for 3rd particle is E2 + e_act[1] (lowest continuum bath mode)
    # Lower bound: pole of T_2(E3 - e_act[0]) sits at E3 - e_act[0] = E2 => E3 = E2 + e_act[0]
    p_low = E2 + float(e_act[0])
    p_high = E2 + float(e_act[1])

    def min_eig_M(omega: float) -> float:
        # G_b^(0)(w - e_l - e_l') for all active pairs (strictly < 0 for w < 3 e_act[0]? Wait: w > E2 + e_0 > 3 e_0?
        # Check: E2 > 2 e_0 => w > E2 + e_0 > 3 e_0, so G_b^(0)(w - 2 e_0) > 0, and T_2(w - e_0) < 0!)
        om = float(omega)
        # T_2(w - e_l) = -1 / Pi_bb(w - e_l)
        args_t2 = om - e_act
        # Pi_bb(args_t2[k]) = sum_{a,b} w_pair[a,b] / (args_t2[k] - e_sum[a,b])
        pi_vals = np.sum(
            w_pair[None, :, :] / (args_t2[:, None, None] - e_sum[None, :, :]),
            axis=(1, 2),
        )
        t2_vals = -1.0 / pi_vals  # (K,)
        # G_b^(0)(w - e_l - e_l')
        arg_g = om - e_sum  # (K, K)
        # Vectorized evaluation of G_b^(0) over the KxK matrix
        Gb = np.sum(
            u2_act[None, None, :] / (arg_g[:, :, None] - e_act[None, None, :]),
            axis=-1,
        )
        # K_mat = 2 * Gb * (u2_act * t2_vals)[None, :] - I
        # Notice Gb is symmetric! Multiply on left by diag(u2 * t2) gives symmetric generalized problem,
        # or directly compute eigenvalues of non-symmetric real matrix M = K_mat - I:
        # Wait: M_{ll'} = 2 * Gb_{ll'} * (u2_{l'} * t2_{l'}) - delta_{ll'}.
        # By Sylvester/similarity, the eigenvalues of D^{-1} M D are real whenever t2 has one sign;
        # here t2_vals[0] > 0 (since om - e_0 > E2 where Pi_bb < 0 => -1/Pi_bb > 0) and t2_vals[k>=1] < 0!
        # Even simpler: the determinant det(M) = det(2 Gb diag(u2 * t2) - I) is exact and smooth!
        # Wait: normalize by prod_k (-1) or track sign of det(M) (no poles in (p_low, p_high))!
        M_mat = 2.0 * Gb * (u2_act * t2_vals)[None, :] - np.eye(len(e_act))
        sign, logabsdet = np.linalg.slogdet(M_mat)
        return float(sign) * math.exp(min(logabsdet, 50.0))

    # Locate the bracket inside (p_low, p_high) where det(M) changes sign cleanly
    # Note: E3 <= E_var(3) <= E2 + e_act[1], and E3 > p_low = E2 + e_act[0].
    # Sample a small geometric/linear grid near p_high and p_low to isolate the zero crossing
    # without crossing any intermediate G_b^(0) pole (highest G_b pole is 2*e_0 + e_1? Check:
    # G_b(w - e_0 - e_0) has pole at w = 3*e_0 < E2 + e_0 = p_low, and next pole at w = 2*e_0 + e_1!
    # Wait: if 2*e_0 + e_1 lies inside (p_low, p_high), restrict to (max(p_low, 2*e_0 + e_1), p_high)
    # whenever E3 > 2*e_0 + e_1, OR check subintervals partitioned by poles of G_b^(0)!)
    # Even cleaner: find the smallest |eig| or scan subintervals between poles!
    # Poles of G_b^(0)(w - e_a - e_b) are at w = e_a + e_b + e_c!
    # For N=3 bound state, E3 < E2 + e_act[1] and E3 is strictly below the 3-body continuum min(e_a+e_b+e_c)
    # EXCEPT the single pole 3*e_0 (always < E2 + e_0) and possibly 2*e_0 + e_1!
    pole_201 = float(2.0 * e_act[0] + e_act[1])
    # Collect any interior poles in (p_low, p_high)
    cuts = [p_low]
    if p_low < pole_201 < p_high:
        cuts.append(pole_201)
    cuts.append(p_high)

    # Scan each pole-free subinterval for a sign change of det(M)
    with jax.enable_x64():
        for a, b in zip(cuts[:-1], cuts[1:]):
            span = b - a
            if span <= 1e-14:
                continue
            grid = np.linspace(a + 1e-7 * span, b - 1e-7 * span, 25)
            vals = [min_eig_M(x) for x in grid]
            for i in range(len(grid) - 1):
                if vals[i] * vals[i + 1] < 0.0:
                    # Pure Python bisection? NO! Use gaussianx.solvers.bracketed with pure_callback
                    # OR exact JAX implementation of det(M)! Let's evaluate det(M) in pure JAX!
                    lo_sub, hi_sub = float(grid[i]), float(grid[i + 1])
                    e_act_j = jnp.asarray(e_act, dtype=jnp.float64)
                    u2_act_j = jnp.asarray(u2_act, dtype=jnp.float64)
                    e_sum_j = jnp.asarray(e_sum, dtype=jnp.float64)
                    w_pair_j = jnp.asarray(w_pair, dtype=jnp.float64)
                    eye_j = jnp.eye(len(e_act), dtype=jnp.float64)

                    def det_M_jax(om):
                        args_t2 = om - e_act_j
                        pi_vals = jnp.sum(
                            w_pair_j[None, :, :]
                            / (args_t2[:, None, None] - e_sum_j[None, :, :]),
                            axis=(1, 2),
                        )
                        t2_vals = -1.0 / pi_vals
                        arg_g = om - e_sum_j
                        Gb = jnp.sum(
                            u2_act_j[None, None, :]
                            / (arg_g[:, :, None] - e_act_j[None, None, :]),
                            axis=-1,
                        )
                        M_mat = 2.0 * Gb * (u2_act_j * t2_vals)[None, :] - eye_j
                        sign, logabs = jnp.linalg.slogdet(M_mat)
                        return sign * jnp.exp(jnp.minimum(logabs, 50.0))

                    E3_arr, _, _ = solvers.bracketed(
                        det_M_jax,
                        jnp.asarray(lo_sub, dtype=jnp.float64),
                        jnp.asarray(hi_sub, dtype=jnp.float64),
                        xtol=xtol,
                        max_steps=150,
                    )
                    return float(E3_arr)
    raise RuntimeError(
        f"Failed to bracket exact N=3 Faddeev root in ({p_low:.6g}, {p_high:.6g})."
    )


def exact_fock_bound_state(
    model: BosonImpurityModel,
    N: int,
    *,
    folded: bool = False,
    method: str = "auto",
    krylov_steps: int = 80,
) -> ExactBoundStateResult:
    r"""Exact $N$-excitation bound state on a finite bath via `gaussianx.fock` (`BosonFock`, `SpinFock`).

    Builds the exact $N$-excitation sector ($n_{\mathrm{imp}} + \sum_j n_j = N$) directly
    from `gaussianx.fock.BosonFock(L, cutoff=N, total_cutoff=True)` and `gaussianx.fock.SpinFock(1)`.
    Diagonalizes via dense `jnp.linalg.eigh` for $D \le 1200$ or restarted Lanczos
    (`gaussianx.geometry.krylov.lanczos_ground_state_restarted`) for larger sectors.
    """
    N_i = int(N)
    if N_i < 1:
        raise ValueError(f"Excitation number N must be >= 1, got {N}.")
    if model.hopping_matrix is None or model.coupling_vector is None:
        raise ValueError("exact_fock_bound_state requires a finite bath with hopping_matrix.")

    with jax.enable_x64():
        if folded and model.kind == "finite_1d_open":
            L_full = int(model.hopping_matrix.shape[0])
            if L_full % 2 != 1:
                raise ValueError(f"Folded 1D open chain requires odd L, got L={L_full}.")
            M = L_full // 2
            h_bath, eta_b, rad = folded_half_chain_hamiltonian(M, J=model.J)
            r2_bath = rad**2
        else:
            h_bath = jnp.asarray(model.hopping_matrix, dtype=jnp.float64)
            eta_b = jnp.asarray(model.coupling_vector, dtype=jnp.float64)
            r2_bath = (
                jnp.sum(jnp.asarray(model.site_coords, dtype=jnp.float64) ** 2, axis=-1)
                if model.site_coords is not None
                else jnp.zeros((h_bath.shape[0],), dtype=jnp.float64)
            )

        L_b = int(h_bath.shape[0])
        b_space = fock.BosonFock(L_b, cutoff=N_i, total_cutoff=True)
        # Exercise SpinFock(1) + ProductSpace metadata for contract consistency
        _imp_space = fock.SpinFock(1)
        _prod_space = fock.ProductSpace((_imp_space, b_space))
        assert _prod_space.dim == 2 * b_space.dim

        occ = np.asarray(b_space.occupations, dtype=np.int64)
        n_tot_b = np.sum(occ, axis=1)
        idx_e = np.nonzero(n_tot_b == N_i - 1)[0]
        idx_g = np.nonzero(n_tot_b == N_i)[0]
        d_e = len(idx_e)
        d_g = len(idx_g)
        dim = d_e + d_g

        # Map global BosonFock indices -> local sector indices
        map_e = np.full((b_space.dim,), -1, dtype=np.int64)
        map_e[idx_e] = np.arange(d_e, dtype=np.int64)
        map_g = np.full((b_space.dim,), -1, dtype=np.int64)
        map_g[idx_g] = np.arange(d_g, dtype=np.int64)

        # Precompute sparse raise tables within BosonFock(L_b, cutoff=N, total_cutoff=True)
        raise_tables = [(np.asarray(s), np.asarray(d), np.asarray(v)) for s, d, v in b_space.raise_tables]
        h_np = np.asarray(h_bath, dtype=np.float64)
        eta_np = np.asarray(eta_b, dtype=np.float64)

        # Build sparse transitions for bath hopping a_i^dag a_j and coupling eta_i a_i^dag |g><e|
        # For each state in sector, build H_mat (if dense) or matvec (if Lanczos).
        # Because BosonFock raise_tables map n_tot -> n_tot + 1, hopping within n_tot = k
        # uses (n_tot = k -> k-1 -> k) via raise_tables of (k-1 -> k)!
        idx_nm2 = np.nonzero(n_tot_b == N_i - 2)[0] if N_i >= 2 else np.array([], dtype=np.int64)
        map_nm2 = np.full((b_space.dim,), -1, dtype=np.int64)
        if len(idx_nm2) > 0:
            map_nm2[idx_nm2] = np.arange(len(idx_nm2), dtype=np.int64)

        use_dense = (method == "dense") or (method == "auto" and dim <= 1200)

        if use_dense:
            # Build exact dense sector Hamiltonian using BosonFock raise tables
            H_sec = np.zeros((dim, dim), dtype=np.float64)
            # Diagonal terms: Delta on |e> block + sum_i h_{ii} n_i on both blocks
            h_diag = np.diag(h_np)
            H_sec[np.arange(d_e), np.arange(d_e)] = model.Delta + occ[idx_e] @ h_diag
            H_sec[d_e + np.arange(d_g), d_e + np.arange(d_g)] = occ[idx_g] @ h_diag

            # Off-diagonal bath hopping a_i^dag a_j (i != j)
            # Build sparse annihilation/creation matrices between adjacent n_tot shells:
            # A_k[m]: shape (d_{k}, d_{k-1}) for b_m^dag mapping shell (k-1) -> shell k
            def build_raise_shell(src_map, dst_map, d_src, d_dst):
                mats = []
                for m in range(L_b):
                    s, d_idx, v = raise_tables[m]
                    ls = src_map[s]
                    ld = dst_map[d_idx]
                    mask = (ls >= 0) & (ld >= 0)
                    mat = np.zeros((d_dst, d_src), dtype=np.float64)
                    mat[ld[mask], ls[mask]] = v[mask]
                    mats.append(mat)
                return mats

            # Shell (N-1) -> Shell N (size d_g x d_e): used for both |g> hopping and H_int!
            bd_e_to_g = build_raise_shell(map_e, map_g, d_e, d_g)
            # Coupling block <g| H_int |e> = Omega * sum_m eta_m b_m^dag
            H_ge = np.zeros((d_g, d_e), dtype=np.float64)
            for m in range(L_b):
                if abs(eta_np[m]) > 0.0:
                    H_ge += model.Omega * eta_np[m] * bd_e_to_g[m]
            H_sec[d_e:, :d_e] = H_ge
            H_sec[:d_e, d_e:] = H_ge.T

            # Bath off-diagonal hopping on |g> block (shell N): sum_{i != j} h_{ij} b_i^dag b_j
            for i in range(L_b):
                for j in range(L_b):
                    if i != j and abs(h_np[i, j]) > 1e-15:
                        H_sec[d_e:, d_e:] += h_np[i, j] * (bd_e_to_g[i] @ bd_e_to_g[j].T)

            # Bath off-diagonal hopping on |e> block (shell N-1, when N >= 2)
            if N_i >= 2:
                bd_nm2_to_e = build_raise_shell(map_nm2, map_e, len(idx_nm2), d_e)
                for i in range(L_b):
                    for j in range(L_b):
                        if i != j and abs(h_np[i, j]) > 1e-15:
                            H_sec[:d_e, :d_e] += h_np[i, j] * (bd_nm2_to_e[i] @ bd_nm2_to_e[j].T)

            evals, evecs = jnp.linalg.eigh(jnp.asarray(H_sec, dtype=jnp.float64))
            E_gs = float(evals[0])
            psi = np.asarray(evecs[:, 0], dtype=np.float64)
        else:
            # Matrix-free JAX matvec using BosonFock sparse raise tables + restarted Lanczos
            h_diag_e = jnp.asarray(model.Delta + occ[idx_e] @ np.diag(h_np), dtype=jnp.float64)
            h_diag_g = jnp.asarray(occ[idx_g] @ np.diag(h_np), dtype=jnp.float64)

            def shell_edges(src_map, dst_map):
                edges = []
                for m in range(L_b):
                    s, d_idx, v = raise_tables[m]
                    ls = src_map[s]
                    ld = dst_map[d_idx]
                    mask = (ls >= 0) & (ld >= 0)
                    edges.append(
                        (
                            jnp.asarray(ls[mask], dtype=jnp.int32),
                            jnp.asarray(ld[mask], dtype=jnp.int32),
                            jnp.asarray(v[mask], dtype=jnp.float64),
                        )
                    )
                return edges

            edges_eg = shell_edges(map_e, map_g)
            edges_nm2e = shell_edges(map_nm2, map_e) if N_i >= 2 else None
            nz_hop = [
                (i, j, float(h_np[i, j]))
                for i in range(L_b)
                for j in range(L_b)
                if i != j and abs(h_np[i, j]) > 1e-15
            ]
            nz_eta = [(m, float(eta_np[m])) for m in range(L_b) if abs(eta_np[m]) > 1e-15]

            def matvec(vec: Array) -> Array:
                ve = vec[:d_e]
                vg = vec[d_e:]
                out_e = h_diag_e * ve
                out_g = h_diag_g * vg

                # H_int
                for m, c_eta in nz_eta:
                    ls, ld, v = edges_eg[m]
                    out_g = out_g.at[ld].add((model.Omega * c_eta) * v * ve[ls])
                    out_e = out_e.at[ls].add((model.Omega * c_eta) * v * vg[ld])

                # Bath hopping on |g> block via intermediate shell N-1
                # Compute b_j |vg> in shell N-1 for each j
                bj_vg = []
                for m in range(L_b):
                    ls, ld, v = edges_eg[m]
                    tmp = jnp.zeros((d_e,), dtype=jnp.float64).at[ls].add(v * vg[ld])
                    bj_vg.append(tmp)
                for i, j, hij in nz_hop:
                    ls, ld, v = edges_eg[i]
                    out_g = out_g.at[ld].add(hij * v * bj_vg[j][ls])

                # Bath hopping on |e> block (N >= 2)
                if edges_nm2e is not None:
                    d_nm2 = len(idx_nm2)
                    bj_ve = []
                    for m in range(L_b):
                        ls, ld, v = edges_nm2e[m]
                        tmp = jnp.zeros((d_nm2,), dtype=jnp.float64).at[ls].add(v * ve[ld])
                        bj_ve.append(tmp)
                    for i, j, hij in nz_hop:
                        ls, ld, v = edges_nm2e[i]
                        out_e = out_e.at[ld].add(hij * v * bj_ve[j][ls])

                return jnp.concatenate([out_e, out_g])

            key = jax.random.PRNGKey(0)
            v0 = jax.random.normal(key, (dim,), dtype=jnp.float64)
            v0 = v0 / jnp.linalg.norm(v0)
            E_j, psi_j, _ = lanczos_ground_state_restarted(
                matvec, v0, m=min(krylov_steps, dim), max_restarts=12, tol=1e-12
            )
            E_gs = float(E_j)
            psi = np.asarray(psi_j, dtype=np.float64)

        # Compute exact observables from sector wavefunction psi = (psi_e, psi_g)
        psi_e = psi[:d_e]
        psi_g = psi[d_e:]
        imp_occ = float(np.dot(psi_e, psi_e))
        r2_np = np.asarray(r2_bath, dtype=np.float64)

        ne_site = (psi_e * psi_e) @ occ[idx_e].astype(np.float64)
        ng_site = (psi_g * psi_g) @ occ[idx_g].astype(np.float64)
        se = float(np.sum(ne_site))
        sg = float(np.sum(ng_site))
        xi_e = math.sqrt(float(np.sum(r2_np * ne_site)) / se) if (N_i >= 2 and se > 1e-30) else 0.0
        xi_g = math.sqrt(float(np.sum(r2_np * ng_site)) / sg) if sg > 1e-30 else 0.0

        # Exact full correlation matrix G_{ab} (index 0 = impurity a_hc = sigma_ge, 1..L_b = bath)
        # Apply a_m to psi -> lives in (N-1)-excitation sector:
        #   a_hc |psi> = |0>_imp * psi_e (in shell N-1, size d_e)
        #   a_m  |psi> = |e> * (a_m psi_e) [shell N-2] + |g> * (a_m psi_g) [shell N-1]
        G_full = np.zeros((L_b + 1, L_b + 1), dtype=np.float64)
        G_full[0, 0] = imp_occ

        # Vectors v_g[m] = a_m psi_g (length d_e) and v_e[m] = a_m psi_e (length d_{N-2})
        vg_ann = []
        ve_ann = []
        for m in range(L_b):
            s, d_idx, v = raise_tables[m]
            ls = map_e[s]
            ld = map_g[d_idx]
            mask = (ls >= 0) & (ld >= 0)
            tmp_g = np.zeros((d_e,), dtype=np.float64)
            np.add.at(tmp_g, ls[mask], v[mask] * psi_g[ld[mask]])
            vg_ann.append(tmp_g)
            # <psi | a_hc^dag a_m | psi> = <psi_e | a_m psi_g>
            G_full[0, m + 1] = float(np.dot(psi_e, tmp_g))
            G_full[m + 1, 0] = G_full[0, m + 1]

            if N_i >= 2:
                ls2 = map_nm2[s]
                ld2 = map_e[d_idx]
                mask2 = (ls2 >= 0) & (ld2 >= 0)
                tmp_e = np.zeros((len(idx_nm2),), dtype=np.float64)
                np.add.at(tmp_e, ls2[mask2], v[mask2] * psi_e[ld2[mask2]])
                ve_ann.append(tmp_e)

        V_g = np.stack(vg_ann, axis=0)  # (L_b, d_e)
        G_bath = V_g @ V_g.T
        if N_i >= 2:
            V_e = np.stack(ve_ann, axis=0)  # (L_b, d_{N-2})
            G_bath = G_bath + V_e @ V_e.T
        G_full[1:, 1:] = G_bath

        corr_eigs = np.sort(np.linalg.eigvalsh(G_full))[::-1]
        p_plus = float(corr_eigs[0])
        p_minus = float(corr_eigs[1]) if len(corr_eigs) > 1 else 0.0
        full_tr = float(np.sum(corr_eigs))
        res_w = max(full_tr - p_plus - p_minus, 0.0)

        return ExactBoundStateResult(
            N=N_i,
            energy=E_gs,
            binding_energy=binding_energy_tilde(E_gs, model.Delta),
            imp_occupation=imp_occ,
            xi_g=xi_g,
            xi_e=xi_e,
            p_plus=p_plus,
            p_minus=p_minus,
            residual_weight=res_w,
            bath_trace=float(np.trace(G_bath)),
            full_trace=full_tr,
            correlation_eigenvalues=corr_eigs,
            method="fock_ed_dense" if use_dense else "fock_ed_lanczos",
        )


__all__ = [
    "BosonImpurityModel",
    "ExactBoundStateResult",
    "JaynesCummingsResult",
    "PerturbativeBoundStateResult",
    "SingleBoundStateResult",
    "VariationalBoundState",
    "WATSON_3D_I0",
    "binding_energy_tilde",
    "classify_regime",
    "exact_fock_bound_state",
    "exact_three_excitation_energy",
    "exact_two_excitation_bound_state",
    "f1_secular",
    "folded_half_chain_hamiltonian",
    "infinite_1d_overlaps",
    "infrared_integral",
    "jaynes_cummings_bound_state",
    "perturbative_pg_pe_bound_state",
    "solve_single_bound_state",
    "solve_variational_bound_state",
    "solve_variational_sweep_1d",
    "table1_asymptotics_1d",
    "variational_correlation_matrices",
    "variational_real_space_modes_1d",
]
