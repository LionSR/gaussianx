r"""Dicke and Dicke–Ising spin–boson models and non-Gaussian variational solver (`arXiv:2607.17934`).

Implements the single-mode Dicke and 1D Dicke–Ising Hamiltonians studied by
Mendonça, Wang, and Jachymski (*Variational non-Gaussian approach to interacting
spin-boson models*, `arXiv:2607.17934`, 2026):

$$
H_{\mathrm{DI}} = \omega\, a^\dagger a + \varepsilon \sum_{j=1}^{N} s_j^z
  + \frac{2g}{\sqrt{N}} \sum_{j=1}^{N} s_j^x (a + a^\dagger)
  - 4J \sum_{\langle i,j \rangle} s_i^z s_j^z,
$$

where $s_j^\alpha = \sigma_j^\alpha / 2$ are local spin-$1/2$ operators,
$S^\alpha = \sum_{j=1}^N s_j^\alpha$, and $\langle i, j \rangle$ runs over
nearest-neighbor bonds on a 1D periodic (or open) chain. Setting $J = 0$
recovers the collective Dicke model; setting $g = 0$ recovers the 1D Ising
chain in a longitudinal field (with $J > 0$ ferromagnetic and $J < 0$
antiferromagnetic, transitioning at $J_c = -\varepsilon / 4$).

Variational non-Gaussian ansatz (`Sec. III`, Eqs. (5)–(15), Apps. B–C):

$$
|\psi_{\mathrm{NGS}}\rangle = U_\lambda \bigl(U_{\mathrm{GS}}|0_{\mathrm{b}}\rangle \otimes |\phi_{\mathrm{s}}\rangle\bigr),
\qquad
U_\lambda = \exp\!\left(-\frac{2g}{\omega\sqrt{N}}\,\lambda\,(a^\dagger - a) S^x\right)
  = \exp\!\left(i \frac{g'}{\omega}\lambda S^x p_{\mathrm{pap}}\right),
$$

with $g' = 2\sqrt{2}g / \sqrt{N}$. The paper uses unit-commutator quadratures
$x_{\mathrm{pap}} = (a + a^\dagger)/\sqrt{2}$, $p_{\mathrm{pap}} = i(a^\dagger - a)/\sqrt{2}$
($[x_{\mathrm{pap}}, p_{\mathrm{pap}}] = i$), related to `gaussianx`'s canonical
`NOTATION.md` quadratures by $x_{\mathrm{gx}} = \sqrt{2}\,x_{\mathrm{pap}}$,
$p_{\mathrm{gx}} = \sqrt{2}\,p_{\mathrm{pap}}$, and
$\Gamma_{\mathrm{gx}} = 2\Gamma_{\mathrm{pap}} = \mathrm{diag}(e^{2\xi}, e^{-2\xi})$.

Layer-4 pure-JAX/NumPy module (zero `tn`, `quimb`, or `scipy` imports):

- Analytical mean-field and perturbative phase-boundary formulas
  (`dicke_mft_observables`, `dicke_ising_fm_critical_g`,
  `dicke_ising_tricritical_point`, `dicke_ising_afm_spinodal_g`,
  `gaussian_effective_energy_curve`),
- Exact dressed effective spin Hamiltonian parameters and compiled pure-JAX
  `gaussianx.minimizers.lbfgs` bosonic optimizer (`effective_spin_parameters`,
  `variational_energy`, `optimize_boson_parameters`, `dressed_observables`),
- Backend-agnostic self-consistent alternating solver `solve_dicke_ising_ngs`
  accepting any `spin_solver(eff_params, prev_state) -> SpinExpectations`
  callback (exact collective spin, exact $2^N$ spin ED, or optional
  `gaussianx.tn` DMRG2),
- Built-in pure-JAX exact solvers for the symmetric $S = N/2$ Dicke subspace
  ($D_{\mathrm{spin}} = N + 1$, exact up to $N = 100+$ in milliseconds) and
  small-$N$ coupled spin–boson Fock ED via `gaussianx.fock`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from ..group.su2 import spin_matrices
from ..minimizers import lbfgs as _lbfgs


# ---------------------------------------------------------------------------
# Model & result containers
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class DickeIsingModel:
    r"""Single-mode 1D Dicke–Ising Hamiltonian descriptor (`arXiv:2607.17934` Eqs. (2)–(3)).

    Represents

    $$
    H_{\mathrm{DI}} = \omega\, a^\dagger a
      + \frac{\varepsilon}{2} \sum_{j=1}^{N} \sigma_j^z
      + \frac{g}{\sqrt{N}} (a + a^\dagger) \sum_{j=1}^{N} \sigma_j^x
      - J \sum_{\langle i,j \rangle} \sigma_i^z \sigma_j^z.
    $$

    Parameters
    ----------
    n_sites : int
        Number of spin-$1/2$ sites $N \ge 1$ (static PyTree field).
    g : Array or float, default=0.5
        Collective spin–boson coupling strength $g$.
    J : Array or float, default=0.0
        Nearest-neighbor Ising interaction $J$ ($J > 0$ FM, $J < 0$ AFM, $J = 0$ pure Dicke).
    omega : Array or float, default=1.0
        Cavity photon frequency $\omega > 0$.
    eps : Array or float, default=1.0
        Atomic level splitting $\varepsilon$.
    pbc : bool, default=True
        If `True`, include the periodic boundary bond $(N - 1, 0)$ for $N \ge 3$
        (static PyTree field).
    """

    n_sites: int = field(metadata={"static": True})
    g: Array | float = 0.5
    J: Array | float = 0.0
    omega: Array | float = 1.0
    eps: Array | float = 1.0
    pbc: bool = field(default=True, metadata={"static": True})

    def __post_init__(self) -> None:
        if isinstance(self.n_sites, bool) or not isinstance(self.n_sites, int) or self.n_sites < 1:
            raise ValueError(f"DickeIsingModel requires integer n_sites >= 1, got {self.n_sites!r}.")
        if not isinstance(self.pbc, bool):
            raise ValueError(f"pbc must be a bool, got {self.pbc!r}.")

    @property
    def g_prime(self) -> float:
        r"""Paper quadrature coupling $g' = 2\sqrt{2}\,g / \sqrt{N}$."""
        return 2.0 * math.sqrt(2.0) * float(self.g) / math.sqrt(self.n_sites)

    @property
    def is_pure_dicke(self) -> bool:
        """Whether direct Ising interactions vanish ($J = 0$)."""
        return abs(float(self.J)) == 0.0

    @property
    def bonds(self) -> tuple[tuple[int, int], ...]:
        """Ordered nearest-neighbor bond pairs `(i, j)` on the 1D chain."""
        N = self.n_sites
        if N < 2:
            return ()
        pairs = [(i, i + 1) for i in range(N - 1)]
        if self.pbc and N >= 3:
            pairs.append((N - 1, 0))
        return tuple(pairs)

    @property
    def dicke_critical_g(self) -> float:
        r"""Thermodynamic-limit Dicke critical coupling $g_c = \sqrt{\omega \varepsilon} / 2$."""
        return 0.5 * math.sqrt(float(self.omega) * float(self.eps))


@dataclass(frozen=True)
class EffectiveSpinParameters:
    r"""Pauli-basis coefficients of the bosonic-averaged effective spin Hamiltonian $H_{\mathrm{eff}}$.

    $$
    H_{\mathrm{eff}} = E_{\mathrm{const}}
      + h_z \sum_{i=1}^{N} \sigma_i^z
      + h_x \sum_{i=1}^{N} \sigma_i^x
      + c_{xx} \sum_{i < j} \sigma_i^x \sigma_j^x
      - J_{zz} \sum_{\langle i,j \rangle} \sigma_i^z \sigma_j^z
      - J_{yy} \sum_{\langle i,j \rangle} \sigma_i^y \sigma_j^y.
    $$
    """

    n_sites: int
    pbc: bool
    hz: float
    hx: float
    cxx: float
    Jzz: float
    Jyy: float
    E_const: float
    Delta_x: float
    alpha1: float
    alpha4: float
    lam: float
    xi: float


@dataclass(frozen=True)
class SpinExpectations:
    r"""Bare spin-sector moments of $|\phi_{\mathrm{s}}\rangle$ required by the NGS loop.

    Attributes
    ----------
    Sx : float
        Collective $\langle S^x \rangle_{\mathrm{s}} = \frac{1}{2}\sum_i \langle\sigma_i^x\rangle_{\mathrm{s}}$.
    Sz : float
        Collective $\langle S^z \rangle_{\mathrm{s}} = \frac{1}{2}\sum_i \langle\sigma_i^z\rangle_{\mathrm{s}}$.
    Sx2 : float
        Collective $\langle (S^x)^2 \rangle_{\mathrm{s}} = \frac{1}{4}\sum_{i,j} \langle\sigma_i^x\sigma_j^x\rangle_{\mathrm{s}}$.
    nn_zz : float
        Nearest-neighbor Pauli sum $\sum_{\langle i,j \rangle} \langle\sigma_i^z\sigma_j^z\rangle_{\mathrm{s}}$.
    nn_yy : float
        Nearest-neighbor Pauli sum $\sum_{\langle i,j \rangle} \langle\sigma_i^y\sigma_j^y\rangle_{\mathrm{s}}$.
    ms2_z : float
        Bare staggered $z$-magnetization squared $\frac{1}{N^2}\sum_{i,j}(-1)^{i-j}\langle\sigma_i^z\sigma_j^z\rangle_{\mathrm{s}}$.
    ms2_y : float
        Bare staggered $y$-magnetization squared $\frac{1}{N^2}\sum_{i,j}(-1)^{i-j}\langle\sigma_i^y\sigma_j^y\rangle_{\mathrm{s}}$.
    energy : float
        Ground-state energy $\langle\phi_{\mathrm{s}}|H_{\mathrm{eff}}|\phi_{\mathrm{s}}\rangle$ returned by the spin solver.
    max_bond : int
        Maximum MPS bond dimension $\chi$ (`1` for exact state-vector solvers).
    spin_state : Any
        Opaque backend spin state carried forward for warm starts.
    """

    Sx: float
    Sz: float
    Sx2: float
    nn_zz: float = 0.0
    nn_yy: float = 0.0
    ms2_z: float = 0.0
    ms2_y: float = 0.0
    energy: float = 0.0
    max_bond: int = 1
    spin_state: Any = None


@dataclass(frozen=True)
class DickeIsingNGSResult:
    """Result container returned by `solve_dicke_ising_ngs`."""

    energy: float
    energy_per_spin: float
    lam: float
    xi: float
    Delta_x: float
    n_photons: float
    n_per_spin: float
    mz: float
    ms2: float
    Sx_s: float
    Sz_s: float
    Sx2_s: float
    max_bond: int
    n_iters: int
    energy_history: tuple[float, ...]
    delta_energy_history: tuple[float, ...]
    converged: bool
    spin_state: Any = None
    # True if every spin solve reported convergence, False if any stopped at its sweep cap,
    # None if the spin solver does not report convergence.
    spin_solves_converged: bool | None = None


@dataclass(frozen=True)
class ExactDickeResult:
    """Result container for exact collective-spin or Fock Dicke/Dicke–Ising ED."""

    energy: float
    energy_per_spin: float
    n_photons: float
    n_per_spin: float
    mz: float
    ms2: float
    cutoff_tail: float


SpinSolverCallback = Callable[[EffectiveSpinParameters, Any], SpinExpectations]


# ---------------------------------------------------------------------------
# Analytical mean-field & perturbative phase-boundary formulas
# ---------------------------------------------------------------------------


def dicke_mft_observables(
    g: Array | float,
    *,
    omega: float = 1.0,
    eps: float = 1.0,
) -> tuple[Array, Array, Array]:
    r"""Thermodynamic-limit mean-field / Gaussian observables of the Dicke model (`App. A`).

    Returns `(energy_per_spin, n_per_spin, mz)` evaluated at coupling `g` for
    $g_c = \sqrt{\omega \varepsilon} / 2$:

    $$
    \frac{E_{\mathrm{min}}}{N} =
    \begin{cases}
      -\frac{\varepsilon}{2}, & g \le g_c, \\
      -\frac{g^4 + g_c^4}{\omega g^2}, & g > g_c,
    \end{cases}
    \qquad
    \frac{\langle n \rangle}{N} =
    \begin{cases}
      0, & g \le g_c, \\
      \frac{1}{\omega^2}\left(g^2 - \frac{g_c^4}{g^2}\right), & g > g_c,
    \end{cases}
    \qquad
    m_z =
    \begin{cases}
      -\frac{1}{2}, & g \le g_c, \\
      -\frac{1}{2}\left(\frac{g_c}{g}\right)^2, & g > g_c.
    \end{cases}
    $$

    Notes
    -----
    Appendix A Eq. (A2) of `arXiv:2607.17934` prints a spurious factor of $1/2$
    in $\langle n \rangle / N = \frac{1}{2\omega^2}(g^2 - g_c^4/g^2)$. The exact
    expression derived from Eqs. (11)–(12) and (C3) — and plotted in published
    Fig. 2(b) ($\langle n \rangle / N = 0.54234$ at $g = 0.8, \omega = \varepsilon = 1$)
    — carries prefactor $1/\omega^2$.
    """
    g_arr = jnp.asarray(g, dtype=jnp.float64)
    w = float(omega)
    e = float(eps)
    gc = 0.5 * math.sqrt(w * e)
    g_safe = jnp.where(g_arr > gc, g_arr, gc)
    above = g_arr > gc

    e_per_spin = jnp.where(
        above,
        -(g_safe**4 + gc**4) / (w * g_safe**2),
        -0.5 * e,
    )
    n_per_spin = jnp.where(
        above,
        (g_safe**2 - (gc**4) / (g_safe**2)) / (w**2),
        0.0,
    )
    mz = jnp.where(
        above,
        -0.5 * (gc / g_safe) ** 2,
        -0.5,
    )
    return e_per_spin, n_per_spin, mz


def dicke_ising_fm_critical_g(
    J: Array | float,
    *,
    omega: float = 1.0,
    eps: float = 1.0,
) -> Array:
    r"""Second-order FM-NP $\to$ PM-SP critical coupling (`arXiv:2607.17934` Eq. (19)).

    Exact for the 1D periodic Dicke–Ising chain in the continuous FM window
    $-\varepsilon / 4 < J \le \varepsilon / 2$:

    $$
    g_c(J) = \sqrt{\frac{\omega \varepsilon}{4} + \omega J}.
    $$
    """
    J_arr = jnp.asarray(J, dtype=jnp.float64)
    val = 0.25 * float(omega) * float(eps) + float(omega) * J_arr
    return jnp.sqrt(jnp.maximum(val, 0.0))


def dicke_ising_tricritical_point(
    *,
    omega: float = 1.0,
    eps: float = 1.0,
) -> tuple[float, float]:
    r"""Exact 1D Dicke–Ising FM tricritical point $(J_{\mathrm{tri}}, g_{\mathrm{tri}})$.

    Fourth-order linked-cluster expansion of the mixed-field Ising ring gives
    $c_4(J) \propto 3 - 4(\varepsilon + 4J)/(2\varepsilon + 4J) = 0$ at
    $J_{\mathrm{tri}} = \varepsilon / 2$, $g_{\mathrm{tri}} = \sqrt{3\omega\varepsilon} / 2$
    (matching Ref. `koziol2026` and `arXiv:2607.17934` Sec. IV.B.1).
    """
    J_tri = 0.5 * float(eps)
    g_tri = 0.5 * math.sqrt(3.0 * float(omega) * float(eps))
    return J_tri, g_tri


def dicke_ising_afm_spinodal_g(
    J: Array | float,
    *,
    omega: float = 1.0,
    eps: float = 1.0,
) -> Array:
    r"""Exact second-order AFM-NP $\to$ AFM-SP instability boundary for $J < -\varepsilon / 4$.

    Second-order perturbation theory around the 1D Néel ground state gives the
    exact transverse spin susceptibility
    $\chi_{xx}^{\mathrm{AFM}}(J) = (4|J| - \varepsilon)^{-1} + (4|J| + \varepsilon)^{-1} = 8|J| / (16 J^2 - \varepsilon^2)$
    and hence

    $$
    g_{c,2}^{\mathrm{AFM}}(J) = \sqrt{\frac{\omega}{2\chi_{xx}^{\mathrm{AFM}}(J)}}
      = \sqrt{\omega \left(|J| - \frac{\varepsilon^2}{16|J|}\right)}.
    $$
    """
    J_arr = jnp.asarray(J, dtype=jnp.float64)
    abs_J = jnp.abs(J_arr)
    abs_J_safe = jnp.where(abs_J > 0.25 * float(eps), abs_J, 0.25 * float(eps))
    rad = float(omega) * (abs_J_safe - (float(eps) ** 2) / (16.0 * abs_J_safe))
    return jnp.where(J_arr < -0.25 * float(eps), jnp.sqrt(jnp.maximum(rad, 0.0)), jnp.nan)


def gaussian_effective_energy_curve(
    h_x_grid: Array,
    e_spin_grid: Array,
    g_values: Array,
    *,
    omega: float = 1.0,
) -> tuple[Array, Array, Array, Array]:
    r"""Minimize the exact Gaussian-limit energy $E_{\mathrm{GS}}(h_x)/N = \frac{\omega}{4 g^2} h_x^2 + e_{\mathrm{spin}}(h_x; J)$ over a precomputed $h_x$ sweep.

    In the separable Gaussian limit ($\lambda = \xi = 0$), reparametrizing the
    cavity displacement by the effective transverse field $h_x = g'\Delta_x / 2 = \sqrt{2/N}\,g\,\Delta_x$
    decouples the spin problem $e_{\mathrm{spin}}(h_x; J)$ from $g$ completely.
    Evaluating `e_spin_grid` once at fixed $J$ yields the exact global Gaussian
    minimum (resolving both continuous transitions and first-order Maxwell jumps)
    for arbitrary arrays of `g_values`.

    Returns
    -------
    idx_opt : Array
        Optimal grid index into `h_x_grid` for each `g` in `g_values`.
    hx_opt : Array
        Optimal transverse field $h_x^*(g)$.
    e_opt : Array
        Gaussian ground-state energy per spin $E_{\mathrm{GS}}(g) / N$.
    n_per_spin : Array
        Gaussian photon number per spin $\langle n \rangle_{\mathrm{GS}} / N = (h_x^*)^2 / (4 g^2)$.
    """
    hx = jnp.asarray(h_x_grid, dtype=jnp.float64).reshape(-1)
    es = jnp.asarray(e_spin_grid, dtype=jnp.float64).reshape(-1)
    gs = jnp.asarray(g_values, dtype=jnp.float64).reshape(-1)
    w = float(omega)

    g_safe = jnp.where(gs > 0.0, gs, 1.0)
    # Shape: (n_g, n_hx)
    e_tot = (w / (4.0 * g_safe[:, None] ** 2)) * (hx[None, :] ** 2) + es[None, :]
    # At g == 0, h_x must be 0
    zero_mask = gs <= 0.0
    idx_raw = jnp.argmin(e_tot, axis=1)
    idx_zero = jnp.argmin(jnp.abs(hx))
    idx_opt = jnp.where(zero_mask, idx_zero, idx_raw)

    hx_opt = hx[idx_opt]
    e_opt = jnp.where(zero_mask, es[idx_zero], e_tot[jnp.arange(gs.size), idx_opt])
    n_per_spin = jnp.where(zero_mask, 0.0, (hx_opt**2) / (4.0 * g_safe**2))
    return idx_opt, hx_opt, e_opt, n_per_spin


# ---------------------------------------------------------------------------
# Effective spin Hamiltonian, variational energy, and compiled JAX L-BFGS step
# ---------------------------------------------------------------------------


def effective_spin_parameters(
    model: DickeIsingModel,
    lam: float,
    xi: float,
    Sx_s: float,
    *,
    break_z2: bool = True,
) -> EffectiveSpinParameters:
    r"""Compute exact Pauli-basis coefficients of $H_{\mathrm{eff}}$ (`Eqs. (13)–(14)`, `App. B–C`)."""
    N = model.n_sites
    w = float(model.omega)
    e = float(model.eps)
    g = float(model.g)
    J = float(model.J)
    l_f = float(lam)
    x_f = float(xi)
    sx_eff = float(Sx_s) if break_z2 else 0.0

    # Variance of rotation angle theta = (g'/w) * lam * p_pap with Var(p_pap) = 0.5 * exp(-2 xi)
    v = (4.0 * (l_f**2) * (g**2) / (N * (w**2))) * math.exp(-2.0 * x_f)
    alpha1 = math.exp(-0.5 * v)
    alpha4 = alpha1**4

    g_prime = 2.0 * math.sqrt(2.0) * g / math.sqrt(N)
    Delta_x = -((1.0 - l_f) * g_prime / w) * sx_eff

    hz = 0.5 * e * alpha1
    hx = -(4.0 * (g**2) / (N * w)) * ((1.0 - l_f) ** 2) * sx_eff
    cxx = (2.0 * (g**2) / (N * w)) * (l_f**2 - 2.0 * l_f)
    Jzz = J * 0.5 * (1.0 + alpha4)
    Jyy = J * 0.5 * (1.0 - alpha4)
    E_const = (
        w * (math.sinh(x_f) ** 2)
        + 0.5 * w * (Delta_x**2)
        + ((g**2) / w) * (l_f**2 - 2.0 * l_f)
    )

    return EffectiveSpinParameters(
        n_sites=N,
        pbc=model.pbc,
        hz=hz,
        hx=hx,
        cxx=cxx,
        Jzz=Jzz,
        Jyy=Jyy,
        E_const=E_const,
        Delta_x=Delta_x,
        alpha1=alpha1,
        alpha4=alpha4,
        lam=l_f,
        xi=x_f,
    )


def variational_energy(
    model: DickeIsingModel,
    lam: Array | float,
    xi: Array | float,
    moments: SpinExpectations,
    *,
    break_z2: bool = True,
) -> Array:
    r"""Evaluate exact NGS variational energy functional $\mathcal{E}(\lambda, \xi)$ (`Eq. (15)` + dressed Ising)."""
    N = float(model.n_sites)
    w = jnp.asarray(model.omega, dtype=jnp.float64)
    e = jnp.asarray(model.eps, dtype=jnp.float64)
    g = jnp.asarray(model.g, dtype=jnp.float64)
    J = jnp.asarray(model.J, dtype=jnp.float64)
    l_v = jnp.asarray(lam, dtype=jnp.float64)
    x_v = jnp.asarray(xi, dtype=jnp.float64)

    sx_s = jnp.asarray(moments.Sx if break_z2 else 0.0, dtype=jnp.float64)
    sz_s = jnp.asarray(moments.Sz, dtype=jnp.float64)
    sx2_s = jnp.asarray(moments.Sx2, dtype=jnp.float64)
    nn_zz = jnp.asarray(moments.nn_zz, dtype=jnp.float64)
    nn_yy = jnp.asarray(moments.nn_yy, dtype=jnp.float64)

    v = (4.0 * (l_v**2) * (g**2) / (N * (w**2))) * jnp.exp(-2.0 * x_v)
    alpha1 = jnp.exp(-0.5 * v)
    alpha4 = alpha1**4

    e_bos = w * (jnp.sinh(x_v) ** 2)
    e_sz = e * alpha1 * sz_s
    e_disp = -(4.0 * (g**2) / (N * w)) * ((1.0 - l_v) ** 2) * (sx_s**2)
    e_quad = (4.0 * (g**2) / (N * w)) * (l_v**2 - 2.0 * l_v) * sx2_s
    e_ising = -J * (0.5 * (1.0 + alpha4) * nn_zz + 0.5 * (1.0 - alpha4) * nn_yy)
    return e_bos + e_sz + e_disp + e_quad + e_ising


@lru_cache(maxsize=16)
def _get_boson_lbfgs_kernel(break_z2: bool, max_steps: int, gtol: float):
    """Compile and cache pure-JAX 2-parameter `(lam, xi)` L-BFGS minimizer."""

    @jax.jit
    def kernel(
        p_init: Array,
        N: Array,
        w: Array,
        e: Array,
        g: Array,
        J: Array,
        sx_s: Array,
        sz_s: Array,
        sx2_s: Array,
        nn_zz: Array,
        nn_yy: Array,
    ) -> tuple[Array, Array]:
        sx_use = sx_s if break_z2 else jnp.asarray(0.0, dtype=jnp.float64)
        g2_nw = 4.0 * (g**2) / (N * w)
        g2_nw2 = 4.0 * (g**2) / (N * (w**2))

        def loss(p: Array) -> Array:
            l_v = p[0]
            x_v = jnp.clip(p[1], -6.0, 6.0)
            v = g2_nw2 * (l_v**2) * jnp.exp(-2.0 * x_v)
            a1 = jnp.exp(-0.5 * v)
            a4 = a1**4
            return (
                w * (jnp.sinh(x_v) ** 2)
                + e * a1 * sz_s
                - g2_nw * ((1.0 - l_v) ** 2) * (sx_use**2)
                + g2_nw * (l_v**2 - 2.0 * l_v) * sx2_s
                - J * (0.5 * (1.0 + a4) * nn_zz + 0.5 * (1.0 - a4) * nn_yy)
            )

        sol = _lbfgs(loss, p_init, gtol=gtol, max_steps=max_steps)
        p_opt = jnp.array([sol.x[0], jnp.clip(sol.x[1], -6.0, 6.0)], dtype=jnp.float64)
        return p_opt, loss(p_opt)

    return kernel


def optimize_boson_parameters(
    model: DickeIsingModel,
    moments: SpinExpectations,
    *,
    lam_init: float = 0.3,
    xi_init: float = 0.0,
    break_z2: bool = True,
    gtol: float = 1e-13,
    max_steps: int = 200,
) -> tuple[float, float, float]:
    r"""Minimize $\mathcal{E}(\lambda, \xi)$ at fixed spin moments via compiled `gaussianx.minimizers.lbfgs`.

    Returns `(lam_opt, xi_opt, energy_opt)`.
    """
    kernel = _get_boson_lbfgs_kernel(bool(break_z2), int(max_steps), float(gtol))
    with jax.enable_x64():
        p_opt, e_opt = kernel(
            jnp.array([float(lam_init), float(xi_init)], dtype=jnp.float64),
            jnp.asarray(float(model.n_sites), dtype=jnp.float64),
            jnp.asarray(float(model.omega), dtype=jnp.float64),
            jnp.asarray(float(model.eps), dtype=jnp.float64),
            jnp.asarray(float(model.g), dtype=jnp.float64),
            jnp.asarray(float(model.J), dtype=jnp.float64),
            jnp.asarray(float(moments.Sx), dtype=jnp.float64),
            jnp.asarray(float(moments.Sz), dtype=jnp.float64),
            jnp.asarray(float(moments.Sx2), dtype=jnp.float64),
            jnp.asarray(float(moments.nn_zz), dtype=jnp.float64),
            jnp.asarray(float(moments.nn_yy), dtype=jnp.float64),
        )
    return float(p_opt[0]), float(p_opt[1]), float(e_opt)


def dressed_observables(
    model: DickeIsingModel,
    lam: float,
    xi: float,
    moments: SpinExpectations,
    *,
    break_z2: bool = True,
) -> tuple[float, float, float]:
    r"""Compute dressed physical observables `(n_photons, mz, ms2)` (`App. C` Eqs. (C3), (C5), (C6)).

    Returns
    -------
    n_photons : float
        Total cavity photon number $\langle a^\dagger a \rangle_{\mathrm{NGS}}$.
    mz : float
        Longitudinal magnetization per spin $\langle S^z \rangle_{\mathrm{NGS}} / N$.
    ms2 : float
        Staggered squared magnetization $\langle m_s^2 \rangle_{\mathrm{NGS}} = \frac{1}{N^2}\sum_{i,j}(-1)^{i-j}\langle \sigma_i^z \sigma_j^z \rangle_{\mathrm{NGS}}$.
    """
    N = model.n_sites
    w = float(model.omega)
    g = float(model.g)
    l_f = float(lam)
    x_f = float(xi)
    sx_s = float(moments.Sx) if break_z2 else 0.0

    v = (4.0 * (l_f**2) * (g**2) / (N * (w**2))) * math.exp(-2.0 * x_f)
    alpha1 = math.exp(-0.5 * v)
    alpha4 = alpha1**4

    n_photons = (
        math.sinh(x_f) ** 2
        + (4.0 * (g**2) / (N * (w**2))) * (1.0 - l_f**2) * (sx_s**2)
        + (4.0 * (g**2) / (N * (w**2))) * (l_f**2) * float(moments.Sx2)
    )
    mz = alpha1 * float(moments.Sz) / float(N)
    ms2 = 0.5 * (1.0 + alpha4) * float(moments.ms2_z) + 0.5 * (1.0 - alpha4) * float(moments.ms2_y)
    return float(n_photons), float(mz), float(ms2)


# ---------------------------------------------------------------------------
# Backend-agnostic self-consistent alternating NGS / GS optimization loop
# ---------------------------------------------------------------------------


def _run_single_ngs_loop(
    model: DickeIsingModel,
    spin_solver: SpinSolverCallback,
    *,
    mode: str,
    lam_init: float,
    xi_init: float,
    Sx_init: float,
    break_z2: bool,
    max_iter: int,
    tol: float,
    min_iter: int,
    damping: float,
    init_spin_state: Any,
    boson_gtol: float,
    boson_max_steps: int,
) -> DickeIsingNGSResult:
    lam = 0.0 if mode == "gs" else float(lam_init)
    xi = 0.0 if mode == "gs" else float(xi_init)
    sx_s = float(Sx_init) if break_z2 else 0.0
    spin_state = init_spin_state

    energy_history: list[float] = []
    delta_history: list[float] = []
    spin_flags: list[bool | None] = []
    converged = False
    moments: SpinExpectations | None = None
    E_cur = float("inf")
    E_prev = float("inf")

    for it in range(int(max_iter)):
        eff = effective_spin_parameters(model, lam, xi, sx_s, break_z2=break_z2)
        moments = spin_solver(eff, spin_state)
        spin_state = moments.spin_state
        spin_flags.append(getattr(moments, "converged", None))

        new_sx = float(moments.Sx) if break_z2 else 0.0
        if damping > 0.0 and it > 0:
            sx_next = (1.0 - damping) * new_sx + damping * sx_s
        else:
            sx_next = new_sx

        if mode == "gs":
            lam_next, xi_next = 0.0, 0.0
            E_cur = float(
                variational_energy(model, 0.0, 0.0, moments, break_z2=break_z2)
            )
        else:
            lam_opt, xi_opt, E_cur = optimize_boson_parameters(
                model,
                moments,
                lam_init=lam,
                xi_init=xi,
                break_z2=break_z2,
                gtol=boson_gtol,
                max_steps=boson_max_steps,
            )
            if damping > 0.0 and it > 0:
                lam_next = (1.0 - damping) * lam_opt + damping * lam
                xi_next = (1.0 - damping) * xi_opt + damping * xi
            else:
                lam_next, xi_next = lam_opt, xi_opt

        energy_history.append(E_cur)
        if it > 0:
            dE = abs(E_cur - E_prev)
            delta_history.append(dE)
            if (
                it + 1 >= int(min_iter)
                and dE < float(tol)
                and abs(sx_next - sx_s) <= max(1e-7 * model.n_sites, 10.0 * math.sqrt(float(tol)))
                and abs(lam_next - lam) <= max(1e-5, 10.0 * math.sqrt(float(tol)))
            ):
                lam, xi, sx_s = lam_next, xi_next, sx_next
                converged = True
                break

        lam, xi, sx_s = lam_next, xi_next, sx_next
        E_prev = E_cur

    assert moments is not None
    eff_final = effective_spin_parameters(model, lam, xi, sx_s, break_z2=break_z2)
    n_ph, mz, ms2 = dressed_observables(model, lam, xi, moments, break_z2=break_z2)
    return DickeIsingNGSResult(
        energy=float(E_cur),
        energy_per_spin=float(E_cur) / float(model.n_sites),
        lam=float(lam),
        xi=float(xi),
        Delta_x=float(eff_final.Delta_x),
        n_photons=float(n_ph),
        n_per_spin=float(n_ph) / float(model.n_sites),
        mz=float(mz),
        ms2=float(ms2),
        Sx_s=float(moments.Sx),
        Sz_s=float(moments.Sz),
        Sx2_s=float(moments.Sx2),
        max_bond=int(moments.max_bond),
        n_iters=len(energy_history),
        energy_history=tuple(energy_history),
        delta_energy_history=tuple(delta_history),
        converged=converged,
        spin_state=spin_state,
        spin_solves_converged=_all_converged(spin_flags),
    )


def _all_converged(flags: list[bool | None]) -> bool | None:
    if False in flags:
        return False
    if None in flags:
        return None
    return True


def solve_dicke_ising_ngs(
    model: DickeIsingModel,
    spin_solver: SpinSolverCallback,
    *,
    mode: str = "ngs",
    lam_init: float | None = None,
    xi_init: float = 0.0,
    Sx_init: float | None = None,
    break_z2: bool = True,
    multi_start: bool = False,
    max_iter: int = 60,
    min_iter: int = 2,
    tol: float = 1e-10,
    damping: float = 0.0,
    init_spin_state: Any = None,
    boson_gtol: float = 1e-13,
    boson_max_steps: int = 200,
) -> DickeIsingNGSResult:
    r"""Solve the Dicke or Dicke–Ising ground state by self-consistent NGS (or GS) optimization (`Sec. III.C`).

    Alternates solving the effective spin Hamiltonian $H_{\mathrm{eff}}$ via the
    pluggable `spin_solver` callback and minimizing the variational energy
    $\mathcal{E}(\lambda, \xi)$ over $(\lambda, \xi)$ (or fixing $\lambda = \xi = 0$
    when `mode="gs"`).

    Parameters
    ----------
    model : DickeIsingModel
        Hamiltonian parameters.
    spin_solver : callable
        Callback `(eff_params: EffectiveSpinParameters, prev_state) -> SpinExpectations`.
    mode : {'ngs', 'gs'}, default='ngs'
        `'ngs'` optimizes $(\lambda, \xi, \Delta_x^*)$; `'gs'` restricts to the
        Gaussian baseline ($\lambda = \xi = 0$).
    lam_init : float or None, optional
        Initial dressing parameter $\lambda$. Defaults to `0.3` for `'ngs'` and `0.0` for `'gs'`.
    xi_init : float, default=0.0
        Initial quadrature squeezing parameter $\xi$.
    Sx_init : float or None, optional
        Initial bare collective spin expectation $\langle S^x \rangle_{\mathrm{s}}$
        seeding the symmetry-breaking displacement $\Delta_x^*$. Defaults to
        `0.25 * model.n_sites` when `break_z2=True`.
    break_z2 : bool, default=True
        Allow spontaneous cavity displacement $\Delta_x^* \ne 0$ ($\mathbb{Z}_2$ breaking).
    multi_start : bool, default=False
        If `True`, run both a normal-phase seed ($\langle S^x \rangle_{\mathrm{s}} = 0$)
        and a superradiant seed ($\langle S^x \rangle_{\mathrm{s}} = 0.45 N$) and return
        the strictly lower variational energy branch (eliminates hysteresis across
        first-order transitions).
    max_iter : int, default=60
        Maximum outer self-consistent iterations.
    min_iter : int, default=2
        Minimum outer iterations before declaring convergence.
    tol : float, default=1e-10
        Outer energy convergence threshold $|E_i - E_{i-1}| < \mathrm{tol}$.
    damping : float, default=0.0
        Optional linear mixing fraction in `[0, 1)` for outer parameter updates.
    init_spin_state : Any, optional
        Optional initial spin state forwarded to `spin_solver`.
    """
    if mode not in ("ngs", "gs"):
        raise ValueError(f"mode must be 'ngs' or 'gs', got {mode!r}.")
    if not (0.0 <= float(damping) < 1.0):
        raise ValueError(f"damping must lie in [0, 1), got {damping}.")

    N = model.n_sites
    if multi_start and break_z2:
        seeds = (
            (0.0 if mode == "gs" else 0.5, 0.0, 0.0, None),
            (0.0 if mode == "gs" else 0.15, 0.0, 0.45 * N, init_spin_state),
        )
        results = [
            _run_single_ngs_loop(
                model,
                spin_solver,
                mode=mode,
                lam_init=l0,
                xi_init=x0,
                Sx_init=sx0,
                break_z2=True,
                max_iter=max_iter,
                tol=tol,
                min_iter=min_iter,
                damping=damping,
                init_spin_state=st0,
                boson_gtol=boson_gtol,
                boson_max_steps=boson_max_steps,
            )
            for l0, x0, sx0, st0 in seeds
        ]
        return min(results, key=lambda r: r.energy)

    l0 = 0.0 if mode == "gs" else (0.3 if lam_init is None else float(lam_init))
    sx0 = (0.25 * N if Sx_init is None else float(Sx_init)) if break_z2 else 0.0
    return _run_single_ngs_loop(
        model,
        spin_solver,
        mode=mode,
        lam_init=l0,
        xi_init=float(xi_init),
        Sx_init=sx0,
        break_z2=break_z2,
        max_iter=max_iter,
        tol=tol,
        min_iter=min_iter,
        damping=damping,
        init_spin_state=init_spin_state,
        boson_gtol=boson_gtol,
        boson_max_steps=boson_max_steps,
    )


# ---------------------------------------------------------------------------
# Pure-JAX exact collective-spin Dicke solvers (S = N/2, dim = N + 1)
# ---------------------------------------------------------------------------


def exact_dicke_spin_solver(n_sites: int) -> SpinSolverCallback:
    r"""Return a pure-JAX exact spin solver in the symmetric Dicke subspace $S = N/2$ ($\dim = N + 1$).

    Uses `gaussianx.group.su2.spin_matrices(N / 2)` so solving $H_{\mathrm{eff}}$
    up to $N = 100$ takes under a millisecond. Requires $J_{zz} = J_{yy} = 0$.
    """
    N = int(n_sites)
    if N < 1:
        raise ValueError(f"n_sites must be >= 1, got {n_sites}.")

    with jax.enable_x64():
        sx_j, _, sz_j, _, _ = spin_matrices(0.5 * N)
        Sx_mat = np.asarray(jnp.real(sx_j), dtype=np.float64)
        Sz_mat = np.asarray(jnp.real(sz_j), dtype=np.float64)
        Sx2_mat = Sx_mat @ Sx_mat
        I_mat = np.eye(N + 1, dtype=np.float64)

    def solver(eff: EffectiveSpinParameters, prev_state: Any = None) -> SpinExpectations:
        if abs(eff.Jzz) > 1e-15 or abs(eff.Jyy) > 1e-15:
            raise ValueError(
                "exact_dicke_spin_solver only supports J = 0 (pure Dicke model); "
                f"got Jzz={eff.Jzz}, Jyy={eff.Jyy}."
            )
        # Convert Pauli-sum coefficients back to collective S^alpha = 0.5 sum sigma^alpha:
        #   hz sum sigma^z = 2 hz S^z
        #   hx sum sigma^x = 2 hx S^x
        #   cxx sum_{i<j} sigma_i^x sigma_j^x = 2 cxx (S^x)^2 - 0.5 N cxx I
        H_mat = (
            (eff.E_const - 0.5 * N * eff.cxx) * I_mat
            + (2.0 * eff.hz) * Sz_mat
            + (2.0 * eff.hx) * Sx_mat
            + (2.0 * eff.cxx) * Sx2_mat
        )
        H_mat = 0.5 * (H_mat + H_mat.T)
        evals, evecs = np.linalg.eigh(H_mat)
        psi = evecs[:, 0]
        sx_val = float(psi @ (Sx_mat @ psi))
        sz_val = float(psi @ (Sz_mat @ psi))
        sx2_val = float(psi @ (Sx2_mat @ psi))
        return SpinExpectations(
            Sx=sx_val,
            Sz=sz_val,
            Sx2=sx2_val,
            nn_zz=0.0,
            nn_yy=0.0,
            ms2_z=0.0,
            ms2_y=0.0,
            energy=float(evals[0]),
            max_bond=1,
            spin_state=psi,
        )

    return solver


def solve_dicke_exact(
    n_sites: int,
    g: float,
    *,
    omega: float = 1.0,
    eps: float = 1.0,
    n_max: int = 80,
    dense_threshold: int = 1024,
    lanczos_m: int = 60,
    max_restarts: int = 12,
    tol: float = 1e-11,
) -> ExactDickeResult:
    r"""Solve the exact finite-$N$ Dicke ground state in the $(N + 1) \times (n_{\max} + 1)$ symmetric-$S$ Fock space.

    Uses `gaussianx.fock.ground_state` (dense `eigh` for $D \le \text{dense\_threshold}$
    and matrix-free restarted Lanczos `geometry.krylov.lanczos_ground_state` above),
    reproducing converged spin–boson reference DMRG for $J = 0$ up to $N = 100$
    without requiring `quimb`.
    """
    from ..fock.compile import FockOperator
    from ..fock.solve import ground_state as fock_ground_state
    from ..fock.spaces import BosonFock, ProductSpace, SpinFock

    N = int(n_sites)
    d_s = N + 1
    d_b = int(n_max) + 1
    w = float(omega)
    e = float(eps)
    g_f = float(g)
    g_sb = 2.0 * g_f / math.sqrt(N)

    with jax.enable_x64():
        sx_j, _, sz_j, _, _ = spin_matrices(0.5 * N)
        Sx_mat = jnp.real(sx_j)
        sz_diag = jnp.real(jnp.diagonal(sz_j))
        n_diag = jnp.arange(d_b, dtype=jnp.float64)
        sub = jnp.sqrt(jnp.arange(1, d_b, dtype=jnp.float64))
        diag_2d = e * sz_diag[:, None] + w * n_diag[None, :]

        def matvec(psi: Array) -> Array:
            p = psi.reshape(d_s, d_b)
            out = diag_2d.astype(p.dtype) * p
            if g_sb != 0.0:
                sp = Sx_mat.astype(p.dtype) @ p
                # Apply (a + a^\dag) along boson axis 1 in O(d_s * d_b)
                z = jnp.zeros((d_s, 1), dtype=p.dtype)
                ap = jnp.concatenate((sp[:, 1:] * sub[None, :], z), axis=1)
                adp = jnp.concatenate((z, sp[:, :-1] * sub[None, :]), axis=1)
                out = out + g_sb * (ap + adp)
            return out.reshape(-1)

        space = ProductSpace((SpinFock(1, spin=0.5 * N), BosonFock(1, d_b)))
        H_op = FockOperator(space=space, matvec=matvec, dtype=jnp.float64)

        # Deterministic parity-mixed initial vector for Lanczos
        v0 = None
        if d_s * d_b > dense_threshold:
            rng = np.random.default_rng(42)
            v0_np = rng.normal(size=(d_s, d_b)) * np.exp(-0.05 * np.arange(d_b)[None, :])
            v0_np[-1, 0] += 2.0
            v0_np /= np.linalg.norm(v0_np)
            v0 = jnp.asarray(v0_np.reshape(-1), dtype=jnp.float64)

        E0, psi0 = fock_ground_state(
            H_op,
            v0=v0,
            m=lanczos_m,
            max_restarts=max_restarts,
            tol=tol,
            dense_threshold=dense_threshold,
        )
        p2 = jnp.abs(psi0.reshape(d_s, d_b)) ** 2
        n_ph = float(jnp.sum(p2 * n_diag[None, :]))
        mz = float(jnp.sum(p2 * sz_diag[:, None])) / float(N)
        tail = float(jnp.sum(p2[:, -1]))
        E_val = float(jnp.real(E0))

    return ExactDickeResult(
        energy=E_val,
        energy_per_spin=E_val / float(N),
        n_photons=n_ph,
        n_per_spin=n_ph / float(N),
        mz=mz,
        ms2=0.0,
        cutoff_tail=tail,
    )


# ---------------------------------------------------------------------------
# Pure-JAX exact small-N Dicke–Ising spin & coupled spin–boson Fock solvers
# ---------------------------------------------------------------------------


def _apply_pauli_spin(psi: Array, site: int, n_sites: int, pauli: str) -> Array:
    """Apply Pauli X, Y, or Z to spin `site` of a `(2**n_sites, ...)` array."""
    tail = psi.shape[1:]
    t = psi.reshape((1 << site, 2, 1 << (n_sites - 1 - site)) + tail)
    if pauli == "Z":
        out = jnp.stack((t[:, 0], -t[:, 1]), axis=1)
    elif pauli == "X":
        out = jnp.stack((t[:, 1], t[:, 0]), axis=1)
    elif pauli == "Y":
        out = jnp.stack((-1j * t[:, 1], 1j * t[:, 0]), axis=1)
    else:
        raise ValueError(f"Unknown Pauli {pauli!r}.")
    return out.reshape(psi.shape)


def exact_dicke_ising_spin_solver(
    n_sites: int,
    *,
    pbc: bool = True,
    dense_threshold: int = 1024,
) -> SpinSolverCallback:
    r"""Return a pure-JAX exact $2^N$ spin-sector solver for small-$N$ Dicke–Ising chains ($N \le 12$)."""
    from ..fock.compile import FockOperator
    from ..fock.solve import ground_state as fock_ground_state
    from ..fock.spaces import SpinFock

    N = int(n_sites)
    if N < 1 or N > 14:
        raise ValueError(f"exact_dicke_ising_spin_solver supports 1 <= N <= 14, got {n_sites}.")
    dim = 1 << N
    bonds = tuple((i, i + 1) for i in range(N - 1)) + (((N - 1, 0),) if (pbc and N >= 3) else ())

    states = np.arange(dim, dtype=np.int64)
    shifts = np.arange(N - 1, -1, -1, dtype=np.int64)
    bits = (states[:, None] >> shifts[None, :]) & 1
    sz_np = (1.0 - 2.0 * bits).astype(np.float64)  # (dim, N)
    sz_sum_np = np.sum(sz_np, axis=1)  # (dim,)
    stag_signs = np.where((np.arange(N) % 2) == 0, 1.0, -1.0)
    stag_z_np = (sz_np @ stag_signs) / float(N)  # (dim,)
    nn_zz_diag_np = (
        np.sum(np.stack([sz_np[:, i] * sz_np[:, j] for i, j in bonds], axis=1), axis=1)
        if bonds
        else np.zeros((dim,), dtype=np.float64)
    )

    with jax.enable_x64():
        sz_sum_j = jnp.asarray(sz_sum_np, dtype=jnp.float64)
        nn_zz_diag_j = jnp.asarray(nn_zz_diag_np, dtype=jnp.float64)
        stag_z_j = jnp.asarray(stag_z_np, dtype=jnp.float64)
        space = SpinFock(N)

    def _apply_Sx_total(v: Array) -> Array:
        acc = jnp.zeros_like(v)
        for i in range(N):
            acc = acc + _apply_pauli_spin(v, i, N, "X")
        return 0.5 * acc

    def _apply_yy_bond(v: Array, i: int, j: int) -> Array:
        # sigma_i^y sigma_j^y |s> = (-1)^{bit_i == bit_j} (-1) |s ^ e_i ^ e_j>
        # Since sigma^y = -i * (i sigma^y), apply real (i sigma^y) on both and negate.
        vi = _apply_pauli_spin(_apply_pauli_spin(v, i, N, "X"), i, N, "Z")
        vij = _apply_pauli_spin(_apply_pauli_spin(vi, j, N, "X"), j, N, "Z")
        return -vij

    def solver(eff: EffectiveSpinParameters, prev_state: Any = None) -> SpinExpectations:
        with jax.enable_x64():
            # Diagonal part: E_const - 0.5*N*cxx + hz sum sz - Jzz sum nn_zz
            diag = (
                (eff.E_const - 0.5 * N * eff.cxx)
                + eff.hz * sz_sum_j
                - eff.Jzz * nn_zz_diag_j
            )

            def matvec(v: Array) -> Array:
                out = diag.astype(v.dtype) * v
                if abs(eff.hx) > 0.0 or abs(eff.cxx) > 0.0:
                    sx_v = _apply_Sx_total(v)
                    if abs(eff.hx) > 0.0:
                        out = out + (2.0 * eff.hx) * sx_v
                    if abs(eff.cxx) > 0.0:
                        out = out + (2.0 * eff.cxx) * _apply_Sx_total(sx_v)
                if abs(eff.Jyy) > 0.0 and bonds:
                    acc_yy = jnp.zeros_like(v)
                    for i, j in bonds:
                        acc_yy = acc_yy + _apply_yy_bond(v, i, j)
                    out = out - eff.Jyy * acc_yy
                return out

            H_op = FockOperator(space=space, matvec=matvec, dtype=jnp.float64)
            E0, psi = fock_ground_state(
                H_op,
                v0=prev_state if (prev_state is not None and dim > dense_threshold) else None,
                dense_threshold=dense_threshold,
            )
            psi_r = jnp.real(psi)
            p2 = psi_r**2
            sx_psi = _apply_Sx_total(psi_r)
            Sx_val = float(jnp.dot(psi_r, sx_psi))
            Sx2_val = float(jnp.dot(sx_psi, sx_psi))
            Sz_val = 0.5 * float(jnp.dot(p2, sz_sum_j))
            nn_zz_val = float(jnp.dot(p2, nn_zz_diag_j))
            nn_yy_val = 0.0
            for i, j in bonds:
                nn_yy_val += float(jnp.dot(psi_r, _apply_yy_bond(psi_r, i, j)))
            ms2_z_val = float(jnp.dot(p2, stag_z_j**2))

            # Staggered y operator M_sy = (1/N) sum_i (-1)^i sigma_i^y => <M_sy^2> = || (i M_sy) psi ||^2
            imy_psi = jnp.zeros_like(psi_r)
            for i in range(N):
                sgn = 1.0 if (i % 2 == 0) else -1.0
                imy_psi = imy_psi + sgn * _apply_pauli_spin(
                    _apply_pauli_spin(psi_r, i, N, "X"), i, N, "Z"
                )
            ms2_y_val = float(jnp.dot(imy_psi, imy_psi)) / float(N * N)

        return SpinExpectations(
            Sx=Sx_val,
            Sz=Sz_val,
            Sx2=Sx2_val,
            nn_zz=nn_zz_val,
            nn_yy=nn_yy_val,
            ms2_z=ms2_z_val,
            ms2_y=ms2_y_val,
            energy=float(jnp.real(E0)),
            max_bond=1,
            spin_state=psi_r,
        )

    return solver


def solve_dicke_ising_fock_exact(
    model: DickeIsingModel,
    *,
    n_max: int = 30,
    dense_threshold: int = 1024,
    lanczos_m: int = 60,
    max_restarts: int = 12,
    tol: float = 1e-11,
) -> ExactDickeResult:
    r"""Exact coupled spin–boson ground state of `DickeIsingModel` via `gaussianx.fock` ($N \le 10$)."""
    from ..fock.compile import FockOperator
    from ..fock.solve import ground_state as fock_ground_state
    from ..fock.spaces import BosonFock, ProductSpace, SpinFock

    N = model.n_sites
    if N > 10:
        raise ValueError(f"solve_dicke_ising_fock_exact supports N <= 10, got N={N}.")
    d_s = 1 << N
    d_b = int(n_max) + 1
    w = float(model.omega)
    e = float(model.eps)
    g_f = float(model.g)
    J_f = float(model.J)
    g_pauli = g_f / math.sqrt(N)
    bonds = model.bonds

    states = np.arange(d_s, dtype=np.int64)
    shifts = np.arange(N - 1, -1, -1, dtype=np.int64)
    bits = (states[:, None] >> shifts[None, :]) & 1
    sz_np = (1.0 - 2.0 * bits).astype(np.float64)
    sz_sum_np = np.sum(sz_np, axis=1)
    stag_signs = np.where((np.arange(N) % 2) == 0, 1.0, -1.0)
    stag_z_np = (sz_np @ stag_signs) / float(N)
    nn_zz_np = (
        np.sum(np.stack([sz_np[:, i] * sz_np[:, j] for i, j in bonds], axis=1), axis=1)
        if bonds
        else np.zeros((d_s,), dtype=np.float64)
    )

    with jax.enable_x64():
        e_spin_diag = jnp.asarray(0.5 * e * sz_sum_np - J_f * nn_zz_np, dtype=jnp.float64)
        n_diag = jnp.arange(d_b, dtype=jnp.float64)
        sub = jnp.sqrt(jnp.arange(1, d_b, dtype=jnp.float64))
        diag_2d = e_spin_diag[:, None] + w * n_diag[None, :]
        sz_sum_j = jnp.asarray(sz_sum_np, dtype=jnp.float64)
        stag_z_j = jnp.asarray(stag_z_np, dtype=jnp.float64)

        def matvec(psi: Array) -> Array:
            p = psi.reshape(d_s, d_b)
            out = diag_2d.astype(p.dtype) * p
            if g_pauli != 0.0:
                sp = jnp.zeros_like(p)
                for i in range(N):
                    sp = sp + _apply_pauli_spin(p, i, N, "X")
                z = jnp.zeros((d_s, 1), dtype=p.dtype)
                ap = jnp.concatenate((sp[:, 1:] * sub[None, :], z), axis=1)
                adp = jnp.concatenate((z, sp[:, :-1] * sub[None, :]), axis=1)
                out = out + g_pauli * (ap + adp)
            return out.reshape(-1)

        space = ProductSpace((SpinFock(N), BosonFock(1, d_b)))
        H_op = FockOperator(space=space, matvec=matvec, dtype=jnp.float64)
        E0, psi0 = fock_ground_state(
            H_op,
            m=lanczos_m,
            max_restarts=max_restarts,
            tol=tol,
            dense_threshold=dense_threshold,
        )
        p2 = jnp.abs(psi0.reshape(d_s, d_b)) ** 2
        n_ph = float(jnp.sum(p2 * n_diag[None, :]))
        p_spin = jnp.sum(p2, axis=1)
        mz = 0.5 * float(jnp.dot(p_spin, sz_sum_j)) / float(N)
        ms2 = float(jnp.dot(p_spin, stag_z_j**2))
        tail = float(jnp.sum(p2[:, -1]))
        E_val = float(jnp.real(E0))

    return ExactDickeResult(
        energy=E_val,
        energy_per_spin=E_val / float(N),
        n_photons=n_ph,
        n_per_spin=n_ph / float(N),
        mz=mz,
        ms2=ms2,
        cutoff_tail=tail,
    )


__all__ = [
    "DickeIsingModel",
    "DickeIsingNGSResult",
    "EffectiveSpinParameters",
    "ExactDickeResult",
    "SpinExpectations",
    "SpinSolverCallback",
    "dicke_ising_afm_spinodal_g",
    "dicke_ising_fm_critical_g",
    "dicke_ising_tricritical_point",
    "dicke_mft_observables",
    "dressed_observables",
    "effective_spin_parameters",
    "exact_dicke_ising_spin_solver",
    "exact_dicke_spin_solver",
    "gaussian_effective_energy_curve",
    "optimize_boson_parameters",
    "solve_dicke_exact",
    "solve_dicke_ising_fock_exact",
    "solve_dicke_ising_ngs",
    "variational_energy",
]
