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
- Exact solvers via `gaussianx.fock`, for the symmetric $S = N/2$ subspace of the
  Dicke model ($N + 1$ spin states) and for small Dicke–Ising chains ($2^N$ spin states).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from .. import fock, lattice, solvers
from ..minimizers import lbfgs as _lbfgs
from ..operator import SpinHamiltonian
from ..operator.terms import OperatorSum, boson_linear_word, boson_quadratic_word, product_word
from ..results import SolveResult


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


def _variational_energy_scalar(
    lam: Array,
    xi: Array,
    N: Array | float,
    w: Array,
    e: Array,
    g: Array,
    J: Array,
    sx_s: Array,
    sz_s: Array,
    sx2_s: Array,
    nn_zz: Array,
    nn_yy: Array,
) -> Array:
    r"""Pure-JAX scalar evaluation of $\mathcal{E}(\lambda, \xi)$ from raw parameters and spin moments."""
    g2_nw = 4.0 * (g**2) / (N * w)
    v = (g2_nw / w) * (lam**2) * jnp.exp(-2.0 * xi)
    alpha1 = jnp.exp(-0.5 * v)
    alpha4 = alpha1**4
    return (
        w * (jnp.sinh(xi) ** 2)
        + e * alpha1 * sz_s
        - g2_nw * ((1.0 - lam) ** 2) * (sx_s**2)
        + g2_nw * (lam**2 - 2.0 * lam) * sx2_s
        - J * (0.5 * (1.0 + alpha4) * nn_zz + 0.5 * (1.0 - alpha4) * nn_yy)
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
    return _variational_energy_scalar(
        jnp.asarray(lam, dtype=jnp.float64),
        jnp.asarray(xi, dtype=jnp.float64),
        float(model.n_sites),
        jnp.asarray(model.omega, dtype=jnp.float64),
        jnp.asarray(model.eps, dtype=jnp.float64),
        jnp.asarray(model.g, dtype=jnp.float64),
        jnp.asarray(model.J, dtype=jnp.float64),
        jnp.asarray(moments.Sx if break_z2 else 0.0, dtype=jnp.float64),
        jnp.asarray(moments.Sz, dtype=jnp.float64),
        jnp.asarray(moments.Sx2, dtype=jnp.float64),
        jnp.asarray(moments.nn_zz, dtype=jnp.float64),
        jnp.asarray(moments.nn_yy, dtype=jnp.float64),
    )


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
    ) -> SolveResult:
        sx_use = sx_s if break_z2 else jnp.asarray(0.0, dtype=jnp.float64)

        def loss(p: Array) -> Array:
            return _variational_energy_scalar(
                p[0],
                jnp.clip(p[1], -6.0, 6.0),
                N,
                w,
                e,
                g,
                J,
                sx_use,
                sz_s,
                sx2_s,
                nn_zz,
                nn_yy,
            )

        sol = _lbfgs(loss, p_init, gtol=gtol, max_steps=max_steps)
        p_opt = jnp.array([sol.value[0], jnp.clip(sol.value[1], -6.0, 6.0)], dtype=jnp.float64)
        return replace(sol, value=p_opt, objective=loss(p_opt))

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
) -> SolveResult:
    r"""Minimize $\mathcal{E}(\lambda, \xi)$ at fixed spin moments via compiled `gaussianx.minimizers.lbfgs`.

    The result is unchecked: `value` is `(lam_opt, xi_opt)` as floats and `objective` the energy;
    `converged` reports whether the gradient fell below `gtol` within `max_steps`.
    """
    kernel = _get_boson_lbfgs_kernel(bool(break_z2), int(max_steps), float(gtol))
    with jax.enable_x64():
        sol = kernel(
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
    return replace(sol, value=(float(sol.value[0]), float(sol.value[1])), objective=float(sol.objective))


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
) -> SolveResult:
    lam = 0.0 if mode == "gs" else float(lam_init)
    xi = 0.0 if mode == "gs" else float(xi_init)
    sx_s = float(Sx_init) if break_z2 else 0.0
    spin_state = init_spin_state

    energy_history: list[float] = []
    delta_history: list[float] = []
    spin_flags: list[bool | None] = []
    boson_flags: list[bool | None] = []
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
            boson = optimize_boson_parameters(
                model,
                moments,
                lam_init=lam,
                xi_init=xi,
                break_z2=break_z2,
                gtol=boson_gtol,
                max_steps=boson_max_steps,
            )
            (lam_opt, xi_opt), E_cur = boson.value, boson.objective
            boson_flags.append(bool(boson.converged))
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
    return SolveResult(
        value={"lam": float(lam), "xi": float(xi), "spin_state": spin_state},
        residual=delta_history[-1] if delta_history else math.inf,
        steps=len(energy_history),
        converged=converged,
        objective=float(E_cur),
        aux={
            "energy_per_spin": float(E_cur) / float(model.n_sites),
            "Delta_x": float(eff_final.Delta_x),
            "n_photons": float(n_ph),
            "n_per_spin": float(n_ph) / float(model.n_sites),
            "mz": float(mz),
            "ms2": float(ms2),
            "Sx_s": float(moments.Sx),
            "Sz_s": float(moments.Sz),
            "Sx2_s": float(moments.Sx2),
            "max_bond": int(moments.max_bond),
            "energy_history": tuple(energy_history),
            "delta_energy_history": tuple(delta_history),
            "spin_solves_converged": _all_converged(spin_flags),
            "boson_solves_converged": _all_converged(boson_flags or [None]),
        },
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
) -> SolveResult:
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

    Returns
    -------
    SolveResult
        `value` holds the boson parameters `"lam"`, `"xi"` and the final `"spin_state"`,
        `objective` the total variational energy, `residual` the last outer energy change
        (infinite after one iteration) and `steps` the number of outer iterations. `aux`
        holds the observables `"energy_per_spin"`, `"Delta_x"`, `"n_photons"`,
        `"n_per_spin"`, `"mz"`, `"ms2"`, the bare spin moments `"Sx_s"`, `"Sz_s"`,
        `"Sx2_s"`, the bond dimension `"max_bond"`, the `"energy_history"` and
        `"delta_energy_history"` of the outer loop, and `"spin_solves_converged"` and
        `"boson_solves_converged"`: true if every inner solve converged, false if any
        stopped at its cap, `None` if the solver does not report convergence (the spin
        solver), or in `"gs"` mode, which has no boson solves.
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
        return solvers.lowest(results)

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
# Exact solvers: one spin N/2 for J = 0, N spins 1/2 otherwise
# ---------------------------------------------------------------------------


def _pauli_sum(
    n_sites: int, axis: int, *, strength: Array | float = 0.0, pairs: np.ndarray | float = 0.0
) -> SpinHamiltonian:
    r"""$f \sum_i \sigma_i^a + \frac{1}{2}\sum_{i \ne j} w_{ij}\, \sigma_i^a \sigma_j^a$ for $a = x, y, z$ (`axis` 0, 1, 2), with $f$ = `strength` and $w$ = `pairs`."""
    h = jnp.zeros((n_sites, 3)).at[:, axis].set(-strength)
    J = jnp.zeros((n_sites, n_sites, 3, 3)).at[:, :, axis, axis].set(-pairs * (1.0 - np.eye(n_sites)))
    return SpinHamiltonian(J, h)


def _adjacency(model: DickeIsingModel) -> np.ndarray:
    """Symmetric matrix with entry 1 for every bond."""
    if model.pbc and model.n_sites >= 3:
        adj = lattice.PeriodicLattice.chain(model.n_sites).adjacency_matrix(double_bonds=False)
    else:
        adj = -lattice.open_chain_hopping(model.n_sites, t=1.0)
    return np.asarray(adj, dtype=np.float64)


def _exact_spin_solver(moments: dict[str, fock.FockOperator], dense_threshold: int = 1024) -> SpinSolverCallback:
    """Ground-state solver for the effective Hamiltonian, a linear combination of the `SpinExpectations` moments."""

    def solver(eff: EffectiveSpinParameters, prev_state: Any = None) -> SpinExpectations:
        coefficients = {
            "Sz": 2.0 * eff.hz,
            "Sx": 2.0 * eff.hx,
            "Sx2": 2.0 * eff.cxx,
            "nn_zz": -eff.Jzz,
            "nn_yy": -eff.Jyy,
        }
        with jax.enable_x64():
            H = sum(moments[name] * c for name, c in coefficients.items() if name in moments)
            e0, psi = fock.ground_state(H, v0=prev_state, dense_threshold=dense_threshold)
            values = {name: float(fock.expect(op, psi)) for name, op in moments.items()}
        # sum_{i<j} sigma_x^i sigma_x^j = 2 (S^x)^2 - N/2
        energy = float(e0) + eff.E_const - 0.5 * eff.n_sites * eff.cxx
        return SpinExpectations(**values, energy=energy, spin_state=psi)

    return solver


def exact_dicke_spin_solver(n_sites: int) -> SpinSolverCallback:
    r"""Return an exact spin solver in the symmetric subspace $S = N/2$ of dimension $N + 1$.

    Requires $J_{zz} = J_{yy} = 0$.
    """
    with jax.enable_x64():
        spin = fock.SpinFock(1, spin=0.5 * n_sites)
        Sx, _, Sz = spin.local_spin_ops(dtype=jnp.float64)
        matrices = {"Sx": Sx, "Sz": Sz, "Sx2": Sx @ Sx}
        solve = _exact_spin_solver({name: fock.compile_operator(op, spin) for name, op in matrices.items()})

    def solver(eff: EffectiveSpinParameters, prev_state: Any = None) -> SpinExpectations:
        if abs(eff.Jzz) > 1e-15 or abs(eff.Jyy) > 1e-15:
            raise ValueError(
                "exact_dicke_spin_solver only supports J = 0 (pure Dicke model); "
                f"got Jzz={eff.Jzz}, Jyy={eff.Jyy}."
            )
        return solve(eff, prev_state)

    return solver


def exact_dicke_ising_spin_solver(
    n_sites: int,
    *,
    pbc: bool = True,
    dense_threshold: int = 1024,
) -> SpinSolverCallback:
    r"""Return an exact spin solver on all $2^N$ states of a Dicke–Ising chain with $N \le 14$."""
    N = int(n_sites)
    if N < 1 or N > 14:
        raise ValueError(f"exact_dicke_ising_spin_solver supports 1 <= N <= 14, got {n_sites}.")
    bonds = _adjacency(DickeIsingModel(N, pbc=pbc))
    signs = (-1.0) ** np.arange(N)
    staggered = 2.0 * np.outer(signs, signs) / N**2

    def moment(axis: int, constant: float = 0.0, **weights: Any) -> fock.FockOperator:
        op = _pauli_sum(N, axis, **weights)
        return fock.compile_operator(op, fock.SpinFock(N), dense_threshold=dense_threshold) + constant

    with jax.enable_x64():
        moments = {
            "Sx": moment(0, strength=0.5),
            "Sz": moment(2, strength=0.5),
            "Sx2": moment(0, 0.25 * N, pairs=0.5),
            "nn_zz": moment(2, pairs=bonds),
            "nn_yy": moment(1, pairs=bonds),
            "ms2_z": moment(2, 1.0 / N, pairs=staggered),
            "ms2_y": moment(1, 1.0 / N, pairs=staggered),
        }
    return _exact_spin_solver(moments, dense_threshold)


def _solve_fock_exact(
    model: DickeIsingModel,
    spin: fock.SpinFock,
    spin_energy: Any,
    Sx: Any,
    *,
    n_max: int,
    dense_threshold: int,
    max_steps: int,
    tol: float,
) -> ExactDickeResult:
    r"""Ground state of $H_s + \omega\, a^\dagger a + (2g/\sqrt{N})\, S^x (a + a^\dagger)$ with at most `n_max` photons."""
    N = model.n_sites
    space = fock.ProductSpace((spin, fock.BosonFock(1, int(n_max) + 1)))
    photons = boson_quadratic_word(jnp.array([[model.omega]]))
    coupling = 2.0 * model.g / math.sqrt(N)
    H = OperatorSum(
        (
            product_word((spin_energy, None), sector=space.sector),
            product_word((None, photons), sector=space.sector),
            product_word((Sx, boson_linear_word(jnp.array([1.0, 0.0]))), coupling, sector=space.sector),
        )
    )
    e0, psi = fock.ground_state(
        fock.compile_operator(H, space, dense_threshold=dense_threshold),
        max_steps=max_steps,
        tol=tol,
        dense_threshold=dense_threshold,
    )
    probability = (psi**2).reshape(space.factor_dims)
    p_spin, p_photon = probability.sum(axis=1), probability.sum(axis=0)
    sz = spin.cartan_diag()
    energy, n_photons = float(e0), float(p_photon @ jnp.arange(p_photon.size))
    return ExactDickeResult(
        energy=energy,
        energy_per_spin=energy / N,
        n_photons=n_photons,
        n_per_spin=n_photons / N,
        mz=float(p_spin @ sz.sum(axis=1)) / N,
        ms2=float(p_spin @ (2.0 * sz @ (-1.0) ** jnp.arange(spin.n_sites) / N) ** 2),
        cutoff_tail=float(p_photon[-1]),
    )


def solve_dicke_exact(
    n_sites: int,
    g: float,
    *,
    omega: float = 1.0,
    eps: float = 1.0,
    n_max: int = 80,
    dense_threshold: int = 1024,
    max_steps: int = 2000,
    tol: float = 1e-11,
) -> ExactDickeResult:
    r"""Exact ground state of the Dicke model with at most `n_max` photons, for the collective spin $S = N/2$.

    The collective spin does not resolve single sites, so `ms2` is returned as 0.
    """
    with jax.enable_x64():
        spin = fock.SpinFock(1, spin=0.5 * n_sites)
        Sx, _, Sz = spin.local_spin_ops(dtype=jnp.float64)
        result = _solve_fock_exact(
            DickeIsingModel(int(n_sites), g=g, omega=omega),
            spin,
            eps * Sz,
            Sx,
            n_max=n_max,
            dense_threshold=dense_threshold,
            max_steps=max_steps,
            tol=tol,
        )
    return replace(result, ms2=0.0)


def solve_dicke_ising_fock_exact(
    model: DickeIsingModel,
    *,
    n_max: int = 30,
    dense_threshold: int = 1024,
    max_steps: int = 2000,
    tol: float = 1e-11,
) -> ExactDickeResult:
    r"""Exact ground state of `DickeIsingModel` with at most `n_max` photons, for $N \le 10$."""
    N = model.n_sites
    if N > 10:
        raise ValueError(f"solve_dicke_ising_fock_exact supports N <= 10, got N={N}.")
    with jax.enable_x64():
        return _solve_fock_exact(
            model,
            fock.SpinFock(N),
            _pauli_sum(N, 2, strength=0.5 * model.eps, pairs=-model.J * _adjacency(model)),
            _pauli_sum(N, 0, strength=0.5),
            n_max=n_max,
            dense_threshold=dense_threshold,
            max_steps=max_steps,
            tol=tol,
        )


__all__ = [
    "DickeIsingModel",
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
