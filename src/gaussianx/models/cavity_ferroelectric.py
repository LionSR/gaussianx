r"""Cavity-enhanced ferroelectric phase transition and phonon–photon–plasmon polaritons.

Implements the microscopic coupled dipolar-phonon, Fabry–Pérot/heterostructure
cavity electromagnetic field, and Drude-metal plasmon model of Ashida, İmamoğlu,
Faist, Jaksch, Cavalleri, and Demler, *Quantum Electrodynamic Control of Matter:
Cavity-Enhanced Ferroelectric Phase Transition*, Phys. Rev. X **10**, 041027
(2020), `arXiv:2003.13695`.

Physical formulation
--------------------
In the Coulomb gauge ($\nabla\cdot\hat{\mathbf{A}} = 0$), a dipolar insulator
slab of thickness $d$ ($|z| < d/2$) sandwiched between semi-infinite Drude
metallic mirrors ($|z| > d/2$, plasma frequency $\omega_p$) is governed by

$$
\hat{H}_{\mathrm{tot}} = \hat{H}_{\mathrm{light}} + \hat{H}_{\mathrm{matter}}
+ \hat{H}_{\mathrm{l\text{-}m}},
$$

with matter Hamiltonian

$$
\hat{H}_{\mathrm{matter}} = \int_{\mathrm{I}} \frac{d^3 r}{v} \left[
    \frac{\hat{\boldsymbol{\pi}}^2}{2M}
    + \frac{1}{2} M r \hat{\boldsymbol{\phi}}^2
    + \frac{1}{2} M c_s^2 (\nabla \hat{\boldsymbol{\phi}})^2
    + U (\hat{\boldsymbol{\phi}} \cdot \hat{\boldsymbol{\phi}})^2
\right],
$$

bare light–matter dipolar coupling $g = \sqrt{(Z^* e)^2 / (\epsilon_0 M v)}$,
and transverse/longitudinal polariton sectors $(\Lambda, P)$ with
$\Lambda \in \{\mathrm{TM}, \mathrm{TE}, \mathrm{L}\}$ and mirror parity
$P = \pm$.

At finite temperature $T = 1/\beta$, the equilibrium state is approximated by a
displaced thermal Gaussian variational state $\hat{\rho}_G(r_{\mathrm{eff}},
P_0)$ minimizing the Bogoliubov–Feynman free energy per unit cell

$$
f_v(r_{\mathrm{eff}}, P_0)
= f_0(r_{\mathrm{eff}})
+ \frac{1}{2} M (r - r_{\mathrm{eff}})\,\sigma^2(r_{\mathrm{eff}})
+ \frac{1}{2} M r P_0^2
+ U_{\mathrm{wick}}(P_0, \sigma^2(r_{\mathrm{eff}})),
$$

where $\tilde{\omega}_0 = \sqrt{r_{\mathrm{eff}}}$ is the renormalized soft
optical-phonon frequency and $P_0 = |\langle\hat{\boldsymbol{\phi}}\rangle|$ is
the uniform in-plane ferroelectric polarization order parameter.

All solvers reuse Layer-0 ``gaussianx.quadrature.QuadratureGrid`` and Layer-3
``gaussianx.solvers`` (``bisect``, ``newton``) and ``gaussianx.minimizers``
(``minimize(..., method="lbfgs")``), and remain pure-JAX PyTrees compatible
with ``jax.jit``, ``jax.vmap``, and ``jax.grad``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import jax
import jax.numpy as jnp
import numpy as np

from .. import minimizers, quadrature, solvers


# ---------------------------------------------------------------------------
# PyTree data structures
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class FerroelectricParams:
    r"""Parameters for the coupled dipolar-phonon + metallic-cavity QED model.

    Dynamic numerical leaves are JAX scalars/arrays so callers can differentiate
    through observables with ``jax.grad`` or batch sweeps with ``jax.vmap``.
    Discrete quadrature sizes and modeling conventions are static metadata.

    Attributes
    ----------
    r : Array
        Bare soft-mode tuning parameter ($r = \Omega^2$ in the quadratic theory;
        negative in the incipient/ferroelectric regime).
    g : Array
        Dipolar light–matter coupling strength $g = \sqrt{(Z^* e)^2/(\epsilon_0 M v)}$.
    omega_p : Array
        Drude plasma frequency $\omega_p$ of the metallic cavity mirrors.
    U : Array
        Quartic phonon anharmonicity strength $U \ge 0$.
    c : Array
        Vacuum speed of light $c$ (default ``1.0``).
    c_s : Array
        Bare optical-phonon dispersion velocity $c_s$ in
        $\omega_0(\mathbf{k})^2 = r + c_s^2 \mathbf{k}^2$ (``0.0`` in flat-band
        `2003.13695`; positive in dispersive $\mathrm{SrTiO}_3$).
    mass : Array
        Effective ionic reduced mass $M$ (default ``1.0``).
    hbar : Array
        Reduced Planck constant $\hbar$ (default ``1.0``).
    eps_inf : Array
        High-frequency background dielectric permittivity $\epsilon_\infty$
        (default ``1.0``).
    lambda_c : Array
        UV momentum cutoff $\Lambda_c$ (default ``100.0``).
    unit_cell_volume : Array
        Unit-cell volume $v = V / N$ used to convert per-volume sums to per-cell
        free energies.
    n_q : int
        Number of radial Gauss–Legendre nodes for in-plane cavity momentum $q$.
    n_k_bulk : int
        Number of radial Gauss–Legendre nodes for 3D bulk momentum $k$.
    norm_mode : str
        Cavity transverse mode-weight normalization: ``"drude"`` (dispersive
        Drude metal energy weight $1 + \omega_p^2/\omega^2$) or ``"l2"``
        (bare $L^2$ norm $\int_{-\infty}^\infty |\mathbf{u}^\perp|^2 dz = 1$).
    wick_mode : str
        Quartic Wick decoupling: ``"spherical"`` ($U(P_0^2 + \sigma^2)^2$, as in
        `2003.13695` Sec. IV) or ``"uniaxial"`` ($U(P_0^4 + 6 P_0^2 \sigma^2 +
        3\sigma^4)$, supporting distinct finite-$\tilde{\omega}_0$ PE/FE branches).
    weight_mode : str
        Phonon fluctuation weight: ``"hf"`` (exact Hellmann–Feynman
        $\sigma^2 = (2/M)\partial f_0/\partial r_{\mathrm{eff}}$) or
        ``"ashida_zeta"`` (Appendix G Eq. (G4) $\zeta(\omega) = g^4 / [g^4 +
        (\Omega^2 - \omega^2)^2]$).
    include_longitudinal : bool
        Whether to include the nondispersive longitudinal optical branch
        $\Omega^\parallel = \sqrt{r_{\mathrm{eff}} + g^2 / \epsilon_\infty}$ in
        thermodynamic sums.
    """

    r: jax.Array
    g: jax.Array
    omega_p: jax.Array
    U: jax.Array
    c: jax.Array
    c_s: jax.Array
    mass: jax.Array
    hbar: jax.Array
    eps_inf: jax.Array
    lambda_c: jax.Array
    unit_cell_volume: jax.Array
    n_q: int = field(default=28, metadata={"static": True})
    n_k_bulk: int = field(default=160, metadata={"static": True})
    n_kz_max: int = field(default=512, metadata={"static": True})
    norm_mode: str = field(default="drude", metadata={"static": True})
    wick_mode: str = field(default="spherical", metadata={"static": True})
    weight_mode: str = field(default="hf", metadata={"static": True})
    include_longitudinal: bool = field(default=True, metadata={"static": True})


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class PolaritonDispersion:
    r"""Transverse and longitudinal phonon–polariton branches on a momentum grid.

    Attributes
    ----------
    momenta : Array
        1D wavevector grid ($k = |\mathbf{k}|$ in bulk or in-plane $q$ in a cavity).
    lower : Array
        Lower phonon–polariton branch(es) $\omega_-(\mathbf{k})$ or
        $\mathrm{RTM}_n / \mathrm{RTE}_n(q)$.
    upper : Array
        Upper phonon–polariton branch(es) $\omega_+(\mathbf{k})$ or upper cavity
        waveguide/surface polariton branches.
    longitudinal : Array
        Longitudinal optical phonon branch $\Omega^\parallel(\mathbf{k})$.
    """

    momenta: jax.Array
    lower: jax.Array
    upper: jax.Array
    longitudinal: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class CavityBandStructure:
    r"""Complete heterostructure cavity polariton spectrum across all $(\Lambda, P)$ sectors.

    Follows the band labeling of `arXiv:2003.13695` Fig. 6 and Table I:

    - Even TM ($P=+$): ``rtm_even`` ($\mathrm{RTM}_{0,2,4,\dots}$), ``ss``
      ($\mathrm{SS}=\mathrm{TM}_0$), ``tm2`` ($\mathrm{TM}_2$).
    - Odd TM ($P=-$): ``as1`` ($\mathrm{AS}_1$), ``rtm_odd``
      ($\mathrm{RTM}_{1,3,5,\dots}$), ``as2`` ($\mathrm{AS}_2$), ``tm1`` ($\mathrm{TM}_1$).
    - Even TE ($P=+$): ``rte_even`` ($\mathrm{RTE}_{0,2,4,\dots}$), ``te0`` ($\mathrm{TE}_0$).
    - Odd TE ($P=-$): ``rte_odd`` ($\mathrm{RTE}_{1,3,5,\dots}$), ``te1`` ($\mathrm{TE}_1$).
    - Longitudinal ($P=\pm$): ``longitudinal`` ($\mathrm{L}_\pm$).
    """

    q: jax.Array
    rtm_even: jax.Array
    rtm_odd: jax.Array
    rte_even: jax.Array
    rte_odd: jax.Array
    as1: jax.Array
    ss: jax.Array
    as2: jax.Array
    tm1: jax.Array
    tm2: jax.Array
    te0: jax.Array
    te1: jax.Array
    longitudinal: jax.Array
    bulk_lower: jax.Array
    bulk_upper: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class CavityFerroelectricState:
    r"""Self-consistent Gaussian variational equilibrium state.

    Attributes
    ----------
    omega_eff : Array
        Renormalized soft-mode frequency $\tilde{\omega}_0 = \sqrt{r_{\mathrm{eff}}}$.
    r_eff : Array
        Renormalized quadratic mass parameter $r_{\mathrm{eff}} = \tilde{\omega}_0^2$.
    P0 : Array
        Spontaneous uniform in-plane polarization order parameter
        $P_0 = |\langle\hat{\boldsymbol{\phi}}\rangle| \ge 0$.
    free_energy : Array
        Optimal variational free energy per unit cell $f_v(r_{\mathrm{eff}}^*, P_0^*)$.
    fluctuation : Array
        Thermal and zero-point phonon fluctuation variance $\sigma^2 = \langle\delta\hat{\boldsymbol{\phi}}^2\rangle$.
    free_energy_pe : Array
        Variational free energy of the paraelectric ($P_0 = 0$) stationary branch.
    free_energy_fe : Array
        Variational free energy of the ferroelectric ($P_0 > 0$) stationary branch
        (``jnp.inf`` when no broken-symmetry stationary point exists).
    is_ferroelectric : Array
        Boolean indicator that the global thermodynamic minimum is ferroelectric.
    residual : Array
        Stationarity residual $\max(|\partial f_v/\partial r_{\mathrm{eff}}|,
        |\partial f_v/\partial P_0|)$ at the selected optimum.
    """

    omega_eff: jax.Array
    r_eff: jax.Array
    P0: jax.Array
    free_energy: jax.Array
    fluctuation: jax.Array
    free_energy_pe: jax.Array
    free_energy_fe: jax.Array
    is_ferroelectric: jax.Array
    residual: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class FerroelectricPhasePoint:
    r"""Critical phase-boundary point $(T_c, r_c)$ at given cavity geometry.

    Attributes
    ----------
    T_c : Array
        Critical temperature $T_c$.
    r_c : Array
        Critical bare tuning parameter $r_c$.
    L_cavity : Array
        Insulator slab thickness $d$ (``jnp.inf`` for 3D bulk).
    g : Array
        Light–matter coupling $g$.
    omega_p : Array
        Metallic mirror plasma frequency $\omega_p$.
    order : int
        Transition order (``2`` for continuous second-order, ``1`` for first-order).
    state : CavityFerroelectricState
        Equilibrium variational state evaluated at the phase point.
    """

    T_c: jax.Array
    r_c: jax.Array
    L_cavity: jax.Array
    g: jax.Array
    omega_p: jax.Array
    state: CavityFerroelectricState
    order: int = field(default=2, metadata={"static": True})


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class CavityLossResult:
    r"""Complex eigenfrequency and Drude self-energy shift of the lossy $\mathrm{RTM}_0$ mode.

    Attributes
    ----------
    omega : Array
        Complex eigenfrequency $\omega(\gamma) = \mathrm{Re}\,\omega + i\,\mathrm{Im}\,\omega$
        with $\mathrm{Im}\,\omega \le 0$.
    omega_lossless : Array
        Real lossless ($\gamma = 0$) reference frequency $\omega(0)$.
    self_energy : Array
        Complex cavity-loss shift $\Sigma(\gamma) = \omega(\gamma) - \omega(0)$.
    residual : Array
        Max-norm residual of the complex Drude eigenvalue equation Eq. (D1).
    """

    omega: jax.Array
    omega_lossless: jax.Array
    self_energy: jax.Array
    residual: jax.Array


# ---------------------------------------------------------------------------
# Parameter presets
# ---------------------------------------------------------------------------


def ashida_default_params(
    *,
    r: float = 1.0,
    g: float = 3.5,
    omega_p: float = 5.0,
    U: float = 1.0,
    c: float = 1.0,
    c_s: float = 0.0,
    mass: float = 1.0,
    hbar: float = 1.0,
    eps_inf: float = 1.0,
    lambda_c: float = 100.0,
    unit_cell_volume: float | None = None,
    n_q: int = 28,
    n_k_bulk: int = 160,
    n_kz_max: int = 512,
    norm_mode: str = "drude",
    wick_mode: str = "spherical",
    weight_mode: str = "hf",
    include_longitudinal: bool = True,
) -> FerroelectricParams:
    r"""Construct the dimensionless `arXiv:2003.13695` benchmark parameters.

    Defaults match Figs. 3, 4, 6–10 of Ashida et al. (PRX **10**, 041027, 2020):
    $c = \hbar = \beta = M = 1$, $g = 3.5$, $\omega_p = 5$, $U = 1$, and UV
    momentum cutoff $\Lambda_c = 10^2$ (with Debye unit-cell volume
    $v = 6\pi^2 / \Lambda_c^3$ when ``unit_cell_volume`` is omitted).
    """
    v_cell = (
        float(unit_cell_volume)
        if unit_cell_volume is not None
        else 6.0 * (math.pi**2) / (float(lambda_c) ** 3)
    )
    return FerroelectricParams(
        r=jnp.asarray(r, dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32),
        g=jnp.asarray(g, dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32),
        omega_p=jnp.asarray(omega_p, dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32),
        U=jnp.asarray(U, dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32),
        c=jnp.asarray(c, dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32),
        c_s=jnp.asarray(c_s, dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32),
        mass=jnp.asarray(mass, dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32),
        hbar=jnp.asarray(hbar, dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32),
        eps_inf=jnp.asarray(eps_inf, dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32),
        lambda_c=jnp.asarray(lambda_c, dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32),
        unit_cell_volume=jnp.asarray(
            v_cell, dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
        ),
        n_q=int(n_q),
        n_k_bulk=int(n_k_bulk),
        n_kz_max=int(n_kz_max),
        norm_mode=str(norm_mode),
        wick_mode=str(wick_mode),
        weight_mode=str(weight_mode),
        include_longitudinal=bool(include_longitudinal),
    )


def srtio3_default_params(
    *,
    r: float = -4.5,
    g: float = 3.5,
    omega_p: float = 5.0,
    U: float = 1.5,
    c: float = 1.0,
    c_s: float = 0.05,
    mass: float = 1.0,
    hbar: float = 1.0,
    eps_inf: float = 1.0,
    lambda_c: float = 100.0,
    unit_cell_volume: float | None = None,
    n_q: int = 24,
    n_k_bulk: int = 128,
    n_kz_max: int = 512,
    norm_mode: str = "drude",
    wick_mode: str = "spherical",
    weight_mode: str = "hf",
    include_longitudinal: bool = True,
) -> FerroelectricParams:
    r"""Construct calibrated $\mathrm{SrTiO}_3$ quantum paraelectric parameters.

    Follows `arXiv:2003.13695` Sec. IV.B (dimensionless units $c = \hbar = M = 1$
    anchored at $T_{\mathrm{ref}} = 60\,\mathrm{K}$, where the $\mathrm{SrTiO}_3$
    anharmonicity $U/M^2 \simeq 2.2\times 10^3\,\mathrm{THz}^2\,\text{\AA}^{-2}\,\mathrm{kg}^{-1}$
    maps to $U \simeq 1.5$ and cavity thickness $d = 1$ corresponds to tens of
    micrometers), supplemented with a physical optical-phonon dispersion velocity
    $c_s > 0$ so that the 3D fluctuation integral $\sigma^2(r_{\mathrm{eff}}\to 0^+)$
    converges and both bulk and cavity critical temperatures $T_c(d)$ are
    strictly finite.
    """
    return ashida_default_params(
        r=r,
        g=g,
        omega_p=omega_p,
        U=U,
        c=c,
        c_s=c_s,
        mass=mass,
        hbar=hbar,
        eps_inf=eps_inf,
        lambda_c=lambda_c,
        unit_cell_volume=unit_cell_volume,
        n_q=n_q,
        n_k_bulk=n_k_bulk,
        n_kz_max=n_kz_max,
        norm_mode=norm_mode,
        wick_mode=wick_mode,
        weight_mode=weight_mode,
        include_longitudinal=include_longitudinal,
    )


# ---------------------------------------------------------------------------
# Bulk phonon–polariton dispersions (Sec. III.A, Eqs. (15) & (17), Fig. 4)
# ---------------------------------------------------------------------------


def _bulk_branches(k, r_eff, g, c, c_s, eps_inf):
    """Return ``(omega_lower, omega_upper, omega_longitudinal)`` for wavevector norm ``k``."""
    om2 = jnp.maximum(r_eff, 0.0) + (c_s * k) ** 2
    wk2 = (c * k) ** 2 / eps_inf
    g2 = (g**2) / eps_inf
    s = wk2 + om2 + g2
    # Write discriminant as (wk2 - om2 - g2)^2 + 4 * wk2 * g2 >= 0 to eliminate
    # catastrophic cancellation at g -> 0 and avoid sqrt(0) gradient singularities!
    diff = wk2 - om2 - g2
    disc2 = diff * diff + 4.0 * wk2 * g2
    disc = jnp.sqrt(jnp.maximum(disc2, 0.0))
    w_up2 = 0.5 * (s + disc)
    # Numerically stable lower root via Vieta's identity w_lo^2 * w_up^2 = wk2 * om2
    w_lo2 = jnp.where(w_up2 > 0.0, (wk2 * om2) / jnp.maximum(w_up2, 1e-30), 0.0)
    w_lo = jnp.sqrt(jnp.maximum(w_lo2, 0.0))
    w_up = jnp.sqrt(jnp.maximum(w_up2, 0.0))
    w_L = jnp.sqrt(jnp.maximum(om2 + g2, 0.0))
    return w_lo, w_up, w_L


def bulk_polariton_dispersion(
    params: FerroelectricParams,
    k: jax.Array,
    omega_eff: jax.Array | float | None = None,
) -> PolaritonDispersion:
    r"""Compute exact 3D bulk phonon–polariton dispersions (`2003.13695` Eqs. (15), (17)).

    For wavevector norm $k = |\mathbf{k}|$, bare optical frequency
    $\omega_0(k) = \sqrt{\omega_{\mathrm{eff}}^2 + c_s^2 k^2}$, and light–matter
    coupling $g$, returns the lower and upper transverse polariton branches

    $$
    \omega_{\mathbf{k}\pm} = \sqrt{\frac{\omega_{\mathbf{k}}^2 + \omega_0^2 + g^2
    \pm \sqrt{(\omega_{\mathbf{k}}^2 - \omega_0^2 - g^2)^2 + 4\omega_{\mathbf{k}}^2 g^2}}{2}}
    $$

    and the longitudinal optical branch $\Omega^\parallel(k) = \sqrt{\omega_0^2 + g^2}$
    (rescaled by $\epsilon_\infty$ when $\epsilon_\infty \ne 1$). In the decoupled
    limit $g \to 0$, ``lower`` and ``upper`` recover $\min(ck, \omega_0(k))$ and
    $\max(ck, \omega_0(k))$ to machine precision.
    """
    k_arr = jnp.asarray(k)
    r_eff = params.r if omega_eff is None else jnp.asarray(omega_eff) ** 2
    w_lo, w_up, w_L = _bulk_branches(k_arr, r_eff, params.g, params.c, params.c_s, params.eps_inf)
    return PolaritonDispersion(
        momenta=k_arr,
        lower=w_lo,
        upper=w_up,
        longitudinal=w_L,
    )


# ---------------------------------------------------------------------------
# Cavity heterostructure eigenvalue equations (Sec. III.B, App. C, Fig. 6)
# ---------------------------------------------------------------------------


def cavity_dispersion_residual(
    omega: jax.Array,
    q: jax.Array,
    L_cavity: jax.Array,
    omega_eff: jax.Array,
    g: jax.Array,
    omega_p: jax.Array,
    *,
    c: jax.Array | float = 1.0,
    eps_inf: jax.Array | float = 1.0,
    pol: str = "TM",
    parity: int = 1,
) -> jax.Array:
    r"""Smooth, pole-free cavity transcendental dispersion residual across $\kappa^2 = 0$.

    Evaluates the exact Maxwell boundary matching equation at $z = \pm d/2$ for
    insulator permittivity $\xi(\omega) = \epsilon_\infty + g^2 / (\omega_{\mathrm{eff}}^2 - \omega^2)$
    and Drude metallic permittivity $\epsilon_p(\omega) = 1 - \omega_p^2 / \omega^2$:

    - ``pol="TM", parity=+1``: $\epsilon_p \cos(\kappa d/2) + \xi \nu\,\mathrm{sinc}(\kappa d/2) = 0$
    - ``pol="TM", parity=-1``: $\epsilon_p \kappa^2\,\mathrm{sinc}(\kappa d/2) - \xi \nu \cos(\kappa d/2) = 0$
    - ``pol="TE", parity=+1``: $\kappa^2\,\mathrm{sinc}(\kappa d/2) - \nu \cos(\kappa d/2) = 0$
    - ``pol="TE", parity=-1``: $\cos(\kappa d/2) + \nu\,\mathrm{sinc}(\kappa d/2) = 0$

    where $\kappa^2 = (\omega/c)^2 \xi(\omega) - q^2$ and
    $\nu = \sqrt{q^2 - (\omega/c)^2 \epsilon_p(\omega)} > 0$. For imaginary
    $\kappa = i\tilde{\kappa}$ ($\kappa^2 < 0$), hyperbolic terms are rescaled by
    $e^{-\tilde{\kappa} d / 2}$ to avoid overflow at large in-plane momentum $q$.

    Note on TE boundary conditions: exact continuity of $u_y$ and $\partial_z u_y$
    at $z = \pm d/2$ yields $\kappa \tan(\kappa d/2) = \nu$ ($P=+$) and
    $\kappa \cot(\kappa d/2) = -\nu$ ($P=-$), correcting the inverted $\kappa/\nu$
    ratio and sign misprint in `2003.13695` Appendix C Eqs. (C32)–(C35) and
    restoring exact $q = 0$ TM–TE degeneracy ($\mathrm{RTE}_0(0) = \mathrm{RTM}_0(0)$,
    $\mathrm{TE}_0(0) = \mathrm{SS}(0)$).
    """
    r_eff = omega_eff * omega_eff
    ep = 1.0 - (omega_p / omega) ** 2
    xi = eps_inf + (g * g) / (r_eff - omega * omega)
    k2 = (omega / c) ** 2 * xi - q * q
    nu = jnp.sqrt(jnp.maximum(q * q - (omega / c) ** 2 * ep, 1e-30))

    pos = k2 >= 0.0
    k_abs = jnp.sqrt(jnp.maximum(jnp.abs(k2), 1e-30))
    th = 0.5 * k_abs * L_cavity
    small_k = jnp.abs(k2) < 1e-14

    # Rescaled cos(k d/2) and sin(k d/2)/k (multiplied by exp(-th) when k2 < 0)
    ck = jnp.where(pos, jnp.cos(th), 0.5 * (1.0 + jnp.exp(-2.0 * th)))
    sk = jnp.where(
        small_k,
        0.5 * L_cavity,
        jnp.where(pos, jnp.sin(th) / k_abs, 0.5 * (1.0 - jnp.exp(-2.0 * th)) / k_abs),
    )

    if pol == "TM":
        if parity == 1:
            return ep * ck + xi * nu * sk
        return ep * k2 * sk - xi * nu * ck
    if pol == "TE":
        if parity == 1:
            return k2 * sk - nu * ck
        return ck + nu * sk
    raise ValueError(f"Unknown polarization {pol!r}; expected 'TM' or 'TE'.")


def _solve_rtm0_scalar(q, d, r_eff, g, wp, c, c_s, eps_inf):
    """Pure-JAX exact RTM_0(q) root via ``gaussianx.solvers.bisect`` (real & surface regimes)."""
    omega_eff = jnp.sqrt(jnp.maximum(r_eff, 1e-18))

    def res(w):
        return cavity_dispersion_residual(
            w, q, d, omega_eff, g, wp, c=c, eps_inf=eps_inf, pol="TM", parity=1
        )

    w_hi = _bulk_branches(jnp.sqrt(q * q + (jnp.pi / d) ** 2), r_eff, g, c, c_s, eps_inf)[0]
    w_lo = 1e-6 * w_hi
    w_root, _, _ = solvers.bisect(res, w_lo, w_hi, xtol=0.0, max_steps=100)
    return w_root


def _solve_as1_scalar(q, d, r_eff, g, wp, c, c_s, eps_inf):
    """Pure-JAX exact AS_1(q) surface-mode root below omega_-(q) via ``solvers.bisect``."""
    omega_eff = jnp.sqrt(jnp.maximum(r_eff, 1e-18))

    def res(w):
        return cavity_dispersion_residual(
            w, q, d, omega_eff, g, wp, c=c, eps_inf=eps_inf, pol="TM", parity=-1
        )

    w_q = _bulk_branches(jnp.maximum(q, 1e-12), r_eff, g, c, c_s, eps_inf)[0]
    w_lo = 1e-7 * w_q
    w_hi = w_q * (1.0 - 1e-11)
    w_root, _, _ = solvers.bisect(res, w_lo, w_hi, xtol=0.0, max_steps=100)
    return jnp.where(q > 1e-10, w_root, 0.0)


def _solve_resonant_theta_scalar(q, m, d, r_eff, g, wp, c, c_s, eps_inf, pol: str, parity: int):
    r"""Solve exact real-$\kappa$ resonant branch $\mathrm{RTM}_n$ or $\mathrm{RTE}_n$ via ``solvers.bisect`` in $\theta = \kappa d / 2$."""
    lo = m * jnp.pi + (1e-8 if parity == 1 else 0.5 * jnp.pi + 1e-8)
    hi = m * jnp.pi + (0.5 * jnp.pi - 1e-8 if parity == 1 else jnp.pi - 1e-8)

    def res_th(th):
        k = 2.0 * th / d
        kt = jnp.sqrt(q * q + k * k)
        w = jnp.maximum(_bulk_branches(kt, r_eff, g, c, c_s, eps_inf)[0], 1e-14)
        om2 = r_eff + (c_s * kt) ** 2
        ep = 1.0 - (wp / w) ** 2
        xi = eps_inf + (g * g) / jnp.maximum(om2 - w * w, 1e-24)
        nu = jnp.sqrt(jnp.maximum(q * q - (w / c) ** 2 * ep, 1e-30))
        if pol == "TM" and parity == 1:
            return ep * k * jnp.cos(th) + xi * nu * jnp.sin(th)
        if pol == "TM" and parity == -1:
            return ep * k * jnp.sin(th) - xi * nu * jnp.cos(th)
        if pol == "TE" and parity == 1:
            return k * jnp.sin(th) - nu * jnp.cos(th)
        return k * jnp.cos(th) + nu * jnp.sin(th)

    th_root, _, _ = solvers.bisect(res_th, lo, hi, xtol=0.0, max_steps=100)
    k_root = 2.0 * th_root / d
    return _bulk_branches(jnp.sqrt(q * q + k_root * k_root), r_eff, g, c, c_s, eps_inf)[0]


def _solve_ss_scalar(q, d, r_eff, g, wp, c, c_s, eps_inf):
    """Pure-JAX exact symmetric surface polariton SS (= TM_0) in (Omega^||, min(wp, w_+(pi/d)))."""
    omega_eff = jnp.sqrt(jnp.maximum(r_eff, 1e-18))
    w_L = jnp.sqrt(r_eff + (g * g) / eps_inf)
    w_pi = _bulk_branches(jnp.sqrt(q * q + (jnp.pi / d) ** 2), r_eff, g, c, c_s, eps_inf)[1]
    w_hi = jnp.minimum(wp * (1.0 - 1e-9), w_pi * (1.0 - 1e-9))
    w_lo = w_L * (1.0 + 1e-9)

    def res(w):
        return cavity_dispersion_residual(
            w, q, d, omega_eff, g, wp, c=c, eps_inf=eps_inf, pol="TM", parity=1
        )

    w_root, _, _ = solvers.bisect(res, w_lo, w_hi, xtol=0.0, max_steps=100)
    return w_root


def _solve_as2_scalar(q, d, r_eff, g, wp, c, c_s, eps_inf):
    """Pure-JAX exact antisymmetric surface polariton AS_2 in (Omega^||, min(wp, w_+(q)))."""
    omega_eff = jnp.sqrt(jnp.maximum(r_eff, 1e-18))
    w_L = jnp.sqrt(r_eff + (g * g) / eps_inf)
    w_up_q = _bulk_branches(jnp.maximum(q, 1e-12), r_eff, g, c, c_s, eps_inf)[1]
    w_hi = jnp.minimum(wp * (1.0 - 1e-9), w_up_q * (1.0 - 1e-9))
    w_lo = w_L * (1.0 + 1e-9)

    def res(w):
        return cavity_dispersion_residual(
            w, q, d, omega_eff, g, wp, c=c, eps_inf=eps_inf, pol="TM", parity=-1
        )

    w_root, _, _ = solvers.bisect(res, w_lo, w_hi, xtol=0.0, max_steps=100)
    return jnp.where(q > 1e-9, w_root, w_L)


def _solve_upper_te_scalar(q, d, r_eff, g, wp, c, c_s, eps_inf, parity: int):
    """Pure-JAX exact upper TE_0 (parity=+1) or TE_1 (parity=-1) mode."""
    w_metal = jnp.sqrt(wp * wp + (c * q) ** 2)
    xi_m = eps_inf + (g * g) / jnp.maximum(r_eff - w_metal * w_metal, -1e30)
    k_max = jnp.sqrt(jnp.maximum((w_metal / c) ** 2 * xi_m - q * q, 1e-24))
    th_max = 0.5 * k_max * d
    lo = 1e-8 if parity == 1 else 0.5 * jnp.pi + 1e-8
    hi = jnp.minimum(0.5 * jnp.pi - 1e-8 if parity == 1 else jnp.pi - 1e-8, th_max - 1e-8)

    def res_th(th):
        k = 2.0 * th / d
        w = _bulk_branches(jnp.sqrt(q * q + k * k), r_eff, g, c, c_s, eps_inf)[1]
        ep = 1.0 - (wp / w) ** 2
        nu = jnp.sqrt(jnp.maximum(q * q - (w / c) ** 2 * ep, 1e-30))
        if parity == 1:
            return k * jnp.sin(th) - nu * jnp.cos(th)
        return k * jnp.cos(th) + nu * jnp.sin(th)

    th_root, _, _ = solvers.bisect(res_th, lo, jnp.maximum(hi, lo + 1e-9), xtol=0.0, max_steps=100)
    k_root = 2.0 * th_root / d
    w_root = _bulk_branches(jnp.sqrt(q * q + k_root * k_root), r_eff, g, c, c_s, eps_inf)[1]
    return jnp.where(hi > lo, w_root, jnp.nan)


def _solve_upper_tm_guided_scalar(q, d, r_eff, g, wp, c, c_s, eps_inf, parity: int):
    """Pure-JAX exact upper TM_2 (parity=+1) or TM_1 (parity=-1) plasmon-polariton mode."""
    omega_eff = jnp.sqrt(jnp.maximum(r_eff, 1e-18))
    w_up_q = _bulk_branches(q, r_eff, g, c, c_s, eps_inf)[1]
    w_metal = jnp.sqrt(wp * wp + (c * q) ** 2)

    def res(w):
        return cavity_dispersion_residual(
            w, q, d, omega_eff, g, wp, c=c, eps_inf=eps_inf, pol="TM", parity=parity
        )

    if parity == 1:
        # TM_2 sits in (max(wp, w_+(q)), w_metal) where ep > 0 and nu -> 0+ at w_metal!
        w_lo = jnp.maximum(wp, w_up_q) * (1.0 + 1e-9)
        w_hi = w_metal * (1.0 - 1e-9)
        # Scan a small dense grid to bracket cleanly across any cos/sin zeros
        ws = jnp.linspace(w_lo, w_hi, 64)
        fs = jax.vmap(res)(ws)
        signs = fs[:-1] * fs[1:] < 0.0
        idx = jnp.argmax(signs)
        has_root = jnp.any(signs)
        w_root, _, _ = solvers.bisect(res, ws[idx], ws[idx + 1], xtol=1e-13, max_steps=100)
        return jnp.where(has_root, w_root, jnp.where(q < 1e-6, wp, jnp.nan))

    # TM_1 (parity=-1): lies in (max(w_+(q), w_L), w_metal)
    w_lo = jnp.maximum(w_up_q, jnp.sqrt(r_eff + (g * g) / eps_inf)) * (1.0 + 1e-8)
    w_hi = w_metal * (1.0 - 1e-9)
    ws = jnp.linspace(w_lo, w_hi, 64)
    fs = jax.vmap(res)(ws)
    signs = fs[:-1] * fs[1:] < 0.0
    idx = jnp.argmax(signs)
    has_root = jnp.any(signs)
    w_root, _, _ = solvers.bisect(res, ws[idx], ws[idx + 1], xtol=1e-13, max_steps=100)
    return jnp.where(has_root, w_root, jnp.nan)


def cavity_polariton_dispersion(
    params: FerroelectricParams,
    k_par: jax.Array,
    n_z: jax.Array | int,
    omega_eff: jax.Array | float | None = None,
    *,
    L_cavity: jax.Array | float = 1.0,
    pol: str = "TM",
    parity: int | None = None,
) -> PolaritonDispersion:
    r"""Compute exact heterostructure cavity polariton branches for in-plane momenta ``k_par``.

    Parameters
    ----------
    params : FerroelectricParams
        Model parameters.
    k_par : Array
        1D array of in-plane wavevector magnitudes $q = |\mathbf{q}|$.
    n_z : int or Array
        Non-negative transverse branch index (or 1D array of indices) following
        the `2003.13695` resonant labeling: ``n_z = 0, 2, 4, ...`` are even-parity
        ($P = +$) modes ($\mathrm{RTM}_{2m}$ / $\mathrm{RTE}_{2m}$) and
        ``n_z = 1, 3, 5, ...`` are odd-parity ($P = -$) modes ($\mathrm{RTM}_{2m+1}$
        / $\mathrm{RTE}_{2m+1}$).
    omega_eff : float or Array, optional
        Effective soft-mode frequency $\tilde{\omega}_0$ (defaults to $\sqrt{r}$).
    L_cavity : float or Array, optional
        Insulator slab thickness $d$ (default ``1.0``).
    pol : {'TM', 'TE'}, optional
        Transverse polarization sector (default ``"TM"``).
    parity : {1, -1, None}, optional
        Explicit parity override; if ``None``, inferred from ``n_z % 2``.

    Returns
    -------
    PolaritonDispersion
        Lower resonant polariton branch(es), corresponding upper branch(es)
        (``SS``/``TM_1`` for TM, ``TE_0``/``TE_1`` for TE), and longitudinal
        optical frequency $\Omega^\parallel$.
    """
    q_arr = jnp.atleast_1d(jnp.asarray(k_par))
    d = jnp.asarray(L_cavity)
    r_eff = params.r if omega_eff is None else jnp.asarray(omega_eff) ** 2
    scalar_n = np.ndim(n_z) == 0
    ns = [int(n_z)] if scalar_n else [int(v) for v in np.asarray(n_z).ravel()]

    lowers = []
    uppers = []
    for n_val in ns:
        par = (1 if (n_val % 2 == 0) else -1) if parity is None else int(parity)
        m_val = n_val // 2
        if pol == "TM" and par == 1 and m_val == 0:
            lo = jax.vmap(
                lambda q: _solve_rtm0_scalar(
                    q, d, r_eff, params.g, params.omega_p, params.c, params.c_s, params.eps_inf
                )
            )(q_arr)
            up = jax.vmap(
                lambda q: _solve_ss_scalar(
                    q, d, r_eff, params.g, params.omega_p, params.c, params.c_s, params.eps_inf
                )
            )(q_arr)
        else:
            lo = jax.vmap(
                lambda q, m=m_val, p=par: _solve_resonant_theta_scalar(
                    q, m, d, r_eff, params.g, params.omega_p, params.c, params.c_s, params.eps_inf, pol, p
                )
            )(q_arr)
            if pol == "TM":
                up = jax.vmap(
                    lambda q, p=par: _solve_upper_tm_guided_scalar(
                        q, d, r_eff, params.g, params.omega_p, params.c, params.c_s, params.eps_inf, p
                    )
                )(q_arr)
            else:
                up = jax.vmap(
                    lambda q, p=par: _solve_upper_te_scalar(
                        q, d, r_eff, params.g, params.omega_p, params.c, params.c_s, params.eps_inf, p
                    )
                )(q_arr)
        lowers.append(lo)
        uppers.append(up)

    lower_out = lowers[0] if scalar_n else jnp.stack(lowers, axis=0)
    upper_out = uppers[0] if scalar_n else jnp.stack(uppers, axis=0)
    w_L = jnp.full_like(q_arr, jnp.sqrt(jnp.maximum(r_eff + (params.g**2) / params.eps_inf, 0.0)))
    return PolaritonDispersion(momenta=q_arr, lower=lower_out, upper=upper_out, longitudinal=w_L)


def cavity_band_structure(
    params: FerroelectricParams,
    q_grid: jax.Array,
    *,
    L_cavity: jax.Array | float = 1.0,
    omega_eff: jax.Array | float | None = None,
    n_res_per_parity: int = 3,
) -> CavityBandStructure:
    r"""Compute all elementary cavity polariton bands of `arXiv:2003.13695` Fig. 6.

    Solves every TM, TE, surface, and longitudinal sector on ``q_grid`` via
    vectorized ``gaussianx.solvers.bisect`` calls.
    """
    q_arr = jnp.asarray(q_grid)
    d = jnp.asarray(L_cavity)
    r_eff = params.r if omega_eff is None else jnp.asarray(omega_eff) ** 2

    rtm_even_list = [
        jax.vmap(
            lambda q: _solve_rtm0_scalar(
                q, d, r_eff, params.g, params.omega_p, params.c, params.c_s, params.eps_inf
            )
        )(q_arr)
    ]
    for m in range(1, n_res_per_parity):
        rtm_even_list.append(
            jax.vmap(
                lambda q, m_v=m: _solve_resonant_theta_scalar(
                    q, m_v, d, r_eff, params.g, params.omega_p, params.c, params.c_s, params.eps_inf, "TM", 1
                )
            )(q_arr)
        )

    rtm_odd_list = [
        jax.vmap(
            lambda q, m_v=m: _solve_resonant_theta_scalar(
                q, m_v, d, r_eff, params.g, params.omega_p, params.c, params.c_s, params.eps_inf, "TM", -1
            )
        )(q_arr)
        for m in range(n_res_per_parity)
    ]
    rte_even_list = [
        jax.vmap(
            lambda q, m_v=m: _solve_resonant_theta_scalar(
                q, m_v, d, r_eff, params.g, params.omega_p, params.c, params.c_s, params.eps_inf, "TE", 1
            )
        )(q_arr)
        for m in range(n_res_per_parity)
    ]
    rte_odd_list = [
        jax.vmap(
            lambda q, m_v=m: _solve_resonant_theta_scalar(
                q, m_v, d, r_eff, params.g, params.omega_p, params.c, params.c_s, params.eps_inf, "TE", -1
            )
        )(q_arr)
        for m in range(n_res_per_parity)
    ]

    as1 = jax.vmap(
        lambda q: _solve_as1_scalar(
            q, d, r_eff, params.g, params.omega_p, params.c, params.c_s, params.eps_inf
        )
    )(q_arr)
    ss = jax.vmap(
        lambda q: _solve_ss_scalar(
            q, d, r_eff, params.g, params.omega_p, params.c, params.c_s, params.eps_inf
        )
    )(q_arr)
    as2 = jax.vmap(
        lambda q: _solve_as2_scalar(
            q, d, r_eff, params.g, params.omega_p, params.c, params.c_s, params.eps_inf
        )
    )(q_arr)
    tm1 = jax.vmap(
        lambda q: _solve_upper_tm_guided_scalar(
            q, d, r_eff, params.g, params.omega_p, params.c, params.c_s, params.eps_inf, -1
        )
    )(q_arr)
    tm2 = jax.vmap(
        lambda q: _solve_upper_tm_guided_scalar(
            q, d, r_eff, params.g, params.omega_p, params.c, params.c_s, params.eps_inf, 1
        )
    )(q_arr)
    te0 = jax.vmap(
        lambda q: _solve_upper_te_scalar(
            q, d, r_eff, params.g, params.omega_p, params.c, params.c_s, params.eps_inf, 1
        )
    )(q_arr)
    te1 = jax.vmap(
        lambda q: _solve_upper_te_scalar(
            q, d, r_eff, params.g, params.omega_p, params.c, params.c_s, params.eps_inf, -1
        )
    )(q_arr)

    bulk_lo, bulk_up, bulk_L = _bulk_branches(q_arr, r_eff, params.g, params.c, params.c_s, params.eps_inf)
    return CavityBandStructure(
        q=q_arr,
        rtm_even=jnp.stack(rtm_even_list, axis=0),
        rtm_odd=jnp.stack(rtm_odd_list, axis=0),
        rte_even=jnp.stack(rte_even_list, axis=0),
        rte_odd=jnp.stack(rte_odd_list, axis=0),
        as1=as1,
        ss=ss,
        as2=as2,
        tm1=tm1,
        tm2=tm2,
        te0=te0,
        te1=te1,
        longitudinal=bulk_L,
        bulk_lower=bulk_lo,
        bulk_upper=bulk_up,
    )


# ---------------------------------------------------------------------------
# Spatial mode profiles & 2D electric flux fields (Table II, Figs. 7, app1, app2)
# ---------------------------------------------------------------------------


def cavity_mode_profile(
    z: jax.Array,
    omega: jax.Array | float,
    q: jax.Array | float,
    L_cavity: jax.Array | float,
    omega_eff: jax.Array | float,
    g: jax.Array | float,
    omega_p: jax.Array | float,
    *,
    pol: str = "TM",
    parity: int = 1,
    c: float = 1.0,
    eps_inf: float = 1.0,
) -> tuple[jax.Array, jax.Array]:
    r"""Evaluate exact normalized spatial mode profile ``(in_plane, out_of_plane)`` on ``z``.

    Follows Table II of `arXiv:2003.13695`, normalized to
    $\int_{-\infty}^\infty |\mathbf{u}^\perp_\eta(z)|^2 dz = 1$:

    - For ``pol="TM"``: returns ``([u^perp(z)]_x, [i u^perp(z)]_z)`` (both real,
      matching the red in-plane and blue out-of-plane curves of Figs. 7 & app1).
    - For ``pol="TE"``: returns ``([u^perp(z)]_y, zeros_like(z))`` (matching
      Fig. app2).
    """
    z_arr = jnp.asarray(z)
    w = jnp.asarray(omega)
    qv = jnp.asarray(q)
    d = jnp.asarray(L_cavity)
    r_eff = jnp.asarray(omega_eff) ** 2
    ep = 1.0 - (omega_p / w) ** 2
    xi = eps_inf + (g * g) / (r_eff - w * w)
    k2 = (w / c) ** 2 * xi - qv * qv
    nu = jnp.sqrt(jnp.maximum(qv * qv - (w / c) ** 2 * ep, 1e-30))

    inside = jnp.abs(z_arr) <= 0.5 * d
    sgn_z = jnp.where(z_arr >= 0.0, 1.0, -1.0)
    exp_tail = jnp.exp(-nu * jnp.maximum(jnp.abs(z_arr) - 0.5 * d, 0.0))

    if pol == "TE":
        k = jnp.sqrt(jnp.maximum(k2, 1e-30))
        th = 0.5 * k * d
        if parity == 1:
            u_in = jnp.cos(k * z_arr)
            b_val = jnp.cos(th)
            u_out = b_val * exp_tail
            norm_I = 0.5 * d * (1.0 + jnp.sin(2.0 * th) / jnp.maximum(2.0 * th, 1e-14))
        else:
            u_in = jnp.sin(k * z_arr)
            b_val = jnp.sin(th)
            u_out = sgn_z * b_val * exp_tail
            norm_I = 0.5 * d * (1.0 - jnp.sin(2.0 * th) / jnp.maximum(2.0 * th, 1e-14))
        norm_M = (b_val * b_val) / nu
        inv_norm = 1.0 / jnp.sqrt(jnp.maximum(norm_I + norm_M, 1e-30))
        uy = jnp.where(inside, u_in, u_out) * inv_norm
        return uy, jnp.zeros_like(uy)

    if pol != "TM":
        raise ValueError(f"Unknown polarization {pol!r}; expected 'TM' or 'TE'.")

    pos = k2 >= 0.0
    k_abs = jnp.sqrt(jnp.maximum(jnp.abs(k2), 1e-30))
    th = 0.5 * k_abs * d

    # Insulator profiles (scaled by exp(-th) in imaginary-k branch to prevent overflow)
    epz = jnp.exp(k_abs * (jnp.abs(z_arr) - 0.5 * d))
    emz = jnp.exp(-k_abs * (jnp.abs(z_arr) + 0.5 * d))
    ch_s = 0.5 * (epz + emz)
    sh_s = 0.5 * (epz - emz) * sgn_z

    if parity == 1:
        # Table II line 1: u_x = cos(kz), u_z = -i (q/k) sin(kz) => i*u_z = +(q/k) sin(kz)
        # In metal: u_x = e^{-nu|z|}, u_z = +i sgn(z) (q/nu) e^{-nu|z|} => i*u_z = -sgn(z) (q/nu) e^{-nu|z|}
        ux_in = jnp.where(pos, jnp.cos(k_abs * z_arr), ch_s)
        iuz_in = jnp.where(pos, (qv / k_abs) * jnp.sin(k_abs * z_arr), (qv / k_abs) * sh_s)
        b_val = jnp.where(pos, jnp.cos(th), 0.5 * (1.0 + jnp.exp(-2.0 * th)))
        ux_out = b_val * exp_tail
        iuz_out = -sgn_z * (qv / nu) * b_val * exp_tail
    else:
        # Table II line 2: u_x = sin(kz), u_z = +i (q/k) cos(kz) => i*u_z = -(q/k) cos(kz)
        # Note: for imaginary k = i*kt, sin(i*kt*z) = i*sinh(kt*z) and i*(q/(i*kt))*cosh(kt*z) = +(q/kt)*cosh(kt*z)
        # Dividing out common factor i gives real ux = sinh(kt*z), i*uz = +(q/kt)*cosh(kt*z),
        # matching continuity of D_z across z = d/2!
        ux_in = jnp.where(pos, jnp.sin(k_abs * z_arr), sh_s)
        iuz_in = jnp.where(pos, -(qv / k_abs) * jnp.cos(k_abs * z_arr), (qv / k_abs) * ch_s)
        b_val = jnp.where(pos, jnp.sin(th), 0.5 * (1.0 - jnp.exp(-2.0 * th)))
        ux_out = sgn_z * b_val * exp_tail
        iuz_out = -(qv / nu) * b_val * exp_tail

    # Compute exact L^2 norm via Gauss-Legendre on [0, d/2] + analytic metal tail
    gl = quadrature.QuadratureGrid.gauss_legendre(48, 0.0, 0.5)
    zq = jnp.asarray(gl.nodes) * d
    wz = 2.0 * jnp.asarray(gl.weights) * d
    epq = jnp.exp(k_abs * (zq - 0.5 * d))
    emq = jnp.exp(-k_abs * (zq + 0.5 * d))
    chq = 0.5 * (epq + emq)
    shq = 0.5 * (epq - emq)
    if parity == 1:
        ux_q = jnp.where(pos, jnp.cos(k_abs * zq), chq)
        uz_q = jnp.where(pos, (qv / k_abs) * jnp.sin(k_abs * zq), (qv / k_abs) * shq)
    else:
        ux_q = jnp.where(pos, jnp.sin(k_abs * zq), shq)
        uz_q = jnp.where(pos, (qv / k_abs) * jnp.cos(k_abs * zq), (qv / k_abs) * chq)
    norm_I = jnp.sum(wz * (ux_q * ux_q + uz_q * uz_q))
    norm_M = (b_val * b_val) * (1.0 + (qv / nu) ** 2) / nu
    inv_norm = 1.0 / jnp.sqrt(jnp.maximum(norm_I + norm_M, 1e-30))

    ux = jnp.where(inside, ux_in, ux_out) * inv_norm
    iuz = jnp.where(inside, iuz_in, iuz_out) * inv_norm
    return ux, iuz


def cavity_electric_field_2d(
    x: jax.Array,
    z: jax.Array,
    omega: jax.Array | float,
    q: jax.Array | float,
    L_cavity: jax.Array | float,
    omega_eff: jax.Array | float,
    g: jax.Array | float,
    omega_p: jax.Array | float,
    *,
    parity: int = 1,
    c: float = 1.0,
    eps_inf: float = 1.0,
) -> tuple[jax.Array, jax.Array]:
    r"""Compute 2D TM electric field $(E_x(x, z), E_z(x, z))$ for flux-line visualization (`2003.13695` Fig. 7).

    Evaluates $\mathbf{E}(x, z) = \mathrm{Re}[i e^{i q x} \mathbf{u}^\perp_\eta(z)]$
    on the 2D mesh ``(x, z)``:

    $$
    E_x(x, z) = -\sin(qx)\,[u^\perp(z)]_x, \qquad
    E_z(x, z) = +\cos(qx)\,[i u^\perp(z)]_z.
    $$
    """
    x_arr = jnp.asarray(x)
    z_arr = jnp.asarray(z)
    ux_z, iuz_z = cavity_mode_profile(
        z_arr, omega, q, L_cavity, omega_eff, g, omega_p, pol="TM", parity=parity, c=c, eps_inf=eps_inf
    )
    Ex = -jnp.sin(q * x_arr) * ux_z
    Ez = jnp.cos(q * x_arr) * iuz_z
    return Ex, Ez


# ---------------------------------------------------------------------------
# Lossy-cavity Drude complex eigenvalue & self-energy (Sec. III.B.4, App. D, Fig. 7)
# ---------------------------------------------------------------------------


def cavity_loss_self_energy(
    params: FerroelectricParams,
    omega_bare: jax.Array | float,
    gamma: jax.Array | float,
    *,
    L_cavity: jax.Array | float = 1.0,
    w_init: complex | None = None,
    atol: float = 1e-12,
    max_steps: int = 60,
) -> CavityLossResult:
    r"""Solve the complex Drude lossy-cavity eigenvalue equation for $\mathrm{RTM}_0$ at $q = 0$.

    Solves Eq. (D1) of `arXiv:2003.13695`:

    $$
    \omega\,\xi(\omega)\sin\!\left(\frac{\kappa d}{2}\right)
    - \kappa\sqrt{\frac{\omega_p^2}{\omega^2 + i\omega\gamma} - 1}\,\cos\!\left(\frac{\kappa d}{2}\right) = 0,
    \qquad \kappa = \frac{\omega}{c}\sqrt{\xi(\omega)},
    $$

    using ``gaussianx.solvers.newton`` on the 2-component real system
    $(\mathrm{Re}\,F, \mathrm{Im}\,F) = (0, 0)$ (pure JAX, differentiable and
    ``jax.jit``-compatible).
    """
    om0 = jnp.asarray(omega_bare)
    gam = jnp.asarray(gamma)
    d = jnp.asarray(L_cavity)
    g = params.g
    wp = params.omega_p
    c = params.c
    eps_inf = params.eps_inf

    # Exact lossless (gamma = 0) reference RTM_0(q = 0) root
    w0 = _solve_rtm0_scalar(
        jnp.asarray(0.0, dtype=om0.dtype), d, om0 * om0, g, wp, c, jnp.asarray(0.0, dtype=om0.dtype), eps_inf
    )

    def _complex_res(xy):
        z = xy[0] + 1j * xy[1]
        xi = eps_inf + (g * g) / (om0 * om0 - z * z)
        k = (z / c) * jnp.sqrt(xi)
        rad = jnp.sqrt((wp * wp) / (z * z + 1j * z * gam) - 1.0)
        fz = z * xi * jnp.sin(0.5 * k * d) - k * rad * jnp.cos(0.5 * k * d)
        return jnp.array([jnp.real(fz), jnp.imag(fz)], dtype=om0.dtype)

    if w_init is None:
        x0 = jnp.array([w0, -0.05 * gam * w0 / jnp.maximum(wp, 1.0)], dtype=om0.dtype)
    else:
        x0 = jnp.array([jnp.real(w_init), jnp.imag(w_init)], dtype=om0.dtype)

    xy_sol, _, res_norm = solvers.newton(_complex_res, x0, atol=atol, max_steps=max_steps)
    w_complex = xy_sol[0] + 1j * xy_sol[1]
    return CavityLossResult(
        omega=w_complex,
        omega_lossless=w0,
        self_energy=w_complex - w0,
        residual=res_norm,
    )


# ---------------------------------------------------------------------------
# Variational Gaussian free energy & self-consistent solvers (Sec. IV, App. G)
# ---------------------------------------------------------------------------


def _boson_mode_free_energy(omega, beta, hbar):
    """Exact harmonic-oscillator free energy ``0.5*hbar*w + (1/beta)*ln(1 - exp(-beta*hbar*w))``."""
    x = jnp.maximum(beta * hbar * omega, 1e-14)
    # Use log1p(-exp(-x)) = log(-expm1(-x)) safely across all x > 0
    return 0.5 * hbar * omega + jnp.log(jnp.maximum(-jnp.expm1(-x), 1e-300)) / beta


def _safe_coth_half(omega, beta, hbar):
    """Evaluate ``coth(beta * hbar * omega / 2)`` smoothly without overflow or 0/0."""
    x = jnp.maximum(0.5 * beta * hbar * omega, 1e-12)
    return jnp.where(x > 20.0, 1.0 + 2.0 * jnp.exp(-2.0 * x), 1.0 / jnp.tanh(x))


def _bulk_f0_and_sigma2(
    params: FerroelectricParams,
    r_eff: jax.Array,
    T: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    r"""Compute per-cell bulk Gaussian free energy $f_0(r_{\mathrm{eff}})$ and variance $\sigma^2(r_{\mathrm{eff}})$.

    In ``weight_mode="hf"``, $\sigma^2 = (2/M)\partial f_0 / \partial r_{\mathrm{eff}}$
    is evaluated analytically using the exact polariton Hellmann–Feynman derivative,
    guaranteeing $\partial f_0 / \partial r_{\mathrm{eff}} = \tfrac{1}{2}M\sigma^2$
    to machine precision (``< 1e-13``).
    """
    beta = 1.0 / T
    # Build radial Gauss–Legendre grid via Layer-0 quadrature
    grid = quadrature.QuadratureGrid.log_gauss_legendre(
        params.n_k_bulk, 0.0, 1.0, shift=-0.002
    )
    k = jnp.asarray(grid.nodes, dtype=r_eff.dtype) * params.lambda_c
    wk = jnp.asarray(grid.weights, dtype=r_eff.dtype) * params.lambda_c
    meas = params.unit_cell_volume * (k * k * wk) / (2.0 * (jnp.pi**2))

    om2 = jnp.maximum(r_eff, 1e-15) + (params.c_s * k) ** 2
    g2 = (params.g**2) / params.eps_inf
    w_lo, w_up, w_L = _bulk_branches(k, r_eff, params.g, params.c, params.c_s, params.eps_inf)

    f0_lo = _boson_mode_free_energy(w_lo, beta, params.hbar)
    f0_up = _boson_mode_free_energy(w_up, beta, params.hbar)
    f0_L = _boson_mode_free_energy(w_L, beta, params.hbar)
    f0_integrand = 2.0 * (f0_lo + f0_up) + (f0_L if params.include_longitudinal else 0.0)
    f0 = jnp.sum(meas * f0_integrand)

    c_lo = _safe_coth_half(w_lo, beta, params.hbar)
    c_up = _safe_coth_half(w_up, beta, params.hbar)
    c_L = _safe_coth_half(w_L, beta, params.hbar)

    if params.weight_mode == "hf":
        # Exact 2 * d(w_s)/d(r_eff) = w_s * g2 / (g2 * om2 + (om2 - w_s^2)^2) for transverse,
        # and 1 / w_L for longitudinal! Notice smooth limit as g -> 0:
        # use exact analytic formula: d(w_s^2)/d(om2) = (w_s^2 - wk^2) / (2*w_s^2 - s)
        wk2 = (params.c * k) ** 2 / params.eps_inf
        diff = wk2 - om2 - g2
        disc = jnp.sqrt(jnp.maximum(diff * diff + 4.0 * wk2 * g2, 1e-30))
        # Exact derivatives without 0/0 at g = 0:
        # d(w_up^2)/d(om2) = 0.5 * (1 - diff / disc)
        # d(w_lo^2)/d(om2) = 0.5 * (1 + diff / disc)
        dw_up2_dom2 = 0.5 * (1.0 - diff / disc)
        dw_lo2_dom2 = 0.5 * (1.0 + diff / disc)
        dw_up_dr = 0.5 * dw_up2_dom2 / jnp.maximum(w_up, 1e-15)
        dw_lo_dr = 0.5 * dw_lo2_dom2 / jnp.maximum(w_lo, 1e-15)
        dw_L_dr = 0.5 / jnp.maximum(w_L, 1e-15)
        # df0 / dr_eff = sum meas * (hbar/2) * coth * dw/dr_eff
        # sigma^2 = (2 / M) * df0 / dr_eff = (hbar / M) * sum meas * coth * dw/dr_eff
        sig_integrand = (
            2.0 * (dw_lo_dr * c_lo + dw_up_dr * c_up)
            + (dw_L_dr * c_L if params.include_longitudinal else 0.0)
        )
        sigma2 = (params.hbar / params.mass) * jnp.sum(meas * sig_integrand)
        return f0, sigma2

    if params.weight_mode == "ashida_zeta":
        # Literal Appendix G Eq. (G4): zeta(w) = g^4 / (g^4 + (om2 - w^2)^2)
        g4 = params.g**4
        z_lo = g4 / (g4 + (om2 - w_lo**2) ** 2)
        z_up = g4 / (g4 + (om2 - w_up**2) ** 2)
        z_L = g4 / (g4 + (om2 - w_L**2) ** 2)
        denom = 2.0 * params.mass * jnp.sqrt(jnp.maximum(om2, 1e-15))
        sig_integrand = (
            2.0 * (z_lo * c_lo + z_up * c_up)
            + (z_L * c_L if params.include_longitudinal else 0.0)
        ) / denom
        sigma2 = params.hbar * jnp.sum(meas * sig_integrand)
        return f0, sigma2

    raise ValueError(f"Unknown weight_mode {params.weight_mode!r}; expected 'hf' or 'ashida_zeta'.")


def _cavity_sigma2_integrand(
    params: FerroelectricParams,
    r_eff: jax.Array,
    T: jax.Array,
    L_cavity: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    r"""Compute per-cell cavity $(f_0^{\mathrm{cav}}, \sigma^2_{\mathrm{cav}})$ via discrete $k_z$ + Gauss–Legendre $q$.

    Summing over discrete standing-wave transverse sectors $k_z^{(n)} = (n + 1/2)\pi / d$
    and integrating in-plane momentum $q \in [0, \sqrt{\Lambda_c^2 - (k_z^{(n)})^2}]$
    with Gauss–Legendre quadrature eliminates step discontinuities in $n_{\max}(q)$
    and converges smoothly as $O(1/d^2)$ to the exact 3D bulk integral as
    $d \to \infty$, while capturing the metallic Drude cladding energy weight

    $$
    I_2^{\mathrm{drude}}(\omega, q, k_z) = \frac{n_{\mathrm{I}}}{n_{\mathrm{I}} + (1 + \omega_p^2 / \omega^2)\,n_{\mathrm{M}}}
    $$

    and exact $\mathrm{RTM}_0$ cavity boundary mode shift!
    """
    beta = 1.0 / T
    d = jnp.asarray(L_cavity, dtype=r_eff.dtype)
    Lc = params.lambda_c

    # Pure-JAX static-shape choice between exact discrete standing-wave sum
    # (when Lc * d / pi <= n_kz_max) and infrared-resolving log-Gauss-Legendre
    # continuum quadrature in k_z (when Lc * d / pi > n_kz_max, deep bulk limit).
    # Zero host syncs -> fully compatible with jax.jit, jax.vmap, while_loop, and jax.grad!
    n_kz = params.n_kz_max
    g_th_cont = quadrature.QuadratureGrid.log_gauss_legendre(
        n_kz, 0.0, 0.5 * float(jnp.pi), shift=-0.002
    )
    th_cont = jnp.asarray(g_th_cont.nodes, dtype=r_eff.dtype)
    dth_cont = jnp.asarray(g_th_cont.weights, dtype=r_eff.dtype)
    kz_cont = Lc * jnp.sin(th_cont)
    dkz_cont = Lc * jnp.cos(th_cont) * dth_cont

    ns = jnp.arange(n_kz, dtype=r_eff.dtype)
    kz_disc = (ns + 0.5) * jnp.pi / d
    dkz_disc = jnp.full((n_kz,), jnp.pi / d, dtype=r_eff.dtype)

    use_discrete = (Lc * d / jnp.pi) <= float(n_kz)
    kz = jnp.where(use_discrete, kz_disc, kz_cont)
    dkz = jnp.where(use_discrete, dkz_disc, dkz_cont)
    valid_kz = jnp.where(use_discrete, kz_disc < Lc, jnp.ones((n_kz,), dtype=bool))

    gq = quadrature.QuadratureGrid.log_gauss_legendre(params.n_q, 0.0, 1.0, shift=-0.004)
    u_q = jnp.asarray(gq.nodes, dtype=r_eff.dtype)
    w_q = jnp.asarray(gq.weights, dtype=r_eff.dtype)

    q_max = jnp.sqrt(jnp.maximum(Lc * Lc - kz * kz, 0.0))  # (n_kz,)
    Q = q_max[:, None] * u_q[None, :]  # (n_kz, n_q)
    WQ = q_max[:, None] * w_q[None, :]
    KZ = kz[:, None]
    # 3D phase space measure per unit cell: v * (dkz / pi) * (q dq / (2 pi))
    meas = jnp.where(
        valid_kz[:, None],
        params.unit_cell_volume * (dkz[:, None] / jnp.pi) * (Q * WQ / (2.0 * jnp.pi)),
        0.0,
    )

    K_tot = jnp.sqrt(Q * Q + KZ * KZ)
    om2 = jnp.maximum(r_eff, 1e-15) + (params.c_s * K_tot) ** 2
    g2 = (params.g**2) / params.eps_inf
    wk2 = (params.c * K_tot) ** 2 / params.eps_inf
    w_lo, w_up, w_L = _bulk_branches(K_tot, r_eff, params.g, params.c, params.c_s, params.eps_inf)

    # Metallic cladding penetration & Drude dispersive energy weight I_2 <= 1!
    # At finite slab thickness d and finite plasma frequency omega_p, each standing-wave
    # mode penetrates into the metal mirrors by skin depth 1/nu with boundary amplitude
    # determined by exact Maxwell matching:
    #   TE: tan/cot(k_z d / 2) = nu / k_z  =>  b^2 = k_z^2 / (k_z^2 + nu^2),
    #       n_I = d / 2,  n_M = b^2 / nu = k_z^2 / (nu * (k_z^2 + nu^2))
    #   TM: tan/cot(k_z d / 2) = |eps_p| k_z / (xi nu) => b^2 = (xi nu)^2 / ((xi nu)^2 + (|eps_p| k_z)^2),
    #       n_I = (d / 2) * (1 + Q^2 / k_z^2),  n_M = b^2 * (1 + Q^2 / nu^2) / nu
    # Notice: as d -> inf, n_M / n_I = O(1/d) -> 0 so I_2 -> 1 IDENTICALLY!
    ep_lo = 1.0 - (params.omega_p / jnp.maximum(w_lo, 1e-14)) ** 2
    nu_lo2 = Q * Q - (w_lo / params.c) ** 2 * ep_lo
    is_guided_lo = nu_lo2 > 1e-12
    nu_lo = jnp.sqrt(jnp.maximum(nu_lo2, 1e-12))
    xi_lo = params.eps_inf + g2 / jnp.maximum(om2 - w_lo * w_lo, 1e-18)

    # TE insulator fraction (propagating above metal light line -> bulk weight 1)
    b2_te = (KZ * KZ) / jnp.maximum(KZ * KZ + nu_lo * nu_lo, 1e-30)
    nI_te = 0.5 * d
    nM_te = b2_te / nu_lo

    # TM insulator fraction
    a_tm = xi_lo * nu_lo
    b_tm = jnp.abs(ep_lo) * KZ
    b2_tm = (a_tm * a_tm) / jnp.maximum(a_tm * a_tm + b_tm * b_tm, 1e-30)
    nI_tm = 0.5 * d * (1.0 + (Q / jnp.maximum(KZ, 1e-14)) ** 2)
    nM_tm = b2_tm * (1.0 + (Q / nu_lo) ** 2) / nu_lo

    if params.norm_mode == "drude":
        wM_lo = 1.0 + (params.omega_p / jnp.maximum(w_lo, 1e-14)) ** 2
        I2_te = jnp.where(is_guided_lo, nI_te / (nI_te + wM_lo * nM_te), 1.0)
        I2_tm = jnp.where(is_guided_lo, nI_tm / (nI_tm + wM_lo * nM_tm), 1.0)
    elif params.norm_mode == "l2":
        I2_te = jnp.where(is_guided_lo, nI_te / (nI_te + nM_te), 1.0)
        I2_tm = jnp.where(is_guided_lo, nI_tm / (nI_tm + nM_tm), 1.0)
    else:
        raise ValueError(f"Unknown norm_mode {params.norm_mode!r}; expected 'drude' or 'l2'.")

    # Upper polariton branches: guided (evanescent in metal) only when q^2 - (w/c)^2 eps_p > 0;
    # above the metal light line (w > sqrt(omega_p^2 + c^2 q^2)), modes propagate across the
    # interfaces with bulk insulator weight I2_up = 1.
    ep_up = 1.0 - (params.omega_p / jnp.maximum(w_up, 1e-14)) ** 2
    nu_up2 = Q * Q - (w_up / params.c) ** 2 * ep_up
    is_guided_up = nu_up2 > 1e-12
    nu_up = jnp.sqrt(jnp.maximum(nu_up2, 1e-12))
    b2_up = (KZ * KZ) / jnp.maximum(KZ * KZ + nu_up * nu_up, 1e-30)
    wM_up = (1.0 + (params.omega_p / jnp.maximum(w_up, 1e-14)) ** 2) if params.norm_mode == "drude" else 1.0
    I2_up = jnp.where(is_guided_up, (0.5 * d) / (0.5 * d + wM_up * b2_up / nu_up), 1.0)

    # Compute exact fluctuation variance sigma^2(r_eff)
    c_lo = _safe_coth_half(w_lo, beta, params.hbar)
    c_up = _safe_coth_half(w_up, beta, params.hbar)
    c_L = _safe_coth_half(w_L, beta, params.hbar)

    if params.weight_mode == "hf":
        diff = wk2 - om2 - g2
        disc = jnp.sqrt(jnp.maximum(diff * diff + 4.0 * wk2 * g2, 1e-30))
        dw_up_dr = 0.25 * (1.0 - diff / disc) / jnp.maximum(w_up, 1e-15)
        dw_lo_dr = 0.25 * (1.0 + diff / disc) / jnp.maximum(w_lo, 1e-15)
        dw_L_dr = 0.5 / jnp.maximum(w_L, 1e-15)
        sig_integrand = (
            (I2_tm + I2_te) * dw_lo_dr * c_lo
            + 2.0 * I2_up * dw_up_dr * c_up
            + (dw_L_dr * c_L if params.include_longitudinal else 0.0)
        )
        sigma2 = (params.hbar / params.mass) * jnp.sum(meas * sig_integrand)
    elif params.weight_mode == "ashida_zeta":
        g4 = params.g**4
        z_lo = g4 / (g4 + (om2 - w_lo**2) ** 2)
        z_up = g4 / (g4 + (om2 - w_up**2) ** 2)
        z_L = g4 / (g4 + (om2 - w_L**2) ** 2)
        denom = 2.0 * params.mass * jnp.sqrt(jnp.maximum(om2, 1e-15))
        sig_integrand = (
            (I2_tm + I2_te) * z_lo * c_lo
            + 2.0 * I2_up * z_up * c_up
            + (z_L * c_L if params.include_longitudinal else 0.0)
        ) / denom
        sigma2 = params.hbar * jnp.sum(meas * sig_integrand)
    else:
        raise ValueError(f"Unknown weight_mode {params.weight_mode!r}.")

    # Bare (unprojected) Gaussian free energy at r_eff
    f0_lo = _boson_mode_free_energy(w_lo, beta, params.hbar)
    f0_up = _boson_mode_free_energy(w_up, beta, params.hbar)
    f0_L = _boson_mode_free_energy(w_L, beta, params.hbar)
    f0_raw = jnp.sum(
        meas
        * (
            (I2_tm + I2_te) * f0_lo
            + 2.0 * I2_up * f0_up
            + (f0_L if params.include_longitudinal else 0.0)
        )
    )
    return f0_raw, sigma2


def _cavity_sigma2_only(
    params: FerroelectricParams,
    r_eff: jax.Array,
    T: jax.Array,
    L_cavity: jax.Array,
) -> jax.Array:
    """Return only the cavity phonon fluctuation variance ``sigma^2(r_eff)``."""
    return _cavity_sigma2_integrand(params, r_eff, T, L_cavity)[1]


def _cavity_f0_consistent(
    params: FerroelectricParams,
    r_eff: jax.Array,
    T: jax.Array,
    L_cavity: jax.Array,
    r_ref: float = 1.0,
) -> tuple[jax.Array, jax.Array]:
    r"""Thermodynamically consistent cavity free energy $f_0^{\mathrm{I}}(r_{\mathrm{eff}})$ and $\sigma^2(r_{\mathrm{eff}})$.

    Constructs $f_0^{\mathrm{I}}(r_{\mathrm{eff}}) = f_0^{\mathrm{raw}}(r_{\mathrm{ref}})
    + \int_{r_{\mathrm{ref}}}^{r_{\mathrm{eff}}} \frac{1}{2}M\sigma^2(u)\,du$ via
    32-point Gauss–Legendre quadrature in $\ln(u)$ (for $u > 0$) with exact
    Fundamental-Theorem-of-Calculus ``custom_jvp`` so that
    $\partial f_0^{\mathrm{I}}/\partial r_{\mathrm{eff}} = \frac{1}{2}M\sigma^2(r_{\mathrm{eff}})$
    holds to machine precision for any ``norm_mode`` while reducing identically to
    the exact 3D bulk $f_0(r_{\mathrm{eff}})$ as $L_{\mathrm{cavity}} \to \infty$.
    """
    r_ref_arr = jnp.asarray(r_ref, dtype=r_eff.dtype)
    f0_ref, _ = _cavity_sigma2_integrand(params, r_ref_arr, T, L_cavity)
    sigma2 = _cavity_sigma2_only(params, r_eff, T, L_cavity)

    gl = quadrature.QuadratureGrid.gauss_legendre(32, 0.0, 1.0)
    u = jnp.asarray(gl.nodes, dtype=r_eff.dtype)
    wu = jnp.asarray(gl.weights, dtype=r_eff.dtype)

    @jax.custom_jvp
    def _integral_of_sigma2(re):
        # Change variables s = ln(t) so sharp small-r_eff curvature is resolved to < 1e-13
        lo_log = jnp.log(r_ref_arr)
        hi_log = jnp.log(jnp.maximum(re, 1e-15))
        s_pts = lo_log + u * (hi_log - lo_log)
        t_pts = jnp.exp(s_pts)
        sig_pts = jax.vmap(lambda rv: _cavity_sigma2_only(params, rv, T, L_cavity))(t_pts)
        return (hi_log - lo_log) * jnp.sum(wu * t_pts * sig_pts)

    @_integral_of_sigma2.defjvp
    def _integral_jvp(primals, tangents):
        (re,) = primals
        (dre,) = tangents
        val = _integral_of_sigma2(re)
        sig_re = _cavity_sigma2_only(params, re, T, L_cavity)
        return val, sig_re * dre

    f0 = f0_ref + 0.5 * params.mass * _integral_of_sigma2(r_eff)
    return f0, sigma2


def fluctuation_variance(
    params: FerroelectricParams,
    r_eff: jax.Array | float,
    T: jax.Array | float,
    L_cavity: jax.Array | float | None = None,
) -> jax.Array:
    r"""Evaluate phonon fluctuation variance $\sigma^2 = \langle\delta\hat{\boldsymbol{\phi}}^2\rangle_{\mathrm{eff}}$."""
    r_arr = jnp.asarray(r_eff, dtype=params.r.dtype)
    T_arr = jnp.asarray(T, dtype=params.r.dtype)
    if L_cavity is None:
        return _bulk_f0_and_sigma2(params, r_arr, T_arr)[1]
    return _cavity_sigma2_only(params, r_arr, T_arr, jnp.asarray(L_cavity, dtype=params.r.dtype))


def variational_free_energy(
    params: FerroelectricParams,
    r_eff: jax.Array | float,
    P0: jax.Array | float,
    T: jax.Array | float,
    L_cavity: jax.Array | float | None = None,
) -> jax.Array:
    r"""Evaluate the Bogoliubov–Feynman Gaussian variational free energy per unit cell.

    $$
    f_v(r_{\mathrm{eff}}, P_0)
    = f_0(r_{\mathrm{eff}})
    + \frac{1}{2}M(r - r_{\mathrm{eff}})\,\sigma^2(r_{\mathrm{eff}})
    + \frac{1}{2}M r P_0^2
    + U_{\mathrm{wick}}(P_0, \sigma^2(r_{\mathrm{eff}})),
    $$

    where $U_{\mathrm{wick}} = U(P_0^2 + \sigma^2)^2$ for ``wick_mode="spherical"``
    and $U_{\mathrm{wick}} = U(P_0^4 + 6 P_0^2 \sigma^2 + 3\sigma^4)$ for
    ``wick_mode="uniaxial"``. Smoothly differentiable in ``(r_eff, P0)`` via
    ``jax.grad``.
    """
    r_arr = jnp.asarray(r_eff, dtype=params.r.dtype)
    P0_arr = jnp.asarray(P0, dtype=params.r.dtype)
    T_arr = jnp.asarray(T, dtype=params.r.dtype)
    if L_cavity is None:
        f0, sigma2 = _bulk_f0_and_sigma2(params, r_arr, T_arr)
    else:
        f0, sigma2 = _cavity_f0_consistent(
            params, r_arr, T_arr, jnp.asarray(L_cavity, dtype=params.r.dtype)
        )

    P2 = P0_arr * P0_arr
    if params.wick_mode == "spherical":
        u_term = params.U * (P2 + sigma2) ** 2
    elif params.wick_mode == "uniaxial":
        u_term = params.U * (P2 * P2 + 6.0 * P2 * sigma2 + 3.0 * sigma2 * sigma2)
    else:
        raise ValueError(
            f"Unknown wick_mode {params.wick_mode!r}; expected 'spherical' or 'uniaxial'."
        )

    return f0 + 0.5 * params.mass * (params.r - r_arr) * sigma2 + 0.5 * params.mass * params.r * P2 + u_term


def solve_ferroelectric_self_consistent(
    params: FerroelectricParams,
    T: jax.Array | float,
    L_cavity: jax.Array | float | None = None,
    *,
    r_eff_min: float = 1e-9,
    r_eff_max: float = 200.0,
    xtol: float = 1e-12,
    use_lbfgs_refine: bool = False,
) -> CavityFerroelectricState:
    r"""Solve the finite-$T$ self-consistent Gaussian variational equations for PE and FE branches.

    Solves both the paraelectric ($P_0 = 0$) and ferroelectric ($P_0 > 0$)
    stationarity conditions using ``gaussianx.solvers.bisect`` (with optional
    ``gaussianx.minimizers.minimize(..., solver="lbfgs")`` refinement), compares
    $f_v(P_0 = 0)$ against $f_v(P_0 > 0)$ to select the global thermodynamic
    minimum, and evaluates the exact ``jax.grad`` stationarity residual.
    """
    T_arr = jnp.asarray(T, dtype=params.r.dtype)
    L_arr = None if L_cavity is None else jnp.asarray(L_cavity, dtype=params.r.dtype)
    r_min = jnp.asarray(r_eff_min, dtype=params.r.dtype)
    r_max = jnp.asarray(r_eff_max, dtype=params.r.dtype)

    def sig_fn(re):
        return fluctuation_variance(params, re, T_arr, L_arr)

    def fv_fn(re, p0):
        return variational_free_energy(params, re, p0, T_arr, L_arr)

    grad_fv = jax.grad(fv_fn, argnums=(0, 1))

    # Wick coupling factor alpha in gap equation: r_eff = r + (2 * alpha * U / M) * sigma^2
    alpha_pe = 2.0 if params.wick_mode == "spherical" else 6.0

    # 1. Paraelectric (P0 = 0) branch: g_pe(r_eff) = r_eff - r - (2*alpha_pe*U/M) * sigma^2(r_eff) = 0
    # g_pe is strictly increasing in r_eff (since sigma^2 decreases with r_eff).
    def g_pe(re):
        return re - params.r - (2.0 * alpha_pe * params.U / params.mass) * sig_fn(re)

    g_lo = g_pe(r_min)
    # Expand upper bracket if needed so g_pe(hi) > 0
    hi_init = jnp.maximum(r_max, jnp.abs(params.r) + 50.0)
    _, hi_pe, _ = solvers.expand_bracket(g_pe, r_min, hi_init, direction="right", max_expansions=12)
    r_pe_root, _, _ = solvers.bisect(g_pe, r_min, hi_pe, xtol=xtol, max_steps=100)
    has_pe_interior = g_lo < 0.0
    r_pe = jnp.where(has_pe_interior, r_pe_root, r_min)
    zero = jnp.asarray(0.0, dtype=params.r.dtype)
    f_pe = fv_fn(r_pe, zero)

    # 2. Ferroelectric (P0 > 0) branch
    if params.wick_mode == "spherical":
        # Exact Goldstone/spherical FE solution exists iff g_pe(r_min) >= 0:
        # r_eff = r_min -> 0+, P0^2 = -M*r/(4*U) - sigma^2(r_min) > 0
        sig_0 = sig_fn(r_min)
        p2_fe = (-params.mass * params.r) / jnp.maximum(4.0 * params.U, 1e-30) - sig_0
        has_fe = (params.U > 0.0) & (p2_fe > 0.0)
        p0_fe = jnp.sqrt(jnp.maximum(p2_fe, 0.0))
        r_fe = r_min
        f_fe = jnp.where(has_fe, fv_fn(r_fe, p0_fe), jnp.inf)
    else:
        # Uniaxial HFB FE branch:
        #   dF/dP0 = 0 (P0 > 0): M*r + 4*U*P0^2 + 12*U*sigma^2(r_eff) = 0
        #   dF/dr_eff = 0:       r_eff = r + (12*U/M)*(P0^2 + sigma^2(r_eff))
        # Eliminating P0^2 gives P0^2 = M*r_eff / (8*U) and the 1D equation:
        #   h_fe(r_eff) = 0.5*r_eff + r + (12*U/M)*sigma^2(r_eff) = 0!
        # Wait: h_fe(r_eff) has a minimum (turning point / spinodal) because 0.5*r_eff increases
        # while (12*U/M)*sigma^2(r_eff) decreases! The physical FE minimum is the LARGER root
        # (where h_fe'(r_eff) > 0, i.e., above the turning point r_turn)!
        def h_fe(re):
            return 0.5 * re + params.r + (12.0 * params.U / params.mass) * sig_fn(re)

        # Find turning point minimizing h_fe(re) on [r_min, hi_fe] via golden-section search
        hi_fe = jnp.maximum(r_max, 4.0 * jnp.abs(params.r) + 20.0)
        r_turn, _, h_turn = solvers.minimum(h_fe, r_min, hi_fe, xtol=1e-9, max_steps=80)
        r_turn = jnp.where(jnp.isfinite(r_turn), r_turn, r_min)
        h_turn_val = h_fe(r_turn)
        has_fe = (params.U > 0.0) & (h_turn_val < 0.0) & (h_fe(hi_fe) > 0.0)
        r_fe_root, _, _ = solvers.bisect(h_fe, r_turn, hi_fe, xtol=xtol, max_steps=100)
        r_fe = jnp.where(has_fe, r_fe_root, r_min)
        p0_fe = jnp.where(
            has_fe,
            jnp.sqrt(jnp.maximum(params.mass * r_fe / jnp.maximum(8.0 * params.U, 1e-30), 0.0)),
            zero,
        )
        if use_lbfgs_refine:
            def _obj_2d(xy):
                return fv_fn(jnp.exp(xy[0]), xy[1])

            sol_fe = minimizers.minimize(
                _obj_2d,
                jnp.array([jnp.log(jnp.maximum(r_fe, 1e-12)), p0_fe]),
                solver="lbfgs",
                tol=1e-12,
                max_steps=80,
            )
            r_fe = jnp.where(has_fe, jnp.exp(sol_fe.value[0]), r_fe)
            p0_fe = jnp.where(has_fe, jnp.abs(sol_fe.value[1]), p0_fe)
        f_fe = jnp.where(has_fe, fv_fn(r_fe, p0_fe), jnp.inf)

    # Compare variational free energies F(P0 = 0) vs F(P0 > 0)
    choose_fe = f_fe < f_pe
    r_opt = jnp.where(choose_fe, r_fe, r_pe)
    p0_opt = jnp.where(choose_fe, p0_fe, zero)
    f_opt = jnp.where(choose_fe, f_fe, f_pe)
    sig_opt = sig_fn(r_opt)

    g_re, g_p0 = grad_fv(r_opt, p0_opt)
    # In spherical FE phase r_opt is pinned at boundary r_min -> 0+, so check dF/dP0
    res_re = jnp.where((params.wick_mode == "spherical") & choose_fe, zero, jnp.abs(g_re))
    residual = jnp.maximum(res_re, jnp.abs(g_p0))

    return CavityFerroelectricState(
        omega_eff=jnp.sqrt(jnp.maximum(r_opt, 0.0)),
        r_eff=r_opt,
        P0=p0_opt,
        free_energy=f_opt,
        fluctuation=sig_opt,
        free_energy_pe=f_pe,
        free_energy_fe=f_fe,
        is_ferroelectric=choose_fe,
        residual=residual,
    )


def find_critical_temperature(
    params: FerroelectricParams,
    L_cavity: jax.Array | float | None = None,
    *,
    T_min: float = 1e-3,
    T_max: float = 20.0,
    r_eff_min: float = 1e-9,
    xtol: float = 1e-9,
) -> FerroelectricPhasePoint:
    r"""Locate the ferroelectric critical temperature $T_c(L_{\mathrm{cavity}}, g, \omega_p)$ via ``gaussianx.solvers.bisect``.

    - For ``wick_mode="spherical"`` (continuous 2nd-order transition): solves
      $r + (4U/M)\sigma^2(r_{\mathrm{eff}}\to 0^+; T_c) = 0$.
    - For ``wick_mode="uniaxial"`` (first-order HFB crossing): solves
      $f_v^{\mathrm{FE}}(T_c) - f_v^{\mathrm{PE}}(T_c) = 0$.
    """
    L_arr = None if L_cavity is None else jnp.asarray(L_cavity, dtype=params.r.dtype)
    r_min = jnp.asarray(r_eff_min, dtype=params.r.dtype)

    if params.wick_mode == "spherical":
        def criterion(T_val):
            return params.r + (4.0 * params.U / params.mass) * fluctuation_variance(
                params, r_min, T_val, L_arr
            )
        order = 2
    else:
        def criterion(T_val):
            st = solve_ferroelectric_self_consistent(params, T_val, L_arr, r_eff_min=r_eff_min)
            # Negative in FE phase (f_fe < f_pe), positive in PE phase
            return jnp.where(
                jnp.isfinite(st.free_energy_fe),
                st.free_energy_fe - st.free_energy_pe,
                jnp.asarray(1.0, dtype=params.r.dtype),
            )
        order = 1

    t_lo = jnp.asarray(T_min, dtype=params.r.dtype)
    t_hi = jnp.asarray(T_max, dtype=params.r.dtype)
    t_lo, t_hi, _ = solvers.expand_bracket(criterion, t_lo, t_hi, direction="right", max_expansions=10)
    T_c, _, _ = solvers.bisect(criterion, t_lo, t_hi, xtol=xtol, max_steps=80)
    st_c = solve_ferroelectric_self_consistent(
        params, jnp.where(jnp.isfinite(T_c), T_c, t_lo), L_arr, r_eff_min=r_eff_min
    )
    return FerroelectricPhasePoint(
        T_c=T_c,
        r_c=params.r,
        L_cavity=jnp.asarray(jnp.inf, dtype=params.r.dtype) if L_arr is None else L_arr,
        g=params.g,
        omega_p=params.omega_p,
        state=st_c,
        order=order,
    )


def find_critical_tuning(
    params: FerroelectricParams,
    T: jax.Array | float = 1.0,
    L_cavity: jax.Array | float | None = None,
    *,
    r_eff_threshold: float = 1e-9,
) -> FerroelectricPhasePoint:
    r"""Compute the critical bare tuning parameter $r_c(d, \omega_p, U, T)$ at fixed temperature.

    For ``wick_mode="spherical"``, $r_c$ is given directly by the exact
    soft-mode condition $r_{\mathrm{eff}}^* \to r_{\mathrm{thr}}$:

    $$
    r_c = r_{\mathrm{thr}} - \frac{4 U}{M}\,\sigma^2(r_{\mathrm{thr}}; T, L_{\mathrm{cavity}}).
    $$

    For ``wick_mode="uniaxial"``, locates $f_v^{\mathrm{FE}}(r_c) = f_v^{\mathrm{PE}}(r_c)$
    via ``gaussianx.solvers.bisect``.
    """
    T_arr = jnp.asarray(T, dtype=params.r.dtype)
    L_arr = None if L_cavity is None else jnp.asarray(L_cavity, dtype=params.r.dtype)
    r_thr = jnp.asarray(r_eff_threshold, dtype=params.r.dtype)

    if params.wick_mode == "spherical":
        sig = fluctuation_variance(params, r_thr, T_arr, L_arr)
        r_c = r_thr - (4.0 * params.U / params.mass) * sig
        p_c = FerroelectricParams(
            r=r_c,
            g=params.g,
            omega_p=params.omega_p,
            U=params.U,
            c=params.c,
            c_s=params.c_s,
            mass=params.mass,
            hbar=params.hbar,
            eps_inf=params.eps_inf,
            lambda_c=params.lambda_c,
            unit_cell_volume=params.unit_cell_volume,
            n_q=params.n_q,
            n_k_bulk=params.n_k_bulk,
            n_kz_max=params.n_kz_max,
            norm_mode=params.norm_mode,
            wick_mode=params.wick_mode,
            weight_mode=params.weight_mode,
            include_longitudinal=params.include_longitudinal,
        )
        st_c = solve_ferroelectric_self_consistent(p_c, T_arr, L_arr, r_eff_min=r_eff_threshold)
        return FerroelectricPhasePoint(
            T_c=T_arr,
            r_c=r_c,
            L_cavity=jnp.asarray(jnp.inf, dtype=params.r.dtype) if L_arr is None else L_arr,
            g=params.g,
            omega_p=params.omega_p,
            state=st_c,
            order=2,
        )

    def crit_r(r_val):
        p_tmp = FerroelectricParams(
            r=r_val,
            g=params.g,
            omega_p=params.omega_p,
            U=params.U,
            c=params.c,
            c_s=params.c_s,
            mass=params.mass,
            hbar=params.hbar,
            eps_inf=params.eps_inf,
            lambda_c=params.lambda_c,
            unit_cell_volume=params.unit_cell_volume,
            n_q=params.n_q,
            n_k_bulk=params.n_k_bulk,
            n_kz_max=params.n_kz_max,
            norm_mode=params.norm_mode,
            wick_mode=params.wick_mode,
            weight_mode=params.weight_mode,
            include_longitudinal=params.include_longitudinal,
        )
        st = solve_ferroelectric_self_consistent(p_tmp, T_arr, L_arr, r_eff_min=r_eff_threshold)
        return jnp.where(
            jnp.isfinite(st.free_energy_fe),
            st.free_energy_fe - st.free_energy_pe,
            jnp.asarray(1.0, dtype=params.r.dtype),
        )

    sig_est = fluctuation_variance(params, jnp.maximum(r_thr, 1e-4), T_arr, L_arr)
    r_hi = jnp.asarray(1.0, dtype=params.r.dtype)
    r_lo = -jnp.maximum(30.0 * params.U * sig_est / params.mass, 10.0)
    r_lo, r_hi, _ = solvers.expand_bracket(crit_r, r_lo, r_hi, direction="left", max_expansions=10)
    r_c, _, _ = solvers.bisect(crit_r, r_lo, r_hi, xtol=1e-9, max_steps=80)
    p_c = FerroelectricParams(
        r=r_c,
        g=params.g,
        omega_p=params.omega_p,
        U=params.U,
        c=params.c,
        c_s=params.c_s,
        mass=params.mass,
        hbar=params.hbar,
        eps_inf=params.eps_inf,
        lambda_c=params.lambda_c,
        unit_cell_volume=params.unit_cell_volume,
        n_q=params.n_q,
        n_k_bulk=params.n_k_bulk,
        norm_mode=params.norm_mode,
        wick_mode=params.wick_mode,
        weight_mode=params.weight_mode,
        include_longitudinal=params.include_longitudinal,
    )
    st_c = solve_ferroelectric_self_consistent(p_c, T_arr, L_arr, r_eff_min=r_eff_threshold)
    return FerroelectricPhasePoint(
        T_c=T_arr,
        r_c=r_c,
        L_cavity=jnp.asarray(jnp.inf, dtype=params.r.dtype) if L_arr is None else L_arr,
        g=params.g,
        omega_p=params.omega_p,
        state=st_c,
        order=1,
    )


__all__ = [
    "CavityBandStructure",
    "CavityFerroelectricState",
    "CavityLossResult",
    "FerroelectricParams",
    "FerroelectricPhasePoint",
    "PolaritonDispersion",
    "ashida_default_params",
    "bulk_polariton_dispersion",
    "cavity_band_structure",
    "cavity_dispersion_residual",
    "cavity_electric_field_2d",
    "cavity_loss_self_energy",
    "cavity_mode_profile",
    "cavity_polariton_dispersion",
    "find_critical_temperature",
    "find_critical_tuning",
    "fluctuation_variance",
    "solve_ferroelectric_self_consistent",
    "srtio3_default_params",
    "variational_free_energy",
]
