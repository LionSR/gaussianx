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

The quadratic theory (Sec. III and Appendices C–D of the paper) is solved
exactly: bulk branches from Eq. (21), cavity branches from the boundary
conditions (C26), (C27) and the TE conditions derived in
`cavity_dispersion_residual`, mode functions from Table II, and the lossy
$\mathrm{RTM}_0$ mode from Eq. (D1).

The interacting theory (Sec. IV) is a Gaussian variational free energy per unit
cell with one parameter $r_{\mathrm{eff}}$ and a uniform polarization $P_0$,

$$
f_v(r_{\mathrm{eff}}, P_0)
= f_0(r_{\mathrm{eff}})
+ \frac{1}{2} M (r - r_{\mathrm{eff}})\,\sigma^2(r_{\mathrm{eff}})
+ \frac{1}{2} M r P_0^2
+ U_{\mathrm{wick}}(P_0, \sigma^2(r_{\mathrm{eff}})),
$$

where $\sigma^2 = (2/M)\,\partial f_0/\partial r_{\mathrm{eff}}$ is the phonon
fluctuation. In the bulk, $f_0$ sums the polariton branches of Eq. (21). In the
slab, `fluctuation_variance` does **not** sum the cavity eigenmodes of
Appendix G. It evaluates the bulk branches at standing-wave wavenumbers
$k_z = (n + 1/2)\pi/d$ and multiplies each by the fraction of the mode energy
inside the insulator. This standing-wave estimate reproduces the published trend
(thinner slabs and higher plasma frequencies favor the ferroelectric phase) and
the bulk limit, and differs from the published phase boundaries in value.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math

import jax
import jax.numpy as jnp
import numpy as np

from .. import quadrature, solvers
from ..gaussian import bosons


# ---------------------------------------------------------------------------
# PyTree data structures
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class FerroelectricParams:
    r"""Parameters for the coupled dipolar-phonon + metallic-cavity QED model.

    Dynamic numerical leaves are JAX scalars/arrays so callers can differentiate
    through observables with `jax.grad` or batch sweeps with `jax.vmap`.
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
        Vacuum speed of light $c$ (default `1.0`).
    c_s : Array
        Bare optical-phonon dispersion velocity $c_s$ in
        $\omega_0(\mathbf{k})^2 = r + c_s^2 \mathbf{k}^2$ (`0.0` in
        `2003.13695`; a positive value keeps $\sigma^2$ finite as
        $r_{\mathrm{eff}} \to 0^+$ at finite temperature).
    mass : Array
        Effective ionic reduced mass $M$ (default `1.0`).
    hbar : Array
        Reduced Planck constant $\hbar$ (default `1.0`).
    eps_inf : Array
        High-frequency background dielectric permittivity $\epsilon_\infty$
        (default `1.0`).
    lambda_c : Array
        UV momentum cutoff $\Lambda_c$ (default `100.0`).
    unit_cell_volume : Array
        Unit-cell volume $v = V / N$ used to convert per-volume sums to per-cell
        free energies.
    n_q : int
        Number of radial Gauss–Legendre nodes for in-plane cavity momentum $q$.
    n_k_bulk : int
        Number of radial Gauss–Legendre nodes for 3D bulk momentum $k$.
    n_kz_max : int
        Largest number of standing-wave $k_z$ terms in the slab sum. A thicker slab, with
        $\Lambda_c d/\pi$ above this number, uses a quadrature with as many nodes instead.
    norm_mode : str
        Cavity transverse mode-weight normalization: `"drude"` (dispersive
        Drude metal energy weight $1 + \omega_p^2/\omega^2$) or `"l2"`
        (bare $L^2$ norm $\int_{-\infty}^\infty |\mathbf{u}^\perp|^2 dz = 1$).
    wick_mode : str
        Quartic Wick decoupling: `"spherical"` ($U(P_0^2 + \sigma^2)^2$, as in
        `2003.13695` Sec. IV) or `"uniaxial"` ($U(P_0^4 + 6 P_0^2 \sigma^2 +
        3\sigma^4)$, supporting distinct finite-$\tilde{\omega}_0$ PE/FE branches).
    weight_mode : str
        Phonon fluctuation weight: `"hf"` (exact Hellmann–Feynman
        $\sigma^2 = (2/M)\partial f_0/\partial r_{\mathrm{eff}}$) or
        `"ashida_zeta"` (Appendix G Eq. (G4) $\zeta(\omega) = g^4 / [g^4 +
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

    - Even TM ($P=+$): `rtm_even` ($\mathrm{RTM}_{0,2,4,\dots}$), `ss`
      ($\mathrm{SS}=\mathrm{TM}_0$), `tm2` ($\mathrm{TM}_2$).
    - Odd TM ($P=-$): `as1` ($\mathrm{AS}_1$), `rtm_odd`
      ($\mathrm{RTM}_{1,3,5,\dots}$), `as2` ($\mathrm{AS}_2$), `tm1` ($\mathrm{TM}_1$).
    - Even TE ($P=+$): `rte_even` ($\mathrm{RTE}_{0,2,4,\dots}$), `te0` ($\mathrm{TE}_0$).
    - Odd TE ($P=-$): `rte_odd` ($\mathrm{RTE}_{1,3,5,\dots}$), `te1` ($\mathrm{TE}_1$).
    - Longitudinal ($P=\pm$): `longitudinal` ($\mathrm{L}_\pm$).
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
        (`jnp.inf` when no broken-symmetry stationary point exists).
    is_ferroelectric : Array
        Boolean indicator that the global thermodynamic minimum is ferroelectric.
    residual : Array
        Stationarity residual $\max(|\partial f_v/\partial r_{\mathrm{eff}}|,
        |\partial f_v/\partial P_0|)$ at the selected optimum. For an ordered state with
        `wick_mode="spherical"`, which lies on the boundary $r_{\mathrm{eff}} \to 0^+$,
        only $|\partial f_v/\partial P_0|$.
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
        Insulator slab thickness $d$ (`jnp.inf` for 3D bulk).
    g : Array
        Light–matter coupling $g$.
    omega_p : Array
        Metallic mirror plasma frequency $\omega_p$.
    order : int
        Transition order (`2` for continuous second-order, `1` for first-order).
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
    **options,
) -> FerroelectricParams:
    r"""Construct the dimensionless `arXiv:2003.13695` benchmark parameters.

    Defaults follow the captions of Figs. 3, 6 and 8: $c = \hbar = M = 1$,
    $g = 3.5$, $\omega_p = 5$, $U = 1$ and momentum cutoff $\Lambda_c = 10^2$.
    The paper does not give the unit-cell volume $v$. The default is the Debye
    value $v = 6\pi^2/\Lambda_c^3$, which gives one mode per cell and branch.
    `options` are the static fields of `FerroelectricParams`.
    """
    if unit_cell_volume is None:
        unit_cell_volume = 6.0 * math.pi**2 / lambda_c**3
    leaves = dict(
        r=r, g=g, omega_p=omega_p, U=U, c=c, c_s=c_s, mass=mass, hbar=hbar,
        eps_inf=eps_inf, lambda_c=lambda_c, unit_cell_volume=unit_cell_volume,
    )  # fmt: skip
    return FerroelectricParams(**{name: jnp.asarray(value, float) for name, value in leaves.items()}, **options)


# ---------------------------------------------------------------------------
# Bulk phonon–polariton dispersions (Sec. III A, Eqs. (21) and (23), Fig. 4)
# ---------------------------------------------------------------------------


def _bulk_branches(params, r_eff, k):
    """Lower, upper and longitudinal bulk frequencies at the wavevector norm `k`."""
    phonon2 = jnp.maximum(r_eff, 0.0) + (params.c_s * k) ** 2
    photon2 = (params.c * k) ** 2 / params.eps_inf
    coupling2 = params.g**2 / params.eps_inf
    # This form of the discriminant does not cancel as g -> 0. It is 0 where uncoupled branches cross,
    # and there the root gets derivative 0, which is exact for sums with equal weights on both branches.
    detuning2 = photon2 - phonon2 - coupling2
    discriminant = detuning2 * detuning2 + 4.0 * photon2 * coupling2
    split = discriminant > 0.0
    root = jnp.where(split, jnp.sqrt(jnp.where(split, discriminant, 1.0)), 0.0)
    upper2 = 0.5 * (photon2 + phonon2 + coupling2 + root)
    # The product of the two squared frequencies is photon2 * phonon2.
    lower2 = photon2 * phonon2 / jnp.maximum(upper2, 1e-30)
    return jnp.sqrt(lower2), jnp.sqrt(upper2), jnp.sqrt(phonon2 + coupling2)


def _squared_soft_mode(params, omega_eff):
    return jnp.maximum(params.r, 0.0) if omega_eff is None else jnp.asarray(omega_eff) ** 2


def bulk_polariton_dispersion(
    params: FerroelectricParams,
    k: jax.Array,
    omega_eff: jax.Array | float | None = None,
) -> PolaritonDispersion:
    r"""Compute the 3D bulk phonon–polariton dispersions (`2003.13695` Eqs. (21), (23)).

    For wavevector norm $k = |\mathbf{k}|$, bare optical frequency
    $\omega_0(k) = \sqrt{\omega_{\mathrm{eff}}^2 + c_s^2 k^2}$, and light–matter
    coupling $g$, returns the lower and upper transverse polariton branches

    $$
    \omega_{\mathbf{k}\pm} = \sqrt{\frac{\omega_{\mathbf{k}}^2 + \omega_0^2 + g^2
    \pm \sqrt{(\omega_{\mathbf{k}}^2 - \omega_0^2 - g^2)^2 + 4\omega_{\mathbf{k}}^2 g^2}}{2}}
    $$

    and the longitudinal optical branch $\Omega^\parallel(k) = \sqrt{\omega_0^2 + g^2}$
    (rescaled by $\epsilon_\infty$ when $\epsilon_\infty \ne 1$). In the decoupled
    limit $g \to 0$, `lower` and `upper` recover $\min(ck, \omega_0(k))$ and
    $\max(ck, \omega_0(k))$ to machine precision.
    """
    k = jnp.asarray(k)
    lower, upper, longitudinal = _bulk_branches(params, _squared_soft_mode(params, omega_eff), k)
    return PolaritonDispersion(momenta=k, lower=lower, upper=upper, longitudinal=longitudinal)


# ---------------------------------------------------------------------------
# Guided modes of the slab (Sec. III.B, App. C, Fig. 6)
# ---------------------------------------------------------------------------


def _standing_wave(kappa2, z, d):
    r"""$\cos\kappa z$ and $\sin(\kappa z)/\kappa$, times $e^{-\tilde{\kappa} d/2}$ for imaginary $\kappa = i\tilde{\kappa}$."""
    kappa = jnp.sqrt(jnp.maximum(jnp.abs(kappa2), 1e-30))
    rising, falling = 0.5 * jnp.exp(kappa * (z - 0.5 * d)), 0.5 * jnp.exp(-kappa * (z + 0.5 * d))
    propagating = kappa2 >= 0.0
    cos = jnp.where(propagating, jnp.cos(kappa * z), rising + falling)
    sin = jnp.where(propagating, jnp.sin(kappa * z), rising - falling)
    return cos, jnp.where(jnp.abs(kappa2) < 1e-14, z, sin / kappa)


def _standing_wave_norms(kappa2, d):
    """Integrals over the slab of the squares of the two functions of `_standing_wave`."""
    cos, sinc = _standing_wave(kappa2, 0.5 * d, d)
    # The terms of the second closed form cancel for a slowly varying wave.
    slow = jnp.abs(kappa2) * d**2 < 1.0
    rule = quadrature.QuadratureGrid.gauss_legendre(8, 0.0, 0.5)
    smooth = 2.0 * d * jnp.sum(rule.weights * _standing_wave(kappa2, rule.nodes * d, d)[1] ** 2)
    closed = 0.5 * d * sinc**2 + cos * (0.5 * d * cos - sinc) / jnp.where(slow, 1.0, kappa2)
    return 0.5 * d * (cos**2 + kappa2 * sinc**2) + cos * sinc, jnp.where(slow, smooth, closed)


def _boundary_condition(metal, slab, nu, kappa2, d, even):
    r"""TM matching condition at $z = d/2$ for modes of even or odd parity with permittivities `metal` and `slab`.

    With both permittivities set to 1 it is the TE condition of the opposite parity.
    """
    cos, sinc = _standing_wave(kappa2, 0.5 * d, d)
    return jnp.where(even, metal * cos + slab * nu * sinc, metal * kappa2 * sinc - slab * nu * cos)


def _check_polarization(pol: str) -> None:
    if pol not in ("TM", "TE"):
        raise ValueError(f"Unknown polarization {pol!r}; expected 'TM' or 'TE'.")


def _permittivities(omega, q, omega_eff, g, omega_p, c, eps_inf):
    r"""$\epsilon_p(\omega)$, $\xi(\omega)$, $\kappa^2$ in the insulator, and the decay rate $\nu$ in the metal."""
    metal = 1.0 - (omega_p / omega) ** 2
    slab = eps_inf + g * g / (omega_eff * omega_eff - omega * omega)
    photon2 = (omega / c) ** 2
    return metal, slab, photon2 * slab - q * q, jnp.sqrt(jnp.maximum(q * q - photon2 * metal, 1e-30))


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
    r"""Evaluate the matching condition of a guided mode, which vanishes at its frequency for $c_s = 0$.

    Matches the fields at $z = \pm d/2$ for insulator permittivity
    $\xi(\omega) = \epsilon_\infty + g^2 / (\omega_{\mathrm{eff}}^2 - \omega^2)$
    and Drude metallic permittivity $\epsilon_p(\omega) = 1 - \omega_p^2 / \omega^2$:

    - `pol="TM", parity=+1`: $\epsilon_p \cos(\kappa d/2) + \xi \nu \sin(\kappa d/2)/\kappa = 0$
    - `pol="TM", parity=-1`: $\epsilon_p \kappa \sin(\kappa d/2) - \xi \nu \cos(\kappa d/2) = 0$
    - `pol="TE", parity=+1`: $\kappa \sin(\kappa d/2) - \nu \cos(\kappa d/2) = 0$
    - `pol="TE", parity=-1`: $\cos(\kappa d/2) + \nu \sin(\kappa d/2)/\kappa = 0$

    where $\kappa^2 = (\omega/c)^2 \xi(\omega) - q^2$ and
    $\nu = \sqrt{q^2 - (\omega/c)^2 \epsilon_p(\omega)} > 0$. The left-hand sides are smooth
    functions of $\kappa^2$ across $\kappa^2 = 0$. For imaginary $\kappa = i\tilde{\kappa}$
    they are multiplied by $e^{-\tilde{\kappa} d / 2}$ to avoid overflow at large in-plane
    momentum $q$, so the returned value has a kink at $\kappa^2 = 0$.

    The TM conditions are Eqs. (C26) and (C27). For TE modes, continuity of
    $u_y$ and $\partial_z u_y$ at $z = \pm d/2$ gives
    $\kappa \tan(\kappa d/2) = \nu$ ($P=+$) and
    $\kappa \cot(\kappa d/2) = -\nu$ ($P=-$). Eqs. (C36) and (C37) of
    arXiv:2003.13695v3 print the ratio $\nu/\kappa$ inverted, with the opposite
    sign. The conditions used here make the TM and TE branches of equal parity
    degenerate at $q = 0$, as isotropy in the plane requires and as Fig. 6 shows.
    """
    _check_polarization(pol)
    metal, slab, kappa2, nu = _permittivities(omega, q, omega_eff, g, omega_p, c, eps_inf)
    if pol == "TE":
        return _boundary_condition(1.0, 1.0, nu, kappa2, L_cavity, parity != 1)
    return _boundary_condition(metal, slab, nu, kappa2, L_cavity, parity == 1)


# The modes of Table I besides RTM_n and RTE_n, as (upper bulk branch, polarization, n); see `_guided_modes`.
_NAMED_MODES = {
    "as1": (False, "TM", -1),
    "ss": (True, "TM", 0),
    "as2": (True, "TM", -1),
    "tm1": (True, "TM", 1),
    "tm2": (True, "TM", 2),
    "te0": (True, "TE", 0),
    "te1": (True, "TE", 1),
}


def _momentum_at(params, r_eff, omega2, upper):
    r"""Squared wavevector at which a bulk branch reaches the squared frequency `omega2`.

    It is negative if the upper branch starts above this frequency, and very large if the lower
    branch stays below it.
    """
    # Both branches solve a K^2 - b K + p = 0, and the upper branch is the smaller root.
    photon, phonon = params.c**2 * (omega2 - r_eff), params.eps_inf * params.c_s**2 * omega2
    a, b = (params.c * params.c_s) ** 2, photon + phonon
    p = omega2 * (params.eps_inf * (omega2 - r_eff) - params.g**2)
    discriminant = (photon - phonon) ** 2 + 4.0 * a * params.g**2 * omega2
    # The roots without cancellation are +-large / a and +-p / large with the sign of b.
    large = jnp.maximum(0.5 * (jnp.abs(b) + jnp.sqrt(discriminant)), 1e-30)
    far, near = large / jnp.maximum(a, 1e-30), p / large
    return jnp.where(b > 0.0, jnp.where(upper, near, far), jnp.where(upper, -far, -near))


@jax.jit
def _solve_guided_modes(params, r_eff, d, q, upper, te, n):
    """`_guided_modes` for the modes with the entries `upper`, `te` (polarization) and `n`."""
    c2, plasma2 = params.c**2, params.omega_p**2

    def frequency(upper, te, n, q):
        # At q = 0 the TM condition also vanishes at the light line, which is not a mode.
        q2 = jnp.maximum(q * q, 1e-30)
        # The TE condition is the TM condition of the opposite parity.
        even = (n % 2 == 0) != te

        def branch(K):
            omega_lower, omega_upper, _ = _bulk_branches(params, r_eff, jnp.sqrt(K))
            return jnp.where(upper, omega_upper, omega_lower)

        def mismatch(K, above_plasma2):
            metal, slab = jnp.where(te, 1.0, above_plasma2), jnp.where(te, 1.0, c2 * K)
            nu = jnp.sqrt(jnp.maximum(q2 - above_plasma2 / c2, 0.0))
            return _boundary_condition(metal, slab, nu, K - q2, d, even)

        def residual(K):
            return mismatch(K, branch(K) ** 2 - plasma2)

        first = jnp.where(te, n, n - 1)
        # The offset excludes kappa = 0, where the odd TM condition vanishes at q = 0.
        lower_end = jnp.where(first < 0, 0.0, q2 + ((first + 1e-8) * jnp.pi / d) ** 2)
        upper_end = q2 + ((n + 1) * jnp.pi / d) ** 2
        light_line = _momentum_at(params, r_eff, plasma2 + c2 * q2, upper)
        end_value = jnp.where(upper_end < light_line, residual(upper_end), mismatch(light_line, c2 * q2))
        upper_end = jnp.minimum(upper_end, light_line)
        K, _, _ = solvers.bracketed(residual, lower_end, upper_end, f_upper=end_value)
        return jnp.where(lower_end <= upper_end, branch(K), jnp.nan)

    at_each_q = jax.vmap(frequency, (None, None, None, 0))
    return jax.vmap(at_each_q, (0, 0, 0, None))(upper, te, n, q)


def _guided_modes(params, r_eff, d, q, modes):
    r"""Frequencies of `modes` at the momenta `q`, shape `(len(modes), len(q))`, NaN where a mode does not exist.

    A mode is given by a bulk branch (`True` for the upper one), its polarization, and an index $n$
    of parity $(-1)^n$. Inside the slab it is a standing wave of this branch with squared wavevector
    $K = q^2 + \kappa^2$, for which $\xi = c^2 K/\omega^2$. As functions of $K$, the TE conditions of
    `cavity_dispersion_residual` and the TM conditions times $\omega^2$ have no poles. They have one
    root with $n < \kappa d/\pi < n + 1$ (TE) or $n - 1 < \kappa d/\pi < n + 1$ (TM). The TM modes with
    $n \le 0$ can be bound to the surfaces, with imaginary $\kappa$, so their interval starts at
    $K = 0$: $n = 0$ gives $\mathrm{RTM}_0$ and SS, and $n = -1$ gives $\mathrm{AS}_1$ and
    $\mathrm{AS}_2$. The interval ends at the light line of the metal,
    $\omega^2 = \omega_p^2 + c^2 q^2$, if the branch reaches it before.
    """
    upper, pol, n = map(np.array, zip(*modes))
    return _solve_guided_modes(params, r_eff, jnp.asarray(d), q, upper, pol == "TE", n)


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
    r"""Compute cavity polariton branches of the heterostructure for in-plane momenta `k_par`.

    Parameters
    ----------
    params : FerroelectricParams
        Model parameters.
    k_par : Array
        1D array of in-plane wavevector magnitudes $q = |\mathbf{q}|$.
    n_z : int or Array
        Non-negative transverse branch index (or 1D array of indices) following
        the `2003.13695` resonant labeling: `n_z = 0, 2, 4, ...` are even-parity
        ($P = +$) modes ($\mathrm{RTM}_{2m}$ / $\mathrm{RTE}_{2m}$) and
        `n_z = 1, 3, 5, ...` are odd-parity ($P = -$) modes ($\mathrm{RTM}_{2m+1}$
        / $\mathrm{RTE}_{2m+1}$).
    omega_eff : float or Array, optional
        Effective soft-mode frequency $\tilde{\omega}_0$ (defaults to $\sqrt{r}$).
    L_cavity : float or Array, optional
        Insulator slab thickness $d$ (default `1.0`).
    pol : {'TM', 'TE'}, optional
        Transverse polarization sector (default `"TM"`).
    parity : {1, -1, None}, optional
        Explicit parity override; if `None`, inferred from `n_z % 2`.

    Returns
    -------
    PolaritonDispersion
        Lower polariton branch(es) $\mathrm{RTM}_n$ or $\mathrm{RTE}_n$, upper branch(es)
        $\mathrm{TM}_n$ ($\mathrm{TM}_0$ is the surface mode SS) or $\mathrm{TE}_n$ of the same
        index, and the longitudinal optical frequency $\Omega^\parallel$. An entry is NaN
        where the mode does not exist below the light line of the metal. See
        `cavity_band_structure` for the approximation at $c_s \ne 0$.
    """
    _check_polarization(pol)
    q = jnp.atleast_1d(jnp.asarray(k_par, float))
    r_eff = _squared_soft_mode(params, omega_eff)
    n = np.asarray(n_z)
    if parity is not None:
        n = n - n % 2 + (parity == -1)
    lower, upper = (
        _guided_modes(params, r_eff, L_cavity, q, [(is_upper, pol, i) for i in n.ravel()]).reshape(*n.shape, -1)
        for is_upper in (False, True)
    )
    longitudinal = _bulk_branches(params, r_eff, q)[2]
    return PolaritonDispersion(momenta=q, lower=lower, upper=upper, longitudinal=longitudinal)


def cavity_band_structure(
    params: FerroelectricParams,
    q_grid: jax.Array,
    *,
    L_cavity: jax.Array | float = 1.0,
    omega_eff: jax.Array | float | None = None,
    n_res_per_parity: int = 3,
) -> CavityBandStructure:
    r"""Compute the cavity polariton bands of `arXiv:2003.13695` Fig. 6.

    Solves the TM, TE, surface and longitudinal branches on the 1D array `q_grid`, with
    `n_res_per_parity` resonant branches for each polarization and parity. An entry is NaN
    where the mode does not exist below the light line of the metal.

    For $c_s \ne 0$, which the paper does not consider, each mode is a standing wave of one
    bulk branch. Further waves of the same frequency are neglected. Their amplitudes would
    need an additional boundary condition for the phonon field.
    """
    q = jnp.asarray(q_grid, float)
    r_eff = _squared_soft_mode(params, omega_eff)
    n = 2 * n_res_per_parity
    resonant = [(False, pol, i) for pol in ("TM", "TE") for i in range(n)]
    omega = _guided_modes(params, r_eff, L_cavity, q, [*resonant, *_NAMED_MODES.values()])
    bulk_lower, bulk_upper, longitudinal = _bulk_branches(params, r_eff, q)
    return CavityBandStructure(
        q=q,
        rtm_even=omega[0:n:2],
        rtm_odd=omega[1:n:2],
        rte_even=omega[n : 2 * n : 2],
        rte_odd=omega[n + 1 : 2 * n : 2],
        **dict(zip(_NAMED_MODES, omega[2 * n :])),
        longitudinal=longitudinal,
        bulk_lower=bulk_lower,
        bulk_upper=bulk_upper,
    )


# ---------------------------------------------------------------------------
# Spatial mode profiles (Table II, Figs. 9–11)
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
    r"""Evaluate the normalized spatial mode profile `(in_plane, out_of_plane)` on `z`.

    Follows Table II of `arXiv:2003.13695`, normalized to
    $\int_{-\infty}^\infty |\mathbf{u}^\perp_\eta(z)|^2 dz = 1$:

    - For `pol="TM"`: returns `([u^perp(z)]_x, [i u^perp(z)]_z)` (both real,
      the in-plane and out-of-plane curves of Figs. 9 and 11).
    - For `pol="TE"`: returns `([u^perp(z)]_y, zeros_like(z))` (matching
      Fig. 10).
    """
    _check_polarization(pol)
    z, omega, q, d = map(jnp.asarray, (z, omega, q, L_cavity))
    _, _, kappa2, nu = _permittivities(omega, q, omega_eff, g, omega_p, c, eps_inf)
    even = parity == 1
    # Amplitudes of the in-plane and the out-of-plane component in the slab. In the metal, transversality gives
    # i u_z = -sgn(z) (q / nu) u_x.
    if pol == "TE":
        along, across, outward = 1.0, 0.0, 0.0
    else:
        along, across = (1.0, q) if even else (jnp.abs(kappa2), jnp.where(kappa2 > 0.0, -q, q))
        outward = q / nu

    def inside(z):
        cos, sinc = _standing_wave(kappa2, z, d)
        return (along * cos, across * sinc) if even else (along * sinc, across * cos)

    cos_norm, sinc_norm = _standing_wave_norms(kappa2, d)
    in_plane_norm, out_of_plane_norm = (cos_norm, sinc_norm) if even else (sinc_norm, cos_norm)
    slab_norm = along**2 * in_plane_norm + across**2 * out_of_plane_norm
    metal_norm = inside(0.5 * d)[0] ** 2 * (1.0 + outward**2) / nu

    face = jnp.clip(z, -0.5 * d, 0.5 * d)
    in_plane, out_of_plane = inside(face)
    in_plane = in_plane * jnp.exp(-nu * jnp.abs(z - face))
    out_of_plane = jnp.where(jnp.abs(z) <= 0.5 * d, out_of_plane, -jnp.sign(z) * outward * in_plane)
    norm = jnp.sqrt(slab_norm + metal_norm)
    return in_plane / norm, out_of_plane / norm


# ---------------------------------------------------------------------------
# Lossy-cavity Drude complex eigenvalue & self-energy (Sec. III.B.4, App. D, Fig. 7)
# ---------------------------------------------------------------------------


def _lossy_rtm0_residual(z, om0, gam, d, g, wp, c, eps_inf):
    xi = eps_inf + (g * g) / (om0 * om0 - z * z)
    k = (z / c) * jnp.sqrt(xi)
    rad = jnp.sqrt((wp * wp) / (z * z + 1j * z * gam) - 1.0)
    return z * xi * jnp.sin(0.5 * k * d) - k * rad * jnp.cos(0.5 * k * d)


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

    using `gaussianx.solvers.newton` on the complex unknown $\omega$ (pure JAX,
    differentiable and `jax.jit`-compatible). The phonon dispersion $c_s$ is not included.
    """
    om0, gam, d = map(jnp.asarray, (omega_bare, gamma, L_cavity))
    lossless = _guided_modes(
        copy.replace(params, c_s=jnp.zeros_like(params.c_s)), om0 * om0, d, jnp.zeros(1), [(False, "TM", 0)]
    )[0, 0]
    if w_init is None:
        z0 = lossless * (1.0 - 0.05j * gam / jnp.maximum(params.omega_p, 1.0))
    else:
        z0 = jnp.asarray(w_init, dtype=jnp.result_type(om0, 1j))
    omega, _, residual = solvers.newton(
        _lossy_rtm0_residual, z0, om0, gam, d, params.g, params.omega_p, params.c, params.eps_inf,
        atol=atol, max_steps=max_steps,
    )
    return CavityLossResult(omega=omega, omega_lossless=lossless, self_energy=omega - lossless, residual=residual)


# ---------------------------------------------------------------------------
# Variational Gaussian free energy & self-consistent solvers (Sec. IV, App. G)
# ---------------------------------------------------------------------------


def _as_parameters(params, *values):
    """The values as arrays in the precision of the parameters; `None` stays `None`."""
    return jax.tree.map(lambda x: jnp.asarray(x, params.r.dtype), values)


def _branch_sums(params, r_eff, T, k, measure, lower_weight, upper_weight):
    r"""$f_0(r_{\mathrm{eff}})$ and $\sigma^2(r_{\mathrm{eff}})$ of the bulk branches, summed over `k` with `measure` times the weights."""
    weights = (lower_weight, upper_weight, float(params.include_longitudinal))
    r_eff = jnp.maximum(r_eff, 1e-15)  # the variance diverges at 0 for c_s = 0

    def free_energy(r_eff):
        return sum(
            jnp.sum(measure * weight * bosons.mode_free_energy(params.hbar * omega, 1.0 / T))
            for weight, omega in zip(weights, _bulk_branches(params, r_eff, k))
        )

    if params.weight_mode == "hf":
        f0, slope = jax.jvp(free_energy, (r_eff,), (jnp.ones_like(r_eff),))
        return f0, 2.0 * slope / params.mass
    if params.weight_mode != "ashida_zeta":
        raise ValueError(f"Unknown weight_mode {params.weight_mode!r}; expected 'hf' or 'ashida_zeta'.")

    phonon2 = r_eff + (params.c_s * k) ** 2
    variance = sum(
        measure * weight * bosons.thermal_variance(params.hbar * omega / T)
        / (1.0 + ((phonon2 - omega**2) / params.g**2) ** 2)
        for weight, omega in zip(weights, _bulk_branches(params, r_eff, k))
    )  # fmt: skip
    return free_energy(r_eff), params.hbar / (2.0 * params.mass) * jnp.sum(variance / jnp.sqrt(phonon2))


def _bulk_sums(params, r_eff, T):
    r"""Per-cell bulk free energy $f_0(r_{\mathrm{eff}})$ and variance $\sigma^2(r_{\mathrm{eff}})$."""
    rule = quadrature.QuadratureGrid.log_gauss_legendre(params.n_k_bulk, 0.0, 1.0, shift=-0.002)
    k = params.lambda_c * rule.nodes
    measure = params.unit_cell_volume * params.lambda_c * rule.weights * k**2 / (2.0 * jnp.pi**2)
    return _branch_sums(params, r_eff, T, k, measure, 2.0, 2.0)


def _slab_sums(params, r_eff, T, d):
    r"""Standing-wave estimate of the slab $(f_0, \sigma^2)$ per unit cell.

    This is not the eigenmode sum of Appendix G. Each bulk branch of Eq. (21) is
    evaluated at $k_z^{(n)} = (n + 1/2)\pi/d$ and in-plane momentum
    $q \le \sqrt{\Lambda_c^2 - k_z^2}$ (Gauss–Legendre nodes), and weighted by
    the fraction of the mode energy inside the insulator,

    $$
    I_2(\omega, q, k_z) = \frac{n_{\mathrm{I}}}{n_{\mathrm{I}} + w_{\mathrm{M}}\,n_{\mathrm{M}}},
    \qquad w_{\mathrm{M}} = 1 + \omega_p^2/\omega^2 \ (\texttt{"drude"}) \ \text{or} \ 1 \ (\texttt{"l2"}),
    $$

    where $n_{\mathrm{I}}$ and $n_{\mathrm{M}}$ are the squared mode norms in the
    insulator and the metal. $n_{\mathrm{I}}$ is averaged over the phase of the
    standing wave, and the boundary amplitude in $n_{\mathrm{M}}$ is fixed by the
    matching conditions at the standing-wave $k_z$ instead of the exact root. Modes
    above the metal light line and the longitudinal branch get weight 1. Both
    polarizations of the upper branch use the TE weight. The surface branches ($\mathrm{RTM}_0$,
    SS, AS) are not treated separately. As $d \to \infty$ the weights tend to 1
    and the sum tends to the bulk integral (a $k_z$ quadrature replaces the
    discrete sum once it would need more than `n_kz_max` terms).
    """
    if params.norm_mode not in ("drude", "l2"):
        raise ValueError(f"Unknown norm_mode {params.norm_mode!r}; expected 'drude' or 'l2'.")
    cutoff, n = params.lambda_c, params.n_kz_max
    angles = quadrature.QuadratureGrid.log_gauss_legendre(n, 0.0, 0.5 * math.pi, shift=-0.002)
    standing = (jnp.arange(n) + 0.5) * jnp.pi / d
    discrete = cutoff * d / jnp.pi <= n
    kz = jnp.where(discrete, standing, cutoff * jnp.sin(angles.nodes))[:, None]
    dkz = jnp.where(discrete, jnp.pi / d, cutoff * jnp.cos(angles.nodes) * angles.weights)[:, None]
    fractions = quadrature.QuadratureGrid.log_gauss_legendre(params.n_q, 0.0, 1.0, shift=-0.004)
    below = kz < cutoff
    q_max = jnp.where(below, jnp.sqrt(jnp.where(below, cutoff**2 - kz**2, 1.0)), 0.0)
    q = q_max * fractions.nodes
    # v (dk_z / pi) (q dq / 2 pi), which vanishes for k_z above the cutoff.
    measure = params.unit_cell_volume * dkz * q * q_max * fractions.weights / (2.0 * jnp.pi**2)
    k = jnp.sqrt(q**2 + kz**2)
    lower, upper, _ = _bulk_branches(params, r_eff, k)

    def insulator_share(omega, pol):
        # The matching condition at k_z fixes the squared boundary amplitude to a^2 / (a^2 + b^2).
        plasma = (params.omega_p / jnp.maximum(omega, 1e-14)) ** 2
        nu2 = q**2 + (omega / params.c) ** 2 * (plasma - 1.0)
        nu = jnp.sqrt(jnp.maximum(nu2, 1e-12))
        if pol == "TE":
            a, b, slab, metal = kz, nu, 1.0, 1.0
        else:
            permittivity = (params.c * k / jnp.maximum(omega, 1e-14)) ** 2
            a, b = permittivity * nu, (1.0 - plasma) * kz
            slab, metal = 1.0 + (q / kz) ** 2, 1.0 + (q / nu) ** 2
        slab = 0.5 * d * slab
        metal = metal * a**2 / (a**2 + b**2) / nu
        if params.norm_mode == "drude":
            metal = metal * (1.0 + plasma)
        return jnp.where(nu2 > 1e-12, slab / (slab + metal), 1.0)

    lower_weight = insulator_share(lower, "TM") + insulator_share(lower, "TE")
    return _branch_sums(params, r_eff, T, k, measure, lower_weight, 2.0 * insulator_share(upper, "TE"))


def _slab_variance_quadrature(r_eff, params, T, d):
    rule = quadrature.QuadratureGrid.gauss_legendre(32, 0.0, 1.0)
    log_r = jnp.log(jnp.maximum(r_eff, 1e-15))
    points = jnp.exp(rule.nodes * log_r)
    variances = jax.vmap(lambda r: _slab_sums(params, r, T, d)[1])(points)
    return log_r * jnp.sum(rule.weights * points * variances)


@jax.custom_jvp
def _slab_variance_integral(r_eff, params, T, d):
    r"""$\int_1^{r_{\mathrm{eff}}} \sigma^2(u)\,du$ in the slab by quadrature in $\ln u$, with the exact derivative $\sigma^2(r_{\mathrm{eff}})$."""
    return _slab_variance_quadrature(r_eff, params, T, d)


@_slab_variance_integral.defjvp
def _slab_variance_integral_jvp(primals, tangents):
    (r_eff, *rest), (dr_eff, *drest) = primals, tangents
    integral, change = jax.jvp(lambda *others: _slab_variance_quadrature(r_eff, *others), rest, drest)
    params, T, d = rest
    return integral, change + _slab_sums(params, r_eff, T, d)[1] * dr_eff


@jax.jit
def fluctuation_variance(
    params: FerroelectricParams,
    r_eff: jax.Array | float,
    T: jax.Array | float,
    L_cavity: jax.Array | float | None = None,
) -> jax.Array:
    r"""Evaluate phonon fluctuation variance $\sigma^2 = \langle\delta\hat{\boldsymbol{\phi}}^2\rangle_{\mathrm{eff}}$."""
    r_eff, T, L_cavity = _as_parameters(params, r_eff, T, L_cavity)
    return (_bulk_sums(params, r_eff, T) if L_cavity is None else _slab_sums(params, r_eff, T, L_cavity))[1]


@jax.jit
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

    where $U_{\mathrm{wick}} = U(P_0^2 + \sigma^2)^2$ for `wick_mode="spherical"`
    and $U_{\mathrm{wick}} = U(P_0^4 + 6 P_0^2 \sigma^2 + 3\sigma^4)$ for
    `wick_mode="uniaxial"`.

    The insulator weights of the slab depend on $r_{\mathrm{eff}}$, so the sum over its modes
    is not the potential of $\sigma^2$. The slab therefore uses
    $f_0(r_{\mathrm{eff}}) = f_0^{\mathrm{sum}}(1) + \frac{M}{2} \int_1^{r_{\mathrm{eff}}} \sigma^2(u)\,du$,
    which satisfies $\partial f_0/\partial r_{\mathrm{eff}} = \frac{M}{2}\sigma^2$ and tends to the bulk
    $f_0$ as $d \to \infty$. The result is differentiable in all arguments.
    """
    r_eff, P0, T, L_cavity = _as_parameters(params, r_eff, P0, T, L_cavity)
    if L_cavity is None:
        f0, variance = _bulk_sums(params, r_eff, T)
    else:
        variance = _slab_sums(params, r_eff, T, L_cavity)[1]
        f0 = _slab_sums(params, jnp.ones_like(r_eff), T, L_cavity)[0]
        f0 += 0.5 * params.mass * _slab_variance_integral(r_eff, params, T, L_cavity)

    if params.wick_mode == "spherical":
        quartic = (P0**2 + variance) ** 2
    elif params.wick_mode == "uniaxial":
        quartic = P0**4 + 6.0 * P0**2 * variance + 3.0 * variance**2
    else:
        raise ValueError(f"Unknown wick_mode {params.wick_mode!r}; expected 'spherical' or 'uniaxial'.")
    quadratic = 0.5 * params.mass * ((params.r - r_eff) * variance + params.r * P0**2)
    return f0 + quadratic + params.U * quartic


@jax.jit
def solve_ferroelectric_self_consistent(
    params: FerroelectricParams,
    T: jax.Array | float,
    L_cavity: jax.Array | float | None = None,
    *,
    r_eff_min: float = 1e-9,
    r_eff_max: float = 200.0,
    xtol: float = 1e-12,
) -> CavityFerroelectricState:
    r"""Solve the finite-$T$ self-consistent Gaussian variational equations for PE and FE branches.

    Solves both the paraelectric ($P_0 = 0$) and ferroelectric ($P_0 > 0$)
    stationarity conditions using `gaussianx.solvers.bracketed`, compares
    $f_v(P_0 = 0)$ against $f_v(P_0 > 0)$ to select the global thermodynamic
    minimum, and evaluates the stationarity residual with `jax.grad`.
    """
    T, L_cavity, r_min, r_max = _as_parameters(params, T, L_cavity, r_eff_min, r_eff_max)
    spherical = params.wick_mode == "spherical"

    def variance(r_eff):
        return fluctuation_variance(params, r_eff, T, L_cavity)

    def energy(r_eff, P0):
        return variational_free_energy(params, r_eff, P0, T, L_cavity)

    # Paraelectric branch: r_eff = r + coupling * sigma^2(r_eff). The gap increases with r_eff,
    # because sigma^2 decreases. A lower value of at most 0 keeps the unused root finite.
    coupling = (4.0 if spherical else 12.0) * params.U / params.mass

    def gap(r_eff):
        return r_eff - params.r - coupling * variance(r_eff)

    r_high = jnp.maximum(r_max, jnp.abs(params.r) + 50.0)
    _, r_high, _ = solvers.expand_bracket(gap, r_min, r_high, direction="right", max_expansions=12)
    lowest = gap(r_min)
    r_root, _, _ = solvers.bracketed(gap, r_min, r_high, xtol=xtol, f_lower=jnp.minimum(lowest, 0.0))
    r_pe = jnp.where(lowest < 0.0, r_root, r_min)
    f_pe = energy(r_pe, 0.0)

    if spherical:
        # The soft mode stays at r_eff -> 0+, and dF/dP0 = 0 gives P0^2 = -M r / (4 U) - sigma^2.
        r_fe = r_min
        P0_squared = -params.mass * params.r / jnp.maximum(4.0 * params.U, 1e-30) - variance(r_min)
        exists = (params.U > 0.0) & (P0_squared > 0.0)
    else:
        # dF/dP0 = 0 and dF/dr_eff = 0 give P0^2 = M r_eff / (8 U) and one equation for r_eff. The
        # ferroelectric minimum is the larger of its two roots, above the turning point.
        def condition(r_eff):
            return 0.5 * r_eff + params.r + coupling * variance(r_eff)

        r_high = jnp.maximum(r_max, 4.0 * jnp.abs(params.r) + 20.0)
        r_turn, _, _ = solvers.minimum(condition, r_min, r_high, xtol=1e-9, max_steps=80)
        lowest = condition(r_turn)
        r_root, _, _ = solvers.bracketed(condition, r_turn, r_high, xtol=xtol, f_lower=jnp.minimum(lowest, 0.0))
        exists = (params.U > 0.0) & (lowest < 0.0)
        r_fe = jnp.where(exists, r_root, r_min)
        P0_squared = params.mass * r_fe / jnp.maximum(8.0 * params.U, 1e-30)
    P0_fe = jnp.where(exists, jnp.sqrt(jnp.where(exists, P0_squared, 1.0)), 0.0)
    f_fe = jnp.where(exists, energy(r_fe, P0_fe), jnp.inf)

    ordered = f_fe < f_pe
    r_opt, P0_opt = jnp.where(ordered, r_fe, r_pe), jnp.where(ordered, P0_fe, 0.0)
    slope_r, slope_P0 = jnp.abs(jnp.stack(jax.grad(energy, argnums=(0, 1))(r_opt, P0_opt)))
    # The ordered spherical state lies on the boundary r_eff -> 0+, where dF/dr_eff need not vanish.
    residual = jnp.where(ordered & spherical, slope_P0, jnp.maximum(slope_r, slope_P0))
    return CavityFerroelectricState(
        omega_eff=jnp.sqrt(r_opt),
        r_eff=r_opt,
        P0=P0_opt,
        free_energy=jnp.where(ordered, f_fe, f_pe),
        fluctuation=variance(r_opt),
        free_energy_pe=f_pe,
        free_energy_fe=f_fe,
        is_ferroelectric=ordered,
        residual=residual,
    )


def _order_criterion(params, T, L_cavity, r_eff_min):
    r"""Function that is negative in the ferroelectric phase and positive in the paraelectric phase.

    The continuous transition of the spherical mode softens at $r + (4U/M)\sigma^2(r_{\mathrm{eff}} \to 0^+) = 0$.
    The first-order transition of the uniaxial mode compares the free energies of the two branches.
    """
    if params.wick_mode == "spherical":
        return params.r + (4.0 * params.U / params.mass) * fluctuation_variance(params, r_eff_min, T, L_cavity)
    state = solve_ferroelectric_self_consistent(params, T, L_cavity, r_eff_min=r_eff_min)
    difference = state.free_energy_fe - state.free_energy_pe
    return jnp.where(jnp.isfinite(difference), difference, 1.0)


def _critical_root(criterion, lower, upper, direction, xtol):
    lower, upper, _ = solvers.expand_bracket(criterion, lower, upper, direction=direction, max_expansions=10)
    return solvers.bracketed(criterion, lower, upper, xtol=xtol, max_steps=80)[0]


def _phase_point(params, T, L_cavity, r_eff_min, T_c):
    """The point at the critical temperature `T_c`, with the state of `params` at the temperature `T`."""
    return FerroelectricPhasePoint(
        T_c=T_c,
        r_c=params.r,
        L_cavity=jnp.full_like(params.r, jnp.inf) if L_cavity is None else L_cavity,
        g=params.g,
        omega_p=params.omega_p,
        state=solve_ferroelectric_self_consistent(params, T, L_cavity, r_eff_min=r_eff_min),
        order=2 if params.wick_mode == "spherical" else 1,
    )


@jax.jit
def find_critical_temperature(
    params: FerroelectricParams,
    L_cavity: jax.Array | float | None = None,
    *,
    T_min: float = 1e-3,
    T_max: float = 20.0,
    r_eff_min: float = 1e-9,
    xtol: float = 1e-9,
) -> FerroelectricPhasePoint:
    r"""Locate the ferroelectric critical temperature $T_c(L_{\mathrm{cavity}}, g, \omega_p)$ via `gaussianx.solvers.bracketed`.

    - For `wick_mode="spherical"` (continuous 2nd-order transition): solves
      $r + (4U/M)\sigma^2(r_{\mathrm{eff}}\to 0^+; T_c) = 0$.
    - For `wick_mode="uniaxial"` (first-order HFB crossing): solves
      $f_v^{\mathrm{FE}}(T_c) - f_v^{\mathrm{PE}}(T_c) = 0$.

    `T_c` is NaN if no transition lies above `T_min`.
    """
    L_cavity, T_min, T_max = _as_parameters(params, L_cavity, T_min, T_max)
    T_c = _critical_root(lambda T: _order_criterion(params, T, L_cavity, r_eff_min), T_min, T_max, "right", xtol)
    return _phase_point(params, jnp.where(jnp.isfinite(T_c), T_c, T_min), L_cavity, r_eff_min, T_c)


@jax.jit
def find_critical_tuning(
    params: FerroelectricParams,
    T: jax.Array | float = 1.0,
    L_cavity: jax.Array | float | None = None,
    *,
    r_eff_threshold: float = 1e-9,
) -> FerroelectricPhasePoint:
    r"""Compute the critical bare tuning parameter $r_c(d, \omega_p, U, T)$ at fixed temperature.

    For `wick_mode="spherical"`, $r_c$ is given directly by the exact
    soft-mode condition $r_{\mathrm{eff}}^* \to r_{\mathrm{thr}}$:

    $$
    r_c = r_{\mathrm{thr}} - \frac{4 U}{M}\,\sigma^2(r_{\mathrm{thr}}; T, L_{\mathrm{cavity}}).
    $$

    For `wick_mode="uniaxial"`, locates $f_v^{\mathrm{FE}}(r_c) = f_v^{\mathrm{PE}}(r_c)$
    via `gaussianx.solvers.bracketed`.
    """
    T, L_cavity = _as_parameters(params, T, L_cavity)
    if params.wick_mode == "spherical":
        variance = fluctuation_variance(params, r_eff_threshold, T, L_cavity)
        r_c = r_eff_threshold - (4.0 * params.U / params.mass) * variance
    else:
        variance = fluctuation_variance(params, jnp.maximum(r_eff_threshold, 1e-4), T, L_cavity)
        r_low = -jnp.maximum(30.0 * params.U * variance / params.mass, 10.0)
        r_c = _critical_root(
            lambda r: _order_criterion(copy.replace(params, r=r), T, L_cavity, r_eff_threshold),
            r_low, jnp.ones_like(r_low), "left", 1e-9,
        )  # fmt: skip
    return _phase_point(copy.replace(params, r=r_c), T, L_cavity, r_eff_threshold, T)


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
    "cavity_loss_self_energy",
    "cavity_mode_profile",
    "cavity_polariton_dispersion",
    "find_critical_temperature",
    "find_critical_tuning",
    "fluctuation_variance",
    "solve_ferroelectric_self_consistent",
    "variational_free_energy",
]
