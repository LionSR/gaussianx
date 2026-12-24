r"""Phonon polaritons of a dipolar insulator between two metals, and its cavity-enhanced ferroelectricity.

Model of Ashida et al., `arXiv:2003.13695`. The insulator fills the slab $|z| < d/2$ between two Drude metals of
plasma frequency $\omega_p$. Its optical phonon $\hat{\boldsymbol\phi}$ couples with strength $g$ to light. In units
with $c = \hbar = k_B = 1$ and unit phonon mass, the energy of the phonons is

$$
\int_{|z| < d/2} \frac{\mathrm{d}^3 r}{v} \Bigl[ \frac{1}{2} \hat{\boldsymbol\pi}^2
+ \frac{r}{2} \hat{\boldsymbol\phi}^2 + U (\hat{\boldsymbol\phi} \cdot \hat{\boldsymbol\phi})^2 \Bigr].
$$

For $U = 0$ the phonon has the frequency $\Omega = \sqrt{r}$, and the normal modes are polaritons in media with the
permittivities

$$
\xi(\omega) = 1 + \frac{g^2}{\Omega^2 - \omega^2}, \qquad \epsilon_p(\omega) = 1 - \frac{\omega_p^2}{\omega^2}
$$

of the insulator and the metals. `bulk_polaritons`, `guided_modes`, `mode_profile` and `lossy_soft_mode` solve this
quadratic theory exactly.

For $U > 0$ the paper takes the thermal state of the quadratic theory with $r$ replaced by $r_{\mathrm{eff}}$ and
minimizes the variational free energy, per unit cell

$$
f_v(r_{\mathrm{eff}}) = f_0(r_{\mathrm{eff}}) + \frac{r - r_{\mathrm{eff}}}{2}\, \sigma^2(r_{\mathrm{eff}})
+ U \sigma^4(r_{\mathrm{eff}}), \qquad
\sigma^2 = \langle \hat{\boldsymbol\phi}^2 \rangle = 2 \frac{\partial f_0}{\partial r_{\mathrm{eff}}} .
$$

The last term factorizes $\langle (\hat{\boldsymbol\phi} \cdot \hat{\boldsymbol\phi})^2 \rangle$ into $\sigma^4$.
This is exact for infinitely many phonon components and omits the exchange terms of the three components.

The minimum satisfies $r_{\mathrm{eff}} = r + 4 U \sigma^2(r_{\mathrm{eff}})$, and the insulator becomes ferroelectric
where it reaches $r_{\mathrm{eff}} = 0$. For $T > 0$ it only approaches zero. The phonon has no dispersion, so for
$r_{\mathrm{eff}} \to 0$ every mode of the lower branch has $\omega^2 \propto r_{\mathrm{eff}}$ and adds
$T / r_{\mathrm{eff}}$ to $\sigma^2$.

In the bulk, $f_0$ sums the polariton branches. In the slab, `phonon_variance` does **not** sum the guided modes as
Appendix G of the paper does. It takes the bulk branches at the wavenumbers $k_z = (n + 1/2) \pi / d$ of standing waves
and weights each mode by the fraction of its energy inside the insulator. This estimate has the correct bulk limit and
the published trends (thinner slabs and larger $\omega_p$ favor the ferroelectric phase), but other phase boundaries.

These trends come from the weights, which vanish as $\omega^2$, so the estimate of $\sigma^2$ stays finite at
$r_{\mathrm{eff}} = 0$. The guided modes of the lower branch add $T / r_{\mathrm{eff}}$ each, whatever $d$ and
$\omega_p$ are, and their number per unit cell tends to that of the bulk for $\Lambda_c d \gg 1$. `arXiv:2301.01884`
(Sec. IV) attributes the enhancement found in the paper to a cutoff on the number of modes instead of their wavevector.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
import math
import re

import jax
from jax import Array
import jax.numpy as jnp
import numpy as np

from .. import quadrature, solvers
from ..gaussian import bosons
from ..results import SolveResult


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class FerroelectricParams:
    r"""Dipolar insulator, in the bulk or in a slab between two metals.

    The defaults are the parameters of Fig. 8 of `arXiv:2003.13695` at $d = 1$, except for $r$. The paper does not give
    the volume $v$ of a unit cell. The default is the Debye value $6 \pi^2 / \Lambda_c^3$ at $\Lambda_c = 100$, for
    which each cell has one wavevector.

    Attributes
    ----------
    g : float or Array
        Coupling $g$ of the phonon to light.
    omega_p : float or Array
        Plasma frequency $\omega_p$ of the metals.
    d : float, Array or None
        Thickness $d$ of the slab, `None` for the bulk.
    r : float or Array
        Coefficient $r$ of $\hat{\boldsymbol\phi}^2 / 2$, which may be negative.
    U : float or Array
        Strength $U$ of the interaction of the phonons.
    T : float or Array
        Temperature.
    cutoff : float or Array
        Largest wavevector $\Lambda_c$ in the sums over the modes.
    cell_volume : float or Array
        Volume $v$ of a unit cell.
    n_q : int
        Number of in-plane momenta in the sums over the modes of a slab.
    """

    g: Array | float = 3.5
    omega_p: Array | float = 5.0
    d: Array | float | None = 1.0
    r: Array | float = 1.0
    U: Array | float = 1.0
    T: Array | float = 1.0
    cutoff: Array | float = 100.0
    cell_volume: Array | float = 6.0e-6 * math.pi**2
    n_q: int = field(default=40, metadata={"static": True})


# ---------------------------------------------------------------------------
# Quadratic theory
# ---------------------------------------------------------------------------


def bulk_polaritons(k: Array | float, Omega: Array | float, g: Array | float) -> tuple[Array, Array, Array]:
    r"""Frequencies $\omega_-$, $\omega_+$ and $\Omega^\parallel$ of the bulk at the wavevector norm `k`.

    The transverse modes (Eq. (21) of `arXiv:2003.13695`, twofold degenerate) and the longitudinal one (Eq. (23)) have

    $$
    \omega_\pm^2 = \frac{1}{2} \Bigl[ k^2 + \Omega^2 + g^2
    \pm \sqrt{(k^2 - \Omega^2 - g^2)^2 + 4 g^2 k^2} \Bigr], \qquad (\Omega^\parallel)^2 = \Omega^2 + g^2 .
    $$
    """
    longitudinal2 = Omega**2 + g**2
    # Uncoupled branches cross where the discriminant is 0. The derivative 0 of the root is exact for their sum there.
    discriminant = (k**2 - longitudinal2) ** 2 + (2.0 * g * k) ** 2
    split = discriminant > 0.0
    root = jnp.where(split, jnp.sqrt(jnp.where(split, discriminant, 1.0)), 0.0)
    upper = jnp.sqrt(0.5 * (k**2 + longitudinal2 + root))
    lower = k * Omega / upper  # from the product of the squares, without cancellation
    return lower, upper, jnp.sqrt(longitudinal2)


def _standing_wave(kappa2, z, d):
    r"""$\cos\kappa z$ and $\sin(\kappa z)/\kappa$, multiplied by $e^{-|\kappa| d/2}$ if $\kappa$ is imaginary."""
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


def _sector(mode: str) -> tuple[bool, bool, int]:
    """Whether a mode of Table I lies on the upper bulk branch, whether it is TE, and its index $n$."""
    surface = {"SS": (True, False, 0), "AS1": (False, False, -1), "AS2": (True, False, -1)}
    if mode in surface:
        return surface[mode]
    label = re.fullmatch(r"(R?)T([EM])(\d+)", mode)
    if label is None:
        raise ValueError(f"Unknown mode {mode!r}; expected SS, AS1, AS2, or TM, TE, RTM, RTE with an index.")
    resonant, polarization, n = label.groups()
    return not resonant, polarization == "E", int(n)


@jax.jit
def _solve_guided_modes(params, Omega, q, upper, te, n):
    """`guided_modes` for the modes with the entries `upper`, `te` and `n` of `_sector`."""
    d, plasma2 = params.d, params.omega_p**2

    def frequency(upper, te, n, q):
        # At q = 0 the TM condition also vanishes at the light line, which is not a mode.
        q2 = jnp.maximum(q**2, 1e-30)
        # With both permittivities set to 1, the TM condition is the TE condition of the opposite parity.
        even = (n % 2 == 0) != te

        def branch(K):
            lower, higher, _ = bulk_polaritons(jnp.sqrt(K), Omega, params.g)
            return jnp.where(upper, higher, lower)

        def mismatch(K, above_plasma2):
            """TM condition times omega^2, or TE condition, where omega^2 exceeds omega_p^2 by `above_plasma2`."""
            metal, slab = jnp.where(te, 1.0, above_plasma2), jnp.where(te, 1.0, K)
            nu = jnp.sqrt(jnp.maximum(q2 - above_plasma2, 0.0))
            cos, sinc = _standing_wave(K - q2, 0.5 * d, d)
            return jnp.where(even, metal * cos + slab * nu * sinc, metal * (K - q2) * sinc - slab * nu * cos)

        def residual(K):
            return mismatch(K, branch(K) ** 2 - plasma2)

        # The branch meets the light line omega^2 = omega_p^2 + q^2 at omega^2 xi(omega), unless it lies on the other
        # side of the phonon frequency: the lower branch then stays below the light line, the upper one above it.
        light2 = plasma2 + q2
        detuning = light2 - Omega**2
        meets = upper == (detuning > 0.0)
        light_line = light2 * (1.0 - params.g**2 / jnp.where(detuning == 0.0, -1e-30, detuning))
        light_line = jnp.where(meets, light_line, jnp.where(upper, -1.0, jnp.inf))

        first = jnp.where(te, n, n - 1)
        # The offset excludes kappa = 0, where the odd TM condition vanishes at q = 0.
        start = jnp.where(first < 0, 0.0, q2 + ((first + 1e-8) * jnp.pi / d) ** 2)
        end = jnp.minimum(q2 + ((n + 1) * jnp.pi / d) ** 2, light_line)
        end_value = mismatch(end, jnp.where(end < light_line, branch(end) ** 2 - plasma2, q2))
        K, _, _ = solvers.bracketed(residual, start, end, f_upper=end_value)
        return jnp.where(start <= end, branch(K), jnp.nan)

    at_each_q = jax.vmap(frequency, (None, None, None, 0))
    return jax.vmap(at_each_q, (0, 0, 0, None))(upper, te, n, q)


def guided_modes(params: FerroelectricParams, Omega: Array | float, q: Array, modes: Sequence[str]) -> Array:
    r"""Frequencies of the `modes` of the slab at the in-plane momenta `q`, of shape `(len(modes), len(q))`.

    The names are those of Table I of `arXiv:2003.13695`. `"RTM0"`, `"RTM1"`, ... and `"RTE0"`, `"RTE1"`, ... lie on
    the lower bulk branch and `"TM0"`, `"TM1"`, ... and `"TE0"`, `"TE1"`, ... on the upper one. `"SS"` is `"TM0"`, and
    `"AS1"` and `"AS2"` are the antisymmetric surface modes on the lower and on the upper branch. The in-plane field of
    a mode with the index $n$ has the parity $(-1)^n$, and that of the antisymmetric modes is odd. The result is NaN
    where a mode does not exist, because it would lie above the light line $\omega^2 = \omega_p^2 + q^2$ of the metals.

    A mode is a standing wave in the slab with $\kappa^2 = \omega^2 \xi(\omega) - q^2$ and decays in the metals at the
    rate $\nu = \sqrt{q^2 - \omega^2 \epsilon_p(\omega)}$. Matching the fields at $z = \pm d/2$ gives

    - TM, even: $\epsilon_p \kappa \cos(\kappa d/2) + \xi \nu \sin(\kappa d/2) = 0$ (Eq. (C26)),
    - TM, odd: $\epsilon_p \kappa \sin(\kappa d/2) - \xi \nu \cos(\kappa d/2) = 0$ (Eq. (C27)),
    - TE, even: $\kappa \sin(\kappa d/2) - \nu \cos(\kappa d/2) = 0$,
    - TE, odd: $\kappa \cos(\kappa d/2) + \nu \sin(\kappa d/2) = 0$.

    The TE conditions express that $u_y$ and $\partial_z u_y$ are continuous. Eqs. (C36) and (C37) of the paper print
    the ratio $\nu/\kappa$ inverted and with the opposite sign. With the conditions used here, the TM and TE modes of
    equal parity meet at $q = 0$, as Fig. 6 shows and as isotropy in the plane requires.

    On each bulk branch, a condition has one root with $n < \kappa d/\pi < n + 1$ (TE) or $n - 1 < \kappa d/\pi < n + 1$
    (TM). For the TM modes with $n = 0$, $\kappa$ can also be imaginary. It is always imaginary for the antisymmetric
    surface modes.
    """
    upper, te, n = map(np.array, zip(*map(_sector, modes)))
    return _solve_guided_modes(params, Omega, q, upper, te, n)


@partial(jax.jit, static_argnames=("te", "even"))
def _mode_profile(params, Omega, z, q, omega, te, even):
    """`mode_profile` for a TE or TM mode whose in-plane field is even or odd."""
    d = params.d
    kappa2 = omega**2 * (1.0 + params.g**2 / (Omega**2 - omega**2)) - q**2
    nu = jnp.sqrt(q**2 + params.omega_p**2 - omega**2)
    # Amplitudes of the in-plane and the out-of-plane component in the slab. In the metal, transversality gives
    # i u_z = -sgn(z) (q / nu) u_x.
    if te:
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


def mode_profile(
    params: FerroelectricParams,
    Omega: Array | float,
    z: Array,
    q: Array | float,
    omega: Array | float,
    mode: str,
) -> tuple[Array, Array]:
    r"""In-plane and out-of-plane component at `z` of the mode with the frequency `omega` at the momentum `q`.

    `omega` is the result of `guided_modes` for `mode`. The mode functions $\mathbf{u}^\perp(z)$ of Table II of
    `arXiv:2003.13695` are normalized to $\int |\mathbf{u}^\perp|^2 \mathrm{d}z = 1$ over the slab and the metals. The
    components are $[\mathbf{u}^\perp]_x$ and $[i \mathbf{u}^\perp]_z$ for a TM mode, both real, and
    $[\mathbf{u}^\perp]_y$ and zero for a TE mode.
    """
    _, te, n = _sector(mode)
    return _mode_profile(params, Omega, z, q, omega, te, n % 2 == 0)


@jax.jit
def lossy_soft_mode(params: FerroelectricParams, Omega: Array | float, gamma: Array) -> tuple[Array, Array]:
    r"""Complex frequency of $\mathrm{RTM}_0$ at $q = 0$ for the loss rates `gamma` of the metals, and its residual.

    With the Drude permittivity $1 - \omega_p^2/(\omega^2 + i \omega \gamma)$ the frequency solves
    (Eq. (D1) of `arXiv:2003.13695`)

    $$
    \omega\, \xi(\omega) \sin\frac{\kappa d}{2}
    = \kappa \sqrt{\frac{\omega_p^2}{\omega^2 + i \omega \gamma} - 1}\; \cos\frac{\kappa d}{2}, \qquad
    \kappa = \omega \sqrt{\xi(\omega)} .
    $$

    Newton's method follows the root from the lossless mode through the 1D array `gamma`, which starts at a small rate
    and grows in small steps.
    """

    def equation(omega, gamma):
        slab = 1.0 + params.g**2 / (Omega**2 - omega**2)
        kappa = omega * jnp.sqrt(slab)
        metal = jnp.sqrt(params.omega_p**2 / (omega**2 + 1j * omega * gamma) - 1.0)
        phase = 0.5 * kappa * params.d
        return omega * slab * jnp.sin(phase) - kappa * metal * jnp.cos(phase)

    def step(omega, gamma):
        omega, _, residual = solvers.newton(equation, omega, gamma, atol=1e-12, max_steps=60)
        return omega, (omega, residual)

    lossless = guided_modes(params, Omega, jnp.zeros(1), ["RTM0"])[0, 0]
    return jax.lax.scan(step, lossless.astype(jnp.result_type(lossless, 1j)), gamma)[1]


# ---------------------------------------------------------------------------
# Variational free energy
# ---------------------------------------------------------------------------


def _slab_modes(params, r_eff):
    r"""Wavevectors, integration measure and weights of the two bulk branches in the slab.

    A standing wave with the wavenumber $k_z$ and the in-plane momentum $q$ has the fraction

    $$
    \frac{n_{\mathrm{I}}}{n_{\mathrm{I}} + (1 + \omega_p^2/\omega^2)\, n_{\mathrm{M}}}
    $$

    of its energy in the insulator, where $n_{\mathrm{I}}$ and $n_{\mathrm{M}}$ are the squared norms of the mode
    function in the insulator and in the metals. $n_{\mathrm{I}}$ is averaged over the phase of the wave, and the
    matching condition fixes the amplitude at the interfaces. A mode above the light line of the metals has weight 1,
    and both polarizations of the upper branch have the TE weight. The longitudinal modes, which `_mode_sums` adds,
    have weight 1.
    """
    cutoff, d, plasma2, n = params.cutoff, params.d, params.omega_p**2, 512
    # A quadrature in k_z = cutoff sin(angle) replaces the sum for thick slabs with more than n standing waves.
    angle = quadrature.QuadratureGrid.log_gauss_legendre(n, 0.0, 0.5 * math.pi, shift=-0.002)
    discrete = cutoff * d / jnp.pi <= n
    kz = jnp.where(discrete, (jnp.arange(n) + 0.5) * jnp.pi / d, cutoff * jnp.sin(angle.nodes))[:, None]
    dkz = jnp.where(discrete, jnp.pi / d, cutoff * jnp.cos(angle.nodes) * angle.weights)[:, None]
    fraction = quadrature.QuadratureGrid.log_gauss_legendre(params.n_q, 0.0, 1.0, shift=-0.004)
    below = kz < cutoff
    q_max = jnp.where(below, jnp.sqrt(jnp.where(below, cutoff**2 - kz**2, 1.0)), 0.0)
    q = q_max * fraction.nodes
    k = jnp.sqrt(q**2 + kz**2)
    lower, upper, _ = bulk_polaritons(k, jnp.sqrt(r_eff), params.g)

    def insulator_share(omega, te):
        nu2 = q**2 + plasma2 - omega**2
        guided = nu2 > 1e-12
        nu = jnp.sqrt(jnp.where(guided, nu2, 1.0))
        # The matching condition at k_z gives the squared amplitude at the interface.
        if te:
            amplitude2, slab, metal = kz**2 / (kz**2 + nu**2), 1.0, 1.0
        else:
            amplitude2 = 1.0 / (1.0 + ((omega**2 - plasma2) * kz / (k**2 * nu)) ** 2)
            slab, metal = 1.0 + (q / kz) ** 2, 1.0 + (q / nu) ** 2
        slab = 0.5 * d * slab * omega**2
        metal = amplitude2 * metal / nu * (omega**2 + plasma2)
        return jnp.where(guided, slab / (slab + metal), 1.0)

    lower_weight = insulator_share(lower, te=False) + insulator_share(lower, te=True)
    return k, dkz * q * q_max * fraction.weights, lower_weight, 2.0 * insulator_share(upper, te=True)


def _mode_sums(params, r_eff):
    r"""Sum $f_0(r_{\mathrm{eff}})$ over the modes and the variance $\sigma^2(r_{\mathrm{eff}})$, per unit cell."""
    r_eff = jnp.asarray(r_eff, dtype=float)  # `jax.jvp` below rejects an integer
    if params.d is None:
        rule = quadrature.QuadratureGrid.log_gauss_legendre(160, 0.0, 1.0, shift=-0.002)
        k = params.cutoff * rule.nodes
        measure, lower_weight, upper_weight = params.cutoff * rule.weights * k**2, 2.0, 2.0
    else:
        k, measure, lower_weight, upper_weight = _slab_modes(params, r_eff)
    measure = params.cell_volume * measure / (2.0 * jnp.pi**2)

    def free_energy(r_eff):
        lower, upper, longitudinal = (
            bosons.mode_free_energy(omega, 1.0 / params.T)
            for omega in bulk_polaritons(k, jnp.sqrt(r_eff), params.g)
        )
        return jnp.sum(measure * (lower_weight * lower + upper_weight * upper + longitudinal))

    f0, slope = jax.jvp(free_energy, (r_eff,), (jnp.ones_like(r_eff),))
    return f0, 2.0 * slope


@jax.jit
def phonon_variance(params: FerroelectricParams, r_eff: Array | float) -> Array:
    r"""Variance $\sigma^2 = \langle \hat{\boldsymbol\phi}^2 \rangle$ of the phonon field for $r_{\mathrm{eff}} > 0$."""
    return _mode_sums(params, r_eff)[1]


@jax.jit
def free_energy(params: FerroelectricParams, r_eff: Array | float) -> Array:
    r"""Variational free energy $f_v(r_{\mathrm{eff}})$ per unit cell of the module docstring.

    The weights of the modes in the slab depend on $r_{\mathrm{eff}}$, so their sum is not the potential of
    $\sigma^2$. The slab therefore uses $f_0(r_{\mathrm{eff}}) = f_0^{\mathrm{sum}}(1)
    + \frac{1}{2} \int_1^{r_{\mathrm{eff}}} \sigma^2(u)\,\mathrm{d}u$, which tends to the bulk value as
    $d \to \infty$.
    """
    f0, variance = _mode_sums(params, r_eff)
    if params.d is not None:
        rule = quadrature.QuadratureGrid.gauss_legendre(32, 0.0, 1.0)
        limit = jax.lax.stop_gradient(r_eff)
        points = jnp.exp(rule.nodes * jnp.log(limit))
        variances = jax.vmap(lambda u: _mode_sums(params, u)[1])(points)
        integral = jnp.log(limit) * jnp.sum(rule.weights * points * variances)
        # This term is zero. Its first two derivatives are those of the integral. The derivative of the quadrature is
        # wrong by up to 1% at large r_eff, because the variance jumps where a mode crosses the light line.
        integral += (r_eff - limit) * _mode_sums(params, 0.5 * (r_eff + limit))[1]
        f0 = _mode_sums(params, jnp.ones_like(r_eff))[0] + 0.5 * integral
    return f0 + 0.5 * (params.r - r_eff) * variance + params.U * variance**2


@jax.jit
def equilibrium(params: FerroelectricParams) -> SolveResult:
    r"""Value of $r_{\mathrm{eff}}$ that minimizes `free_energy`.

    The residual is that of $r_{\mathrm{eff}} = r + 4 U \sigma^2(r_{\mathrm{eff}})$. The square root of the value is
    the phonon frequency `Omega` for the other functions. The search does not converge if the minimum lies below
    $r_{\mathrm{eff}} = 10^{-9}$.
    """

    def excess(r_eff):
        return r_eff - params.r - 4.0 * params.U * phonon_variance(params, r_eff)

    # For U >= 0 the root lies between 1 and 1 - excess(1), because the variance decreases with r_eff.
    other = 1.0 - excess(1.0)
    lower, upper = jnp.maximum(jnp.minimum(1.0, other), 1e-9), jnp.maximum(1.0, other)
    r_eff, steps, residual = solvers.bracketed(excess, lower, upper, xtol=1e-12)
    return SolveResult(
        value=r_eff,
        residual=jnp.abs(residual),
        steps=steps,
        converged=jnp.isfinite(r_eff),
        objective=free_energy(params, r_eff),
    )


__all__ = [
    "FerroelectricParams",
    "bulk_polaritons",
    "equilibrium",
    "free_energy",
    "guided_modes",
    "lossy_soft_mode",
    "mode_profile",
    "phonon_variance",
]
