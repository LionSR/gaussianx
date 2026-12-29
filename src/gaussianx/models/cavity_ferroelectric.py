r"""Phonon polaritons of a dipolar insulator between two metals.

Quadratic theory of Ashida et al., `arXiv:2003.13695`. The insulator fills the slab $|z| < d/2$ between two Drude metals
of plasma frequency $\omega_p$. Its optical phonon $\hat{\boldsymbol\phi}$ has the frequency $\Omega$ and couples with
strength $g$ to light. In units with $c = \hbar = k_B = 1$, the normal modes are polaritons in media with the
permittivities

$$
\xi(\omega) = 1 + \frac{g^2}{\Omega^2 - \omega^2}, \qquad \epsilon_p(\omega) = 1 - \frac{\omega_p^2}{\omega^2}
$$

of the insulator and the metals.

The potential energy of a phonon with unit mass is $\Omega^2 \hat{\boldsymbol\phi}^2 / 2$ in each unit cell. A mode of
frequency $\omega$ therefore adds $\coth(\omega / 2T) \, \partial\omega / \partial(\Omega^2)$ to the sum of
$\langle \hat{\boldsymbol\phi}^2 \rangle$ over the cells at the temperature $T$. For the modes of the lower branch this
tends to $T / \Omega^2$ for $\Omega \to 0$, whatever $d$, $\omega_p$ and $g$ are.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
import re

import jax
from jax import Array
import jax.numpy as jnp
import numpy as np

from .. import quadrature, solvers


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class DipolarSlab:
    r"""Dipolar insulator between two metals. The defaults are the parameters of Fig. 6 of `arXiv:2003.13695`.

    Attributes
    ----------
    Omega : float or Array
        Frequency $\Omega$ of the phonon without light.
    g : float or Array
        Coupling $g$ of the phonon to light.
    omega_p : float or Array
        Plasma frequency $\omega_p$ of the metals.
    d : float or Array
        Thickness $d$ of the insulator.
    """

    Omega: Array | float = 1.0
    g: Array | float = 3.5
    omega_p: Array | float = 5.0
    d: Array | float = 1.0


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
def _solve_guided_modes(slab, q, upper, te, n):
    """`guided_modes` for the modes with the entries `upper`, `te` and `n` of `_sector`."""
    Omega, g, d, plasma2 = slab.Omega, slab.g, slab.d, slab.omega_p**2

    def frequency(upper, te, n, q):
        # At q = 0 the TM condition also vanishes at the light line, which is not a mode.
        q2 = jnp.maximum(q**2, 1e-30)
        # With both permittivities set to 1, the TM condition is the TE condition of the opposite parity.
        even = (n % 2 == 0) != te

        def branch(K):
            lower, higher, _ = bulk_polaritons(jnp.sqrt(K), Omega, g)
            return jnp.where(upper, higher, lower)

        def mismatch(K, above_plasma2):
            """TM condition times omega^2, or TE condition, where omega^2 exceeds omega_p^2 by `above_plasma2`."""
            metal, insulator = jnp.where(te, 1.0, above_plasma2), jnp.where(te, 1.0, K)
            nu = jnp.sqrt(jnp.maximum(q2 - above_plasma2, 0.0))
            cos, sinc = _standing_wave(K - q2, 0.5 * d, d)
            return jnp.where(even, metal * cos + insulator * nu * sinc, metal * (K - q2) * sinc - insulator * nu * cos)

        def residual(K):
            return mismatch(K, branch(K) ** 2 - plasma2)

        # The branch meets the light line omega^2 = omega_p^2 + q^2 at omega^2 xi(omega), unless it lies on the other
        # side of the phonon frequency: the lower branch then stays below the light line, the upper one above it.
        light2 = plasma2 + q2
        detuning = light2 - Omega**2
        meets = upper == (detuning > 0.0)
        light_line = light2 * (1.0 - g**2 / jnp.where(detuning == 0.0, -1e-30, detuning))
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


def guided_modes(slab: DipolarSlab, q: Array, modes: Sequence[str]) -> Array:
    r"""Frequencies of the `modes` of the slab at the in-plane momenta `q`, with the axes (mode, q).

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
    return _solve_guided_modes(slab, q, upper, te, n)


@partial(jax.jit, static_argnames=("te", "even"))
def _mode_profile(slab, z, q, omega, te, even):
    """`mode_profile` for a TE or TM mode whose in-plane field is even or odd."""
    d = slab.d
    kappa2 = omega**2 * (1.0 + slab.g**2 / (slab.Omega**2 - omega**2)) - q**2
    nu = jnp.sqrt(q**2 + slab.omega_p**2 - omega**2)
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
    slab: DipolarSlab, z: Array, q: Array | float, omega: Array | float, mode: str
) -> tuple[Array, Array]:
    r"""In-plane and out-of-plane component at `z` of the mode with the frequency `omega` at the momentum `q`.

    `omega` is the result of `guided_modes` for `mode`. The mode functions $\mathbf{u}^\perp(z)$ of Table II of
    `arXiv:2003.13695` are normalized to $\int |\mathbf{u}^\perp|^2 \mathrm{d}z = 1$ over the slab and the metals. The
    components are $[\mathbf{u}^\perp]_x$ and $[i \mathbf{u}^\perp]_z$ for a TM mode, both real, and
    $[\mathbf{u}^\perp]_y$ and zero for a TE mode.
    """
    _, te, n = _sector(mode)
    return _mode_profile(slab, z, q, omega, te, n % 2 == 0)


@jax.jit
def lossy_soft_mode(slab: DipolarSlab, gamma: Array) -> tuple[Array, Array]:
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
        xi = 1.0 + slab.g**2 / (slab.Omega**2 - omega**2)
        kappa = omega * jnp.sqrt(xi)
        metal = jnp.sqrt(slab.omega_p**2 / (omega**2 + 1j * omega * gamma) - 1.0)
        phase = 0.5 * kappa * slab.d
        return omega * xi * jnp.sin(phase) - kappa * metal * jnp.cos(phase)

    def step(omega, gamma):
        omega, _, residual = solvers.newton(equation, omega, gamma, atol=1e-12, max_steps=60)
        return omega, (omega, residual)

    lossless = guided_modes(slab, jnp.zeros(1), ["RTM0"])[0, 0]
    return jax.lax.scan(step, lossless.astype(jnp.result_type(lossless, 1j)), gamma)[1]


__all__ = [
    "DipolarSlab",
    "bulk_polaritons",
    "guided_modes",
    "lossy_soft_mode",
    "mode_profile",
]
