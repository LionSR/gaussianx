r"""High-precision host reference for cosine-filtered independent modes."""

from decimal import Decimal, localcontext
from math import comb

import numpy as np
from numpy.typing import ArrayLike

from .spectra import cosine_power


def _sincos(x: Decimal) -> tuple[Decimal, Decimal]:
    # Decimal has no trig functions. Halve to a small Taylor argument, then
    # double back, keeping even the initial phases at working precision.
    halves = 0
    while abs(x) > 1:
        x /= 2
        halves += 1
    s, c = x, Decimal(1)
    ds, dc = s, c
    square = -x * x
    k = 2
    while True:
        ds *= square / (k * (k + 1))
        dc *= square / (k * (k - 1))
        if s + ds == s and c + dc == c:
            break
        s += ds
        c += dc
        k += 2
    for _ in range(halves):
        s, c = 2 * s * c, c * c - s * s
    return s, c


def _coefficients(gap, direction, scale, half):
    # At t=2m/scale the normalized characteristic function is a product
    # of cosines. Its directional derivative inserts the signed occupation
    # (up to i and normalization), without dividing by a possibly zero factor.
    phases = [_sincos(Decimal(float(x)) / scale) for x in gap]
    slopes = [Decimal(float(x)) for x in direction]
    current = phases
    weight = Decimal(comb(2 * half, half)) / (1 << (2 * half))
    center = weight
    terms = []
    for m in range(1, half + 1):
        weight = weight * (half + 1 - m) / (half + m)
        product, insertion = Decimal(1), Decimal(0)
        for (s, c), d in zip(current, slopes, strict=True):
            insertion = insertion * c + product * s * d
            product *= c
        terms.append((2 * weight * product, weight * insertion / len(gap)))
        current = [
            (s * b + c * a, c * b - s * a)
            for (s, c), (a, b) in zip(current, phases, strict=True)
        ]
    return center, terms


def cosine_trace(
    gap: ArrayLike,
    direction: ArrayLike,
    energy: ArrayLike,
    delta: float,
    *,
    scale: float | None = None,
    digits: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Return the filtered occupation per mode and normalized filter trace.

    Average over independent uniform signs $z_i=\pm1$, with energy
    $H=\sum_i z_i\epsilon_i/2$ and occupation $A=1/2+\sum_i z_i d_i/(2N)$.
    Supply vectors $\epsilon$ (gap), $d$ (direction), total target energies
    $E$ of any shape and width $\delta$. The filter is $\cos^M((H-E)/s)$,
    including periodic replicas. Scale $s$ defaults to the mode count and
    $M=2\,\mathrm{round}((s/\delta)^2/2)$ rounds ties upward.

    This is a CPU reference, not a JIT kernel. Use float64 inputs. Compute
    the complete Fourier series in decimal arithmetic before converting
    both outputs to float64. Cost is $O(M(N+\mathrm{size}(E)))$. Increase
    digits for smaller traces; an unresolved mass raises ArithmeticError.
    """
    gap, direction, energy = (np.asarray(x, float) for x in (gap, direction, energy))
    if gap.ndim != 1 or not gap.size or direction.shape != gap.shape:
        raise ValueError("gap and direction must be matching nonempty vectors")
    if not all(np.isfinite(x).all() for x in (gap, direction, energy)):
        raise ValueError("inputs must be finite")
    scale = gap.size if scale is None else float(scale)
    half = cosine_power(scale, delta) // 2

    mean, mass = np.empty_like(energy), np.empty_like(energy)
    with localcontext() as ctx:
        ctx.prec = digits
        unit = Decimal(scale)
        center, terms = _coefficients(gap, direction, unit, half)
        # Reserve guard digits for the harmonic recurrences and final ratio.
        floor = Decimal(10) ** (20 - digits)
        for idx, target in np.ndenumerate(energy):
            s, c = _sincos(2 * Decimal(float(target)) / unit)
            # Clenshaw evaluation of cosine (mass) and sine (centered) sums.
            twice = 2 * c
            u = v = p = q = Decimal(0)
            for a, b in reversed(terms):
                u, v = a + twice * u - v, u
                p, q = b + twice * p - q, p
            trace = center + c * u - v
            if trace <= floor:
                raise ArithmeticError("unresolved filter trace; increase digits")
            mass[idx] = float(trace)
            if mass[idx] == 0:
                raise ArithmeticError("filter trace underflows float64")
            mean[idx] = float(Decimal("0.5") + s * p / trace)
    return mean, mass


def spectral_draws(
    gap, direction, rng, samples, *, delta, energy=None, beta=None, step=0.5
):
    r"""IID spectral importance proposals for an unrestricted cosine-filter trace.

    Draw independent energy signs from a Gibbs tilt. For a fixed nonpositive
    energy use both signs of the tilt, including the opposite cosine lobe.
    For beta >= 0 also draw an energy on the grid from -N to N (step must
    divide N). Returns occupation and log importance weights up to a common
    additive constant; the proposal is not the momentum Fock chain. A cutoff
    on diagonal Fock weights cannot be applied in this basis.
    """
    from scipy.optimize import brentq
    from scipy.special import expit

    gap, direction = np.asarray(gap, float), np.asarray(direction, float)
    if gap.ndim != 1 or not gap.size or direction.shape != gap.shape:
        raise ValueError("expected matching mode vectors")
    if (energy is None) == (beta is None):
        raise ValueError("specify exactly one of energy or beta")
    n = len(gap)
    power = cosine_power(n, delta)
    if energy is not None:
        # Align the mean with the stationary point of the tilted central lobe.
        def residual(b):
            return (
                0.5 * (gap @ np.tanh(b * gap / 2))
                + n * np.arctan(b * n / power)
                + energy
            )

        if not -n * np.pi / 2 < energy <= 0:
            raise ValueError("target must lie in (-pi*N/2, 0]")
        tilt = brentq(residual, 0, 1e6)
    else:
        if beta < 0 or step <= 0 or not np.isclose(n / step, round(n / step)):
            raise ValueError("require beta >= 0 and positive step dividing N")
        tilt = beta
    signs = rng.random((samples, n)) < expit(-tilt * gap)
    # Use one matrix contraction for energy and diagonal occupation.
    modes = np.stack((gap, direction / n), axis=1)
    h, centered = (signs @ modes - modes.sum(axis=0) / 2).T
    if energy is not None:
        flip = rng.choice([-1, 1], size=samples)
        h *= flip
        centered *= flip
        log_ratio = -np.logaddexp(tilt * h, -tilt * h)
    else:
        # Integer residual with a tilted Gaussian proposal; retain exact cosine
        # weights and the fractional offset between H and its nearest grid node.
        radius = round(n / step)
        width = radius + int(np.ceil(gap.sum() / (2 * step)))
        offset = np.arange(-width, width + 1)
        log_q = -0.5 * power * (offset * step / n) ** 2 - beta * offset * step
        probs = np.exp(log_q - log_q.max())
        j = rng.choice(len(offset), size=samples, p=probs / probs.sum())
        grid = np.rint(h / step) + offset[j]
        energy = grid * step
        log_ratio = np.where(
            abs(grid) <= radius, beta * (h - energy) - log_q[j], -np.inf
        )
    with np.errstate(divide="ignore"):
        lw = log_ratio + power * np.log(np.abs(np.cos((h - energy) / n)))
    return 0.5 + centered, lw
