"""Single-rotor noncompact projection (NCP) in radians."""

import jax.numpy as jnp


def forward(angle, log_scale):
    r"""Return the lifted angle and elementwise log derivative at fixed `log_scale`.

    For $s$ given by `log_scale`, $\tan(F_s(t)/2) = e^s \tan(t/2)$. The odd lift obeys
    $F_s(t + 2\pi) = F_s(t) + 2\pi$; the log derivative is $2\pi$-periodic.
    Inputs broadcast.
    """
    c, d = jnp.cos(angle / 2), jnp.sin(angle / 2)
    a, b = jnp.exp(-0.5 * log_scale), jnp.exp(0.5 * log_scale)
    # Angle between (c, d) and (a c, b d). Positive dot product avoids a cut.
    shift = jnp.arctan2((b - a) * c * d, a * c**2 + b * d**2)
    log_jac = -jnp.log((a * c) ** 2 + (b * d) ** 2)
    return angle + 2 * shift, log_jac


def inverse(angle, log_scale):
    """Return the inverse lift and its log derivative at the supplied angle."""
    return forward(angle, -log_scale)
