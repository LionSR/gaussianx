"""Canonical point transformations in the coordinate basis.

The inverse map returns (preimage, log absolute Jacobian determinant)
for one configuration. It must be a differentiable bijection with a
consistent reference measure. Use vmap for batches, and sum elementwise
log derivatives only when the Jacobian is diagonal or triangular.
"""


def pullback_log_amplitude(log_psi, inverse, x):
    """Transform a ket by the square root of the inverse Jacobian."""
    z, logdet = inverse(x)
    return log_psi(z) + logdet / 2


def pullback_log_kernel(log_kernel, inverse, x, y):
    """Transform both legs of a kernel; on the diagonal this gives one Jacobian."""
    z, logdet_x = inverse(x)
    w, logdet_y = inverse(y)
    return log_kernel(z, w) + (logdet_x + logdet_y) / 2
