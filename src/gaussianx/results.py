"""Result containers shared by every compiled iterative solver (Layer 0)."""

from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ._compat import replace


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SolveResult:
    """Result of a compiled iterative solver: fixed points and minimizers alike.

    No compiled solver raises. Read `converged`, or call `checked` on the host.

    Attributes
    ----------
    value : PyTree
        Final iterate, e.g. a variational state.
    residual : Array
        Final stationarity residual (e.g. `max |grad_R|` or `max |fn(x) - x|`).
    steps : Array
        Number of accepted iterations.
    converged : Array
        Boolean convergence flag.
    objective : Array, optional
        Scalar objective (energy or free energy) at `value`; `None` for a fixed point.
    aux : Any, optional
        Solver diagnostics.
    """

    value: Any
    residual: Array
    steps: Array
    converged: Array
    objective: Array | None = None
    aux: Any = None

    def checked(self) -> "SolveResult":
        """Return this result with Python `residual` and `steps`, or raise `RuntimeError` if it did not converge.

        The message quotes the residual and every scalar entry of a dictionary `aux`.
        A batched result raises unless every entry converged.
        """
        residual, steps, converged = (
            np.asarray(v).tolist()
            for v in jax.device_get((self.residual, self.steps, self.converged))
        )
        if not np.all(converged):
            aux = self.aux if isinstance(self.aux, dict) else {}
            scalars = {k: v for k, v in aux.items() if jnp.ndim(v) == 0}
            detail = {"residual": residual, **jax.device_get(scalars)}
            raise RuntimeError(
                f"Not converged after {steps} steps: "
                + ", ".join(f"{k}={v}" for k, v in detail.items())
            )
        return replace(self, residual=residual, steps=steps, converged=converged)

    def to_minimum(self) -> "Minimum":
        """Convert to legacy `Minimum(x, value, gradient, steps, converged)` NamedTuple."""
        return Minimum(
            x=self.value,
            value=self.objective,
            gradient=self.residual,
            steps=self.steps,
            converged=self.converged,
        )


class Minimum(NamedTuple):
    """Legacy optimization result container `(x, value, gradient, steps, converged)`."""

    x: object  # PyTree of the end point
    value: Array
    gradient: Array  # largest absolute component at x
    steps: Array  # accepted line searches
    converged: Array  # gradient <= gtol

    def checked(self) -> "Minimum":
        """Return this result, or raise `RuntimeError` if it did not converge; see `SolveResult.checked`."""
        self.to_result().checked()
        return self

    def to_result(self, aux: Any = None) -> SolveResult:
        """Convert to unified `SolveResult`."""
        return SolveResult(
            value=self.x,
            objective=self.value,
            residual=self.gradient,
            steps=self.steps,
            converged=self.converged,
            aux=aux,
        )
