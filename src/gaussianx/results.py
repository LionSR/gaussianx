"""Result containers shared by every compiled iterative solver (Layer 0)."""

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from copy import replace


class NotConverged(RuntimeError):
    """Raised for a solve that did not converge. `SolveResult.checked` stores the unfinished result in `result`."""

    def __init__(self, message: str, result: "SolveResult | None" = None):
        super().__init__(message)
        self.result = result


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

    def to_host(self) -> "SolveResult":
        """Return this result with `residual`, `steps`, `converged`, `objective` and `aux` on the host.

        Scalars become Python numbers and arrays NumPy arrays. `value` stays on its device,
        so it can seed a further solve.
        """
        residual, steps, converged, objective, aux = jax.tree.map(
            lambda x: np.asarray(x).item() if np.ndim(x) == 0 else np.asarray(x),
            jax.device_get((self.residual, self.steps, self.converged, self.objective, self.aux)),
        )
        return replace(
            self, residual=residual, steps=steps, converged=converged, objective=objective, aux=aux
        )

    def checked(self) -> "SolveResult":
        """Return this result with Python `residual` and `steps`, or raise `NotConverged` if it did not converge.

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
            raise NotConverged(
                f"Not converged after {steps} steps: "
                + ", ".join(f"{k}={v}" for k, v in detail.items()),
                self,
            )
        return replace(self, residual=residual, steps=steps, converged=converged)
