# Choosing a numerical method

This page lists the solvers of `gaussianx` by task: time evolution, self-consistent equations, roots, zeros of scalar functions and minimization. They act on the variational equations through [Diffrax](https://docs.kidger.site/diffrax/), [Optimistix](https://docs.kidger.site/optimistix/), [Lineax](https://docs.kidger.site/lineax/) and [Optax](https://optax.readthedocs.io/). None of them changes the method when it fails.

The comparison of integrators below runs from the repository root:

```sh
uv pip install -e '.[solvers]'
python -B -m benchmarks.methods.adaptive
```

## Decision table

| Question | Method | Independent check |
|---|---|---|
| Evolve a ray with a prescribed step or a per-step retraction | `run` or `trajectory`, fixed RK4 | Halve the step and compare observables and constraints; retraction executes inside each step before the next evaluation. |
| Evolve a smooth ODE with error control | [Diffrax](https://docs.kidger.site/diffrax/) through `diffeqsolve` | Check the full requested time grid and complex phase alongside the endpoint, and verify conserved quantities separately. |
| Find a stable self-consistent solution | `solvers.fixed_point` for a map, `solvers.damped_iteration` for a preconditioned step; `result.checked()` raises without convergence | Check the undamped residual and physical constraints; heavy damping can shrink steps without approaching a root. |
| Track a saddle or continue a root | `solvers.newton`: [Optimistix](https://docs.kidger.site/optimistix/) Newton steps with backtracking on the squared residual and [Lineax](https://docs.kidger.site/lineax/) GMRES on exact forward derivatives; `solvers.root` raises above tolerance | Check raw equations, particle number, and signed order parameters, and verify stability separately (root-finding can land on saddles). The implicit adjoint reuses the same matrix-free solve. |
| Differentiate a known stationary branch | `response.implicit_jvp`, JAX linearization and GMRES | Recompute the true linear residual and compare against independently reoptimized neighbors. |
| Find a bracketed scalar crossing | `solvers.bracketed`: Chandrupatla's search compiled with the function; `solvers.zero` raises without a root | Check equality of the two grand potentials and distinct endpoint fillings. Because tolerance applies to the abscissa, check the function value separately. |
| Minimize an energy over a chart | `minimizers.lbfgs`: [Optax](https://optax.readthedocs.io/) L-BFGS with zoom line search in one compiled loop | Check the largest gradient component, then certify with Newton steps and the lowest Hessian eigenvalue (`minimizers.minimize(..., saddle_checks=2)` tests it and leaves a saddle point); test multiple starts on glassy landscapes. |
| Find a scalar minimum in an interval | `solvers.minimum`: [Optimistix](https://docs.kidger.site/optimistix/) derivative-free golden-section search | Re-solve at the minimum with the checked host routine; a flat minimum is resolved only to the square root of the value noise. |

## Time evolution

The driver passes the same state and Hamiltonian to both fixed-step RK4 and Diffrax. To record only a complex return amplitude from a real-time `run` on a `BosonKet`:

```python
import diffrax as dfx
import jax.numpy as jnp

sol = run.diffeqsolve(
    dfx.Tsit5(),
    t1=10.0,
    stepsize_controller=dfx.PIDController(rtol=1e-8, atol=1e-10),
    saveat=dfx.SaveAt(
        ts=jnp.linspace(0, 10, 501), fn=lambda t, y, args: args[1].overlap(y)
    ),
)
```

The returned Diffrax `Solution` exposes `ys`, `result`, and `stats`, saving only the observable evaluated by `fn`. The driver supplies `t0 = 0` and `dt0 = run.dt` (for adaptive controllers, `dt0` is the initial trial step size); `args` holds the Hamiltonian and initial state, followed by temperature for thermal flows. Diffrax raises on failure by default (check `result` explicitly when passing `throw=False`). Because `SaveAt` cannot execute an accepted-step QR retraction, use fixed-step RK4 for `SpinSlater`.

**SSH benchmark** ([adaptive.py](adaptive.py)): $N = 8$, $k = 0.88$, $g = t_0 = 1$, $\omega_0 = 0.5$, squeezed-vacuum injection over $t \in [0, 10]$ with scalar diagnostics at 501 times. Amplitude differences are measured against Dopri8 at `rtol = 1e-12` (measuring variational time-discretization error), with `atol = 0.01 * rtol` for adaptive runs. Timings are synchronized warm medians of three calls on a shared Apple M5 CPU (x64, JAX 0.12.1, Diffrax 0.7.2):

| Integrator | Accepted / rejected | Max amplitude difference | Max energy drift | ms |
|---|---:|---:|---:|---:|
| RK4, step .005 | 2000 / 0 | 1.84e−6 | 6.48e−7 | 391 |
| RK4, step .0025 | 4000 / 0 | 7.01e−8 | 2.68e−8 | 1036 |
| Tsit5, 1e−8 | 1113 / 86 | 1.18e−7 | 2.42e−8 | 453 |
| Tsit5, 1e−10 | 2855 / 141 | 1.19e−9 | 2.64e−10 | 1540 |
| Dopri8, 1e−10 | 382 / 30 | 4.90e−10 | 3.57e−9 | 429 |

Adaptive controllers bound errors on the state vector itself, and dense-output interpolation adds its own error, so verify convergence directly on the target observable. Energy conservation and small time-step errors alone leave positivity of the [injection spectrum](../overlap/GRAM.md) unguaranteed.

## Stationary states

`holstein.branch.root` moves a state of the [Holstein model](../holstein/README.md) to a nearby stationary point with [`solvers.root`](../../src/gaussianx/solvers.py). On $50 \times 50$ sites the unknowns are the 20,000 entries of the Bloch blocks and the chemical potential. GMRES solves the linear system of each Newton step from forward derivatives, without forming the Jacobian. Matrix functions enter with divided differences, so that no eigenvector is differentiated and the derivatives stay exact at degenerate levels. `response.implicit_jvp` solves the same linear system for the derivative of the state with respect to a parameter.

The equations are preconditioned. `branch.root` therefore evaluates the raw residual once more and rejects a state in which it is large. A search can also end on another branch than that of its start, with a residual of zero: compare the order parameters of both.

## Zeros and minima of scalar functions

Each evaluation often contains a full self-consistent solution, so that the number of evaluations decides the run time. [`solvers.bracketed`](../../src/gaussianx/solvers.py) uses Chandrupatla's method: inverse quadratic interpolation where it is safe, and bisection elsewhere. It is one `while_loop` that works under `jit`, `vmap` and `jax.lax.custom_root`. A function that returns `NaN`, for example because a branch ends, stops the search without a root. At a simple root the method needs about as many evaluations as Brent's method and a fifth of those of bisection. At a triple root it needs 40, Brent's method 94 and bisection 34.

- **Functions on the host:** `solvers.host(fun)` wraps a Python function that JAX cannot trace, for example one that raises exceptions or keeps a cache. Each new closure takes about 0.1 s to compile. An exception of the function becomes a `RuntimeError` with the original message.
- **Minima:** the golden-section search of `solvers.minimum` shortens the interval by a fixed ratio and needs about three times as many evaluations as a parabolic search. Optimistix 0.1 places the first point as if the interval began at zero, so `solvers.minimum` shifts the abscissa.
