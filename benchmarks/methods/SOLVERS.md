# Choosing a numerical method

- **Scope:** Maps `gaussianx` numerical tasks (time evolution, self-consistent roots, branch continuation, scalar crossings, and chart minimization) to compiled JAX, Diffrax, Optimistix, Lineax, and Optax solvers. Every method acts directly on the variational equations and never silently switches algorithms on failure.
- **Key benchmarks:** On the SSH quench, Dopri8 reaches $4.90\times 10^{-10}$ amplitude error in 429 ms; on $50\times 50$ Holstein continuation (20,001 unknowns), matrix-free Newton+GMRES converges to $3\times 10^{-13}$ in 0.3–0.7 s on CPU.
- **Install optional solvers and run both comparisons** from the repository root:

```sh
uv pip install -e '.[solvers]'
python -B -m benchmarks.methods.adaptive
python -B -m benchmarks.response.continuation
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

**SSH benchmark** ([adaptive.py](adaptive.py)): $N = 8$, $k = 0.88$, $g = t_0 = 1$, $\omega_0 = 0.5$, squeezed-vacuum injection over $t \in [0, 10]$ with six scalar diagnostics at 501 times. Amplitude differences are measured against Dopri8 at `rtol = 1e-12` (measuring variational time-discretization error), with `atol = 0.01 * rtol` for adaptive runs. Timings are synchronized warm medians of three calls on a shared Apple M5 CPU (x64, JAX 0.12.1, Diffrax 0.7.2):

| Integrator | Accepted / rejected | Max amplitude difference | Max energy drift | ms |
|---|---:|---:|---:|---:|
| RK4, step .005 | 2000 / 0 | 1.84e−6 | 6.48e−7 | 391 |
| RK4, step .0025 | 4000 / 0 | 7.01e−8 | 2.68e−8 | 1036 |
| Tsit5, 1e−8 | 1113 / 86 | 1.18e−7 | 2.42e−8 | 453 |
| Tsit5, 1e−10 | 2855 / 141 | 1.19e−9 | 2.64e−10 | 1540 |
| Dopri8, 1e−10 | 382 / 30 | 4.90e−10 | 3.57e−9 | 429 |

Adaptive controllers bound errors on the state vector itself, and dense-output interpolation adds its own error, so verify convergence directly on the target observable. Energy conservation and small time-step errors alone leave positivity of the [injection spectrum](../overlap/SPECTRUM.md) unguaranteed.

## Stationary branches

In the [Holstein continuation benchmark](../response/continuation.py), [`solvers.newton`](../../src/gaussianx/solvers.py) solves the same $(\mathrm{state}, \mu)$ PyTree twice: once using the preconditioned step valid across all branches (including $T = 0$ and states without full support) and once using the [positive-temperature physical residual](../../src/gaussianx/models/holstein/two_sublattice.py). Matrix functions enter with divided-difference derivatives, avoiding eigenvector differentiation and keeping the Jacobian exact at degenerate levels and across the $T = 0$ gap.

- **Accuracy and speed:** At $50\times 50$, $g = 5$, $\omega_b = 10$ (20,001 unknowns), perturbing the mixed and uniform roots from $(T, \nu) = (0.2, 0.60)$ per spin to $\nu = 0.60002$, $\nu = 0.601$, or $T = 0.21$ gives six pairs of solutions agreeing to $3\times 10^{-13}$ in maximum component difference in 0.3–0.7 s each on a laptop CPU.
- **Matrix-free derivatives:** GMRES serves both Newton steps and implicit differentiation (avoiding dense Jacobians). Derivatives pass through the final plain Newton steps so the implicit adjoint avoids squaring the Jacobian via the line search; forward and reverse derivatives of $\mu(\nu)$ match to 10 digits (`-6.932226017` mixed, `1.593054929` uniform).
- **Branch-jumping example:** Continuing the mixed seed through $\nu = 0.60002, 0.601$, and $0.605$ converged with zero residual at $\nu = 0.605$, while the staggered order vanished and the fields matched independently seeded uniform superconductivity. Always inspect order parameters during continuation to distinguish branch switching from equilibrium phase boundaries.

## Scalar crossings

Because each evaluation runs a full self-consistent solve, total runtime scales with evaluation count. While Optimistix provides bisection, [`solvers.bracketed`](../../src/gaussianx/solvers.py) implements Chandrupatla's method (inverse quadratic interpolation where safe, bisection elsewhere) in one pure `while_loop` compatible with `jit`, `vmap`, and `jax.lax.custom_root`. Returning `NaN` signals a lost branch and aborts without a root.

Evaluation counts on stored benchmarks (abscissa tolerances in brackets):

| Crossing | SciPy Brent | `solvers.bracketed` | Optimistix bisection |
|---|---:|---:|---:|
| [CDW–SC common tangent](../coexistence/tangent.py), $50\times 50$, $\mu$ [$10^{-12}$] | 8 | 7 | 39 |
| [Six tangents](../coexistence/cuts.py) [$5\times 10^{-13}$] | 46 | 46 | |
| [Soft checkerboard](../response/charge.py) in $\nu$, $g$ and the fixed $\Delta_\pi$ [$10^{-10}$, $10^{-11}$] | 6, 8, 6 | 7, 8, 6 | |
| [Restricted tangent](../filling/cuts.py) [$10^{-9}$] | 10 | 9 | |
| [Eight window edges](../sublattice/scans/scan.py), $10\times 10$, $T=0$ [$10^{-12}$] | 49 | 52 | |
| [Three criteria](../coexistence/boundaries/criteria.py), $20\times 20$, $T=0.2$ and $0.5$ [$10^{-9}$, $10^{-11}$] | 50 | 49 | |
| [BCS $T_c$](../shi_bcs/bcs.py), lattice and bulk [$2\times 10^{-12}$] | 18, 18 | 10, 9 | |

- **Timing and root multiplicity:** All roots agree within tolerance. On the common tangent, compiled search takes 5.1–6.7 s vs. 5.6–6.6 s for SciPy Brent around host solves (alternating runs on a loaded CPU) and 35 s for bisection, showing that evaluations dominate runtime; one-time compilation with two fixed points adds ~2 s. On a triple root, counts are 40 for `solvers.bracketed`, 94 for Brent, and 34 for bisection.
- **Host callbacks:** Untraceable Python functions (raising exceptions, caching, or adapting steps) wrap in `solvers.host(fun)` (~0.1 s compile time per new closure), used by [boundary criteria](../coexistence/boundaries/criteria.py), [soft temperatures](../coexistence/boundaries/transitions.py), [window edges](../sublattice/scans/scan.py), [restricted tangent](../filling/cuts.py), and [polaron band minimum](../polaron/minimum.py). Host exceptions propagate as `RuntimeError` quoting the original message.
- **Scalar minimization trade-off:** Golden-section search contracts by a fixed ratio: finding the [stiffness minimum](../response/charge.py) to $10^{-7}$ in $T$ requires 27 evaluations (26 s) vs. 10 evaluations (10 s) for SciPy's parabolic-step bounded Brent. Both return $K = 0.000858521109$, with temperatures differing by $3\times 10^{-8}$. Because Optimistix 0.1 places its first golden-section probe assuming a zero lower bound, `solvers.minimum` shifts the abscissa internally.

## Retained inner JAX loops

The monotone [mean-density equation](../../src/gaussianx/models/holstein/filling.py) has an analytic bracket and runs inside the compiled self-consistency loop. It stops once the occupation matches or floating-point bracketing saturates, and callers separately verify the returned state's filling. On a $4\times 4$ normal branch at $T = 10^{-9}$, fixed 48-step bisection can miss filling by $5.4\times 10^{-7}$ even at zero outer residual; [test_filling.py](../../test/variational/test_filling.py) also checks an unattainable tolerance, with zero chemical-potential perturbation or fallback solver inserted to mask failures.
