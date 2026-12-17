# Choosing a numerical method

A projected equation, a minimum and a stationary branch are different problems. The variational state defines the tangent, including the moving-frame connection. A Hamiltonian defines the energy and observables. The numerical method acts on those equations, **not** on a model name. No solver is retried using a different algorithm.

| Question | Method | Independent check |
|---|---|---|
| Evolve a ray with a prescribed step or a per-step retraction | `run` or `trajectory`, fixed RK4 | Halve the step; compare observables and constraints. A retraction is part of the update, not output processing. |
| Evolve a smooth ODE with error control | [Diffrax](https://docs.kidger.site/diffrax/) through `diffeqsolve` | Check requested observation times and the phase, not only the endpoint. Check conserved quantities separately. |
| Find a stable self-consistent solution | Damped JAX fixed point | Check the undamped residual and the physical constraints. Small mixing can make a step small without approaching a root. |
| Track a saddle or continue a root | `solvers.newton`: [Optimistix](https://docs.kidger.site/optimistix/) Newton steps with a backtracking search on the squared residual and [Lineax](https://docs.kidger.site/lineax/) GMRES on exact forward derivatives; `solvers.root` raises above the tolerance | Check the raw equations, number and signed order. Do not equate root-finding with minimization. The implicit adjoint reuses the same matrix-free solve. |
| Differentiate a known stationary branch | `response.implicit_jvp`, JAX linearization and GMRES | Recompute the true linear residual, then compare with independently reoptimized neighbors. |
| Find a bracketed scalar crossing | `solvers.bracketed`: Chandrupatla's search, compiled together with the function; `solvers.zero` raises without a root | Check equality of the two grand potentials and distinct endpoint fillings. The tolerance is on the abscissa: check the value separately. |
| Minimize an energy over a chart | `minimizers.lbfgs`: [Optax](https://optax.readthedocs.io/) L-BFGS with the zoom line search in one compiled loop | Check the largest gradient component, then certify with Newton steps and the lowest Hessian eigenvalue. Compare several starts: a glassy landscape has many minima. |
| Find a scalar minimum in an interval | `solvers.minimum`: [Optimistix](https://docs.kidger.site/optimistix/) golden section, no derivatives | Re-solve at the minimum with the checked host routine. A flat minimum is located only to the square root of the noise in the value. |

Install the optional packages and run the two comparisons from the repository root:

~~~sh
uv pip install -e '.[solvers]'
python -B -m benchmarks.methods.adaptive
python -B -m benchmarks.response.continuation
~~~

## Time evolution

The driver passes the same state and Hamiltonian to either implementation. To save only a complex return amplitude, given a real-time `run` on a `BosonKet`:

~~~python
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
~~~

The native `Solution` exposes `ys`, `result` and `stats`. The driver supplies `t0=0` and `dt0=run.dt`. With an adaptive controller this is the first trial, not the output interval. `args` contains the Hamiltonian and initial state, followed by temperature for the thermal flow. No full trajectory is needed. By default Diffrax raises on failure. If explicitly using `throw=False`, check `result`. In particular, `SaveAt` cannot perform an accepted-step QR retraction; use the fixed-step path for `SpinSlater`.

[SSH benchmark](adaptive.py): $N=8$, $k=0.88$, $g=t_0=1$, $\omega_0=0.5$, squeezed vacuum injection through $t=10$. All methods return the same six scalar diagnostics at 501 times. Errors refer to the complex return amplitude against Dopri8 at relative tolerance $10^{-12}$, **not** exact quantum dynamics. For adaptive methods the absolute tolerance is 0.01 times the relative tolerance. These are three-call synchronized warm medians on a shared Apple M5 CPU with x64, JAX 0.12.1 and Diffrax 0.7.2.

| Integrator | Accepted / rejected | Max amplitude difference | Max energy drift | ms |
|---|---:|---:|---:|---:|
| RK4, step .005 | 2000 / 0 | 1.84e−6 | 6.48e−7 | 391 |
| RK4, step .0025 | 4000 / 0 | 7.01e−8 | 2.68e−8 | 1036 |
| Tsit5, 1e−8 | 1113 / 86 | 1.18e−7 | 2.42e−8 | 453 |
| Tsit5, 1e−10 | 2855 / 141 | 1.19e−9 | 2.64e−10 | 1540 |
| Dopri8, 1e−10 | 382 / 30 | 4.90e−10 | 3.57e−9 | 429 |

The error controller acts on the state, not the measured amplitude. Output interpolation also contributes error. Compare the quantities that matter for the calculation. Neither conservation nor a small time discretization error guarantees a positive [injection spectrum](../overlap/SPECTRUM.md).

## Stationary branches

[Holstein example](../response/continuation.py): the same $(\mathrm{state},\mu)$ PyTree is solved twice by [`solvers.newton`](../../src/gaussianx/solvers.py), once on the preconditioned step used for all branches and once on the [positive-temperature physical residual](../../src/gaussianx/models/holstein/two_sublattice.py). The equations enter through matrix functions with divided-difference derivatives, so no eigenvector is differentiated and the Jacobian is exact at degenerate levels and, at $T=0$, across the gap. The two residuals have different domains: only the preconditioned one is defined at $T=0$ or on a state without full support.

At $50\times50$, $g=5$, $\omega_b=10$, take the mixed and uniform roots at $T=.2$, $\nu=.60$ per spin. For each, change the filling to .60002 or .601, or heat to .21. All six pairs of solutions agree to $3\times10^{-13}$ in the maximum component difference, in 0.3 to 0.7 s each on a laptop CPU for 20,001 unknowns. GMRES serves both the Newton steps and implicit differentiation; no dense matrix is formed. The line search is posed on the squared residual, whose implicit adjoint would solve with the squared Jacobian, so derivatives enter only through the final plain Newton steps. Forward and reverse derivatives of $\mu(\nu)$ agree to ten digits ($-6.932226017$ mixed, $1.593054929$ uniform).

Continuing the mixed seed through .60002, .601 and .605 produced an instructive counterexample. At .605 the solver succeeded, the raw residual passed, **and the staggered order vanished**. The resulting fields agreed with independently seeded uniform SC. We stopped the mixed trace there. This is branch identification, not an equilibrium phase boundary.

## Scalar crossings

Each value of a crossing function is a self-consistent solve, so the count of evaluations is the cost. Optimistix offers bisection for a bracketed scalar root. [`solvers.bracketed`](../../src/gaussianx/solvers.py) instead takes Chandrupatla's steps, inverse quadratic interpolation where it is safe and bisection elsewhere, in one `while_loop`: it is pure, runs under `jit` and `vmap`, and differentiates the root through `jax.lax.custom_root`. A value of NaN marks a lost branch and ends the search without a root.

Evaluations on the stored calculations, with the tolerance on the abscissa in brackets:

| Crossing | SciPy Brent | `solvers.bracketed` | Optimistix bisection |
|---|---:|---:|---:|
| [CDW–SC common tangent](../coexistence/tangent.py), $50\times50$, $\mu$ [$10^{-12}$] | 8 | 7 | 39 |
| [Six tangents](../coexistence/cuts.py) [$5\times10^{-13}$] | 46 | 46 | |
| [Soft checkerboard](../response/charge.py) in $\nu$, $g$ and the fixed $\Delta_\pi$ [$10^{-10}$, $10^{-11}$] | 6, 8, 6 | 7, 8, 6 | |
| [Restricted tangent](../filling/cuts.py) [$10^{-9}$] | 10 | 9 | |
| [Eight window edges](../sublattice/scans/scan.py), $10\times10$, $T=0$ [$10^{-12}$] | 49 | 52 | |
| [Three criteria](../coexistence/boundaries/criteria.py), $20\times20$, $T=0.2$ and $0.5$ [$10^{-9}$, $10^{-11}$] | 50 | 49 | |
| [BCS $T_c$](../shi_bcs/bcs.py), lattice and bulk [$2\times10^{-12}$] | 18, 18 | 10, 9 | |

The roots agree within the stated tolerances. On the common tangent the compiled search takes 5.1 to 6.7 s against 5.6 to 6.6 s for Brent around host solves, measured alternately on a loaded machine, and bisection 35 s: the cost is the evaluations, not the search. Compiling the search with its two fixed points takes about 2 s once per function. For a triple root the count is 40, against 94 for Brent and 34 for bisection.

A function that cannot be traced, because it raises, caches or continues a root with adaptive steps in Python, enters as `solvers.host(fun)`: a callback inside the same compiled search, about 0.1 s of compilation per new closure. The [boundary criteria](../coexistence/boundaries/criteria.py), the [soft temperatures](../coexistence/boundaries/transitions.py), the [window edges](../sublattice/scans/scan.py), the [restricted tangent](../filling/cuts.py) and the [polaron band minimum](../polaron/minimum.py) do this. An exception in the host function arrives as a `RuntimeError` quoting the original.

**The scalar minimum is slower than before.** Golden section shortens the interval by a fixed factor: the [stiffness minimum](../response/charge.py) takes 27 evaluations and 26 s to $10^{-7}$ in $T$, against 10 evaluations and 10 s for SciPy's bounded Brent search with parabolic steps. Both return $K=0.000858521109$; the two temperatures differ by $3\times10^{-8}$. Optimistix 0.1 places the first golden-section point as if the interval started at zero, so `solvers.minimum` shifts the abscissa.

## Why a few small JAX loops remain

The [mean-density equation](../../src/gaussianx/models/holstein/filling.py) is monotone and has an analytic bracket. It runs *inside* the compiled self-consistency loop. Stop when the occupation matches or no distinct floating-point midpoint remains. Separately require the actual returned state's filling to agree. On a $4\times4$ normal branch at $T=10^{-9}$, a fixed 48-step bisection could miss filling by $5.4\times10^{-7}$ even with zero outer residual. [Regression](../../test/variational/test_filling.py) also checks an unattainable tolerance. No chemical-potential perturbation or alternate solver is used to suppress this failure.
