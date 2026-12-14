# Choosing a numerical method

A projected equation, a minimum and a stationary branch are different problems. The variational state defines the tangent, including the moving-frame connection. A Hamiltonian defines the energy and observables. The numerical method acts on those equations, **not** on a model name. No solver is retried using a different algorithm.

| Question | Method | Independent check |
|---|---|---|
| Evolve a ray with a prescribed step or a per-step retraction | `run` or `trajectory`, fixed RK4 | Halve the step; compare observables and constraints. A retraction is part of the update, not output processing. |
| Evolve a smooth ODE with error control | [Diffrax](https://docs.kidger.site/diffrax/) through `diffeqsolve` | Check requested observation times and the phase, not only the endpoint. Check conserved quantities separately. |
| Find a stable self-consistent solution | Damped JAX fixed point | Check the undamped residual and the physical constraints. Small mixing can make a step small without approaching a root. |
| Track a saddle on CPU | [SciPy Newton–Krylov](https://docs.scipy.org/doc/scipy/reference/optimize.root-krylov.html) through `solvers.krylov_root` | Check the raw equations, number and signed order. Do not equate root-finding with minimization. |
| Continue an isolated, differentiable root on device | [Optimistix](https://docs.kidger.site/optimistix/) Newton with [Lineax](https://docs.kidger.site/lineax/) GMRES | Choose a matrix-free solve for the implicit adjoint too. Cross-check against a second method. |
| Differentiate a known stationary branch | `response.implicit_jvp`, JAX linearization and GMRES | Recompute the true linear residual, then compare with independently reoptimized neighbors. |
| Find a bracketed scalar crossing | SciPy `brentq` on the host | Check equality of the two grand potentials and distinct endpoint fillings. |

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

[Holstein example](../response/continuation.py): use the same $(\mathrm{state},\mu)$ PyTree for both methods. SciPy sees a flat array only at the host boundary; [the adapter](../../src/flowngs/solvers.py) uses one JIT residual with dynamic model parameters. Its finite-difference Jacobian step is a numerical option, **not** the density spacing in the physical response. This reference path transfers a vector at each evaluation. The compiled alternative calls `optimistix.root_find` directly on the [positive-temperature physical residual](../../src/flowngs/models/holstein/two_sublattice.py), without differentiating the eigenvectors of the preconditioner. The two paths have different domains. Do not use the latter at zero temperature, a change in support or a singular constrained root.

At $50\times50$, $g=5$, $\omega_b=10$, take the mixed and uniform roots at $T=.2$, $\nu=.60$ per spin. For each, change the filling to .60002 or .601, or heat to .21. All six full solutions agreed to $3\times10^{-12}$ in the maximum component difference. Neither solver was consistently faster on CPU. Optimistix 0.1.0 uses Lineax 0.1.1 GMRES for both Newton and implicit differentiation, not dense LU on 20,001 unknowns. Forward and reverse derivatives agree with the [independently checked slopes](../response/README.md).

Continuing the mixed seed through .60002, .601 and .605 produced an instructive counterexample. At .605 the solver succeeded, the raw residual passed, **and the staggered order vanished**. The resulting fields agreed with independently seeded uniform SC. We stopped the mixed trace there. This is branch identification, not an equilibrium phase boundary.

## Why a few small JAX loops remain

The [mean-density equation](../../src/flowngs/models/holstein/filling.py) is monotone and has an analytic bracket. It runs *inside* the compiled self-consistency loop. Stop when the occupation matches or no distinct floating-point midpoint remains. Separately require the actual returned state's filling to agree. On a $4\times4$ normal branch at $T=10^{-9}$, a fixed 48-step bisection could miss filling by $5.4\times10^{-7}$ even with zero outer residual. [Regression](../../test/variational/test_filling.py) also checks an unattainable tolerance. No chemical-potential perturbation or alternate solver is used to suppress this failure.
