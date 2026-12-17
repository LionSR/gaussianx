# Tangent-space excitations of a stationary variational state

[Library module](../../src/vargaussx/observable/tangent.py) · [Tests](../../test/variational/test_tangent.py) · [Dressed bond against exact levels](bond.py) · [Figure, $t=0.6$](hop0.6/bond.pdf) · [table](hop0.6/bond.csv) · [Figure, $t=0.2$](hop0.2/bond.pdf) · [table](hop0.2/bond.csv)

[Shi, Demler & Cirac, 1707.05902](https://arxiv.org/abs/1707.05902v1), Sec. II A 3 and App. A, describe excitations in the tangent plane of the variational ground state. Their Fig. 14 is a schematic of that plane, not data, so there is nothing to digitize. This directory implements the construction for any VarGaussX state with real- and imaginary-time equations of motion, and compares it with exact levels in one interacting model.

**Four different objects are easy to confuse.** They agree for a quadratic Hamiltonian in its Gaussian ground state and differ otherwise.

| Object | Definition | What it is good for |
|---|---|---|
| Linearized flow, `modes()` | Small oscillations of the projected real-time equations, $\dot{\delta x}=K\,\delta x$ | Collective frequencies. Respects conservation laws: a broken continuous symmetry gives an exact zero mode. Not a bound. |
| Projected Hamiltonian, `projected_modes()` | Eigenvalues $\mu$ of $H-E$ restricted to the tangent plane; the paper's $\mathbf L$, Eqs. (15)–(17) | Ritz values: $E+\mu_k\ge E_k^{\text{exact}}$ in ascending order. Carries the weights $Z_k(\omega)$. Does not restore zero modes. |
| Quasiparticle energies, `quasiparticle_energies` | Normal modes of the quadratic mean-field Hamiltonian $h_b$, $h_f$ at frozen fields | One-particle energies in the Gaussian frame. Their sums are tangent frequencies only without residual interaction. |
| Finite-time return amplitude | $\langle\Psi(0)|\Psi(t)\rangle$ along a nonlinear trajectory, [overlap benchmarks](../overlap/README.md) | Depends on the initial state and on the total phase; contains harmonics and beats. |

## Geometry from the equations of motion

Let $x^\mu$ be real parameters, $|V_\mu\rangle=(1-|\Psi\rangle\langle\Psi|)\,\partial_\mu|\Psi\rangle$ the centered tangent vectors and

$$
\langle V_\mu|V_\nu\rangle=\tfrac12\left(g_{\mu\nu}+i\,\omega_{\mu\nu}\right),
$$

with $g$ the real symmetric metric and $\omega$ the real antisymmetric symplectic form. Projecting $-(H-E)|\Psi\rangle$ and $-iH|\Psi\rangle$ on the tangent plane and using $\partial_\mu E=2\,\mathrm{Re}\langle V_\mu|H|\Psi\rangle$ gives

$$
g\,\partial_\tau x=-\partial E,\qquad \omega\,\partial_t x=-\partial E .
$$

The two projections of the paper's Eq. (11) are one complex equation only if the tangent plane is closed under multiplication by $i$. In real terms $J=-\omega^{-1}g$ must satisfy $J^2=-1$ (a Kähler manifold). Then real time is $J$ times imaginary time.

Every state class already implements both flows, and both are **linear in the energy differential**: $\partial_t x=P\,dE$ and $\partial_\tau x=-N\,dE$. The module differentiates the velocity of a linear probe energy $E_c(x)=c\cdot x$ with respect to $c$. This returns $P$ and $N$ exactly, for any state, with no model-specific code. Then

$$
\omega=-P^{-1},\qquad g=N^{-1},\qquad J=P\,g .
$$

`kahler_defect` reports $\max|J^2+1|$. It is below $10^{-11}$ for every pure state tested here, including the moving conditional displacement.

## Linearized flow

At a stationary point the Jacobian $K=\partial(\partial_t x)/\partial x$, taken by forward-mode differentiation of the existing `real_time_rhs`, maps the tangent plane to itself and

$$
K=P\,h,\qquad h=-\omega K ,
$$

where $h$ is the intrinsic second derivative of the energy on the manifold. The code checks that $h$ is symmetric (`hessian_asymmetry`). A mode $\delta x=\mathrm{Re}\,[v\,e^{-i w t}]$ solves

$$
(iP)\,h\,v=w\,v .
$$

For a strict minimum $h$ is positive definite. This is a Hermitian-definite pencil. `tangent.definite_pencil` factors $h=LL^T$ and solves the Hermitian problem $L^T(iP)L\,y=w\,y$ with $v=L^{-T}y$, normalized to $v^\dagger h v=1$: the frequencies are real and come in pairs $\pm w$, of which one is returned. A failed Cholesky factorization marks $h$ as not positive definite. Then $K$ is passed to `jax.numpy.linalg.eig` (CPU only), the frequencies may be complex, and the null space of $K$ is returned as `zero_modes`.

## Projected Hamiltonian

Expand the energy along a tangent vector $|\delta\rangle=\delta^\mu|V_\mu\rangle$:

$$
\tfrac12\,h(\delta,\delta)=\langle\delta|(H-E)|\delta\rangle+\mathrm{Re}\,\langle\Psi|(H-E)\,|\mathrm{I\!I}(\delta,\delta)\rangle .
$$

$\mathrm{I\!I}$ is the part of the second derivative of the state normal to the tangent plane. On a Kähler manifold $\mathrm{I\!I}(J\delta,J\delta)=-\mathrm{I\!I}(\delta,\delta)$, while the first term is unchanged by $\delta\to J\delta$. So the $J$-invariant part

$$
h_+=\tfrac12\left(h+J^{T}hJ\right),\qquad h_+(\delta,\delta)=2\,\langle\delta|(H-E)|\delta\rangle
$$

is the projected Hamiltonian, and `projected_modes()` solves the same pencil with $h_+$. The remainder $h_-$ couples $(H-E)|\Psi\rangle$ to doubly displaced states. In complex coordinates $h_+$ and $h_-$ are the blocks $A$ and $B$ of a generalized random-phase problem.

**The paper's Eq. (14), $\mathbf G\,d_t\epsilon=-i\mathbf M\epsilon$, is the projected Hamiltonian, not the linearized equation of motion.** Its derivation in App. A keeps the projector fixed at the stationary point, which drops $h_-$. The two coincide when $h_-=0$, in particular when $|\Psi\rangle$ is an exact eigenstate. See also [Hackl et al., 2004.01015](https://arxiv.org/abs/2004.01015), Sec. 4, which treats the two spectra separately.

At a stationary point $\langle V_\mu|H|\Psi\rangle=0$, so $H$ restricted to $\mathrm{span}\{\Psi\}\oplus$ tangent plane is block diagonal with eigenvalues $E$ and $E+\mu_k$. If all $\mu_k>0$, min–max gives $E+\mu_k\ge E_k^{\text{exact}}$ for the $k$-th excited level. The weight of a tangent direction on each projected mode, `weights(modes, direction)`, is the paper's $Z_k(\omega)$, Eq. (17).

## Null directions

| Kind | Example | Treatment |
|---|---|---|
| Constraint | A stored covariance has $2N\times 2N$ entries; symmetry and purity leave fewer | The tangent plane is the range of $P$ (`tangent.column_space`, singular values above `rtol` times the largest). The complement is discarded before any eigenproblem. `leakage` verifies that $K$ does not leave the plane, and mode residuals are evaluated in the full stored coordinates. |
| Pure gauge | A parameter that does not change the state, e.g. the control of a gate with $\langle n_j\rangle\in\{0,1\}$ | Not regularized. The gate projection divides by $\nu_j(1-\nu_j)$; such a chart must be reduced first. |
| Physical zero mode | Broken continuous symmetry, or a degenerate family of minima | $h$ is only semidefinite. A symmetry generator $Q$ with $[H,Q]=0$ gives the null vector $\partial_\theta x$ and one nilpotent block of $K$. Reported, never removed. |

## Moving frame

For $|\Psi\rangle=U(w)\,|\mathrm{GS}\rangle$ the tangent vectors are $U\,(O+\partial_{\mathrm{GS}})|\mathrm{GS}\rangle$ with $O=U^\dagger dU$. For the [conditional displacement](../moving_frame/README.md#two-quadratures-one-control) $U=\exp(iR^Tw\,n_j)$,

$$
O=i\,(R-\sigma w)^Tdw\;n_j
 =\underbrace{i\left[(\Delta_R-\sigma w)^Tdw\;n_j+\nu_j\,\delta R^Tdw\right]}_{\text{Gaussian}}
 +\,i\,\delta R^Tdw\,\delta n_j ,
$$

with $\nu_j=\langle n_j\rangle$. The bracket is an orbital phase and a displacement, both already tangent to the Gaussian reference. The parameter direction $(C(dw),dw)$, in which the reference moves by the compensating connection $C$, therefore has the tangent vector $U\,i\,\delta R^Tdw\,\delta n_j|\mathrm{GS}\rangle$ alone. It is orthogonal to every Gaussian tangent vector, and the Gram matrix splits:

$$
\tfrac12(g+i\omega)=\tfrac12(g+i\omega)_{\mathrm{Gaussian}}\;\oplus\;\nu_j(1-\nu_j)\,(\Gamma_b+i\sigma).
$$

A varying gate enters the excitation problem in three places: two more real tangent directions per oscillator, here the state $U\,\delta R\,\delta n_j|\mathrm{GS}\rangle$; the connection inside $K$, because $K$ differentiates the complete flow; and blocks of $h$ that couple gate and reference. `test_moving_frame_block_of_the_gram_matrix` recovers the displayed block, and its orthogonality to the Gaussian block in both $g$ and $\omega$, from the probe construction at an interacting stationary point. A frozen gate, `operator.InFrame`, keeps only the Gaussian block.

## Checks in the test suite

`JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q test/variational/test_tangent.py` (14 tests, about 40 s).

| Check | Result |
|---|---|
| $H=(k_xx^2+k_pp^2)/4$ on coherent states | Flow gives the exact $\sqrt{k_xk_p}$; projection gives $(k_x+k_p)/2$, the energy of $b^\dagger|0\rangle$ |
| Same $H$, squeezed vacuum; two coupled oscillators | Both spectra give $\Omega_i$, $2\Omega_i$, $\Omega_1+\Omega_2$ within $10^{-8}$ |
| Random BdG Hamiltonian, three modes | Both spectra give the pair energies $\epsilon_i+\epsilon_j$ within $10^{-13}$; rank 6 of 72 stored numbers |
| Metric | $1-|\langle\Psi(x)|\Psi(x+d)\rangle|^2=d^Tg\,d/2$ from the independent overlap code, relative $10^{-5}$ |
| Return probability | $1-|\langle\Psi(0)|\Psi(t)\rangle|^2=\Delta^Tg\Delta/2$, $\Delta=\delta x(t)-\delta x(0)$: beats at sums and differences of mode frequencies |
| Two-site attractive Hubbard pair state, $U=-3$, $\mu=0.2$ from half filling | One null vector equal to the phase rotation $i[N,\Gamma_f]$; exact $\eta$-pair frequency $2\mu$; all six projected levels gapped; same spectra at a rotated pair phase |
| Atomic limit with a moving gate, $\epsilon=g^2/\omega$ | Frequencies $\omega,\omega,2\omega$ within $10^{-12}$ and a flat pair that moves only the orbital |
| Interacting bond | Same spectra in rescaled oscillator coordinates with the opposite hopping gauge, while $g$ and $\omega$ differ as matrices |
| Nonlinear flow | A state displaced by $10^{-4}$ along each mode follows $\mathrm{Re}[v e^{-iwt}]$ to $t=2$ within $2\times10^{-7}$ |

Residuals $\lVert Kv+iwv\rVert/\lVert v\rVert$ in stored coordinates are below $10^{-9}$ in all cases and are limited by the stationarity of the relaxed state.

## One electron on a bond with one oscillator

$$
H=-t\,(c_0^\dagger c_1+\text{h.c.})+\omega_b\,b^\dagger b+g\,x\,n_0,\qquad x=b+b^\dagger,\quad \omega_b=1 .
$$

The state is a product Gaussian dressed by a moving `ConditionalWeyl` gate on orbital 0: eight real tangent directions, four complex modes. They are $U b^\dagger|\mathrm{GS}\rangle$, $U b^\dagger b^\dagger|\mathrm{GS}\rangle$, the orbital flip, and the flip with one oscillator quantum.

The control is exact diagonalization on 80 oscillator levels, run on the TQO cluster (job 7989503, 2 min, CPU). The stored tables predate the move of the library and of this script from SciPy to JAX linear algebra; a rerun of either version on an Apple M5 differs from them by at most $3.9\times10^{-9}$ (weights) and the two versions from each other by $10^{-10}$, the last stored digit. The six lowest gaps change by less than $10^{-13}$ at 160 levels. The same job builds the variational ket and its tangent vectors in Fock space by central differences, using only the optimized parameters. This shares no Wick contraction, connection or gradient with the library.

| Quantity, over 21 couplings $g\le2$ and both hoppings | Largest value |
|---|---|
| Gram matrix, Fock space minus $(g+i\omega)/2$ | $1.9\times10^{-8}$ (difference step $10^{-4}$) |
| Projected levels, Fock space minus `projected_modes()` | $6.4\times10^{-10}$ |
| Energy, Fock space minus Wick | $7.8\times10^{-13}$ |
| Stationarity, leakage, mode residual | $1.2\times10^{-11}$, $1.8\times10^{-11}$, $2.6\times10^{-11}$ |
| Kähler defect | $1.5\times10^{-12}$ |
| Violations of $E+\mu_k\ge E_k^{\text{exact}}$ | none |

The first two rows verify the metric, the symplectic form and the identification of $h_+$ with the projected Hamiltonian, including the moving frame.

Lowest two excitations at $t=0.6$. "Frozen" is the linearized flow with the gate held at its optimum (three modes). "Quasiparticle" is the sorted set $\{\tilde\omega_b,\,2\tilde\omega_b,\,\epsilon_1+\epsilon_2\}$ from the mean-field matrices in that frame. Weight is the norm of the exact eigenstate inside $\mathrm{span}\{\Psi\}\oplus$ tangent plane.

| $g$ | Exact 1 | Flow | Projected | Frozen | Quasiparticle | Weight 1 | Exact 2 | Flow | Projected | Weight 2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.286 | 0.9214 | 0.9214 | 0.9214 | 0.9215 | 1.0101 | 1.0000 | 1.2812 | 1.2813 | 1.2813 | 1.0000 |
| 0.571 | 0.8109 | 0.8110 | 0.8111 | 0.8129 | 1.0378 | 0.9999 | 1.4231 | 1.4237 | 1.4237 | 0.9996 |
| 0.857 | 0.7886 | 0.7881 | 0.7888 | 0.8038 | 1.0571 | 0.9998 | 1.4624 | 1.4766 | 1.4769 | 0.9879 |
| 1.143 | 0.8805 | 0.8839 | 0.8859 | 0.9014 | 1.0409 | 0.9965 | 1.5401 | 1.6280 | 1.6301 | 0.9211 |
| 1.524 | 0.9677 | 0.9693 | 0.9701 | 0.9727 | 1.0166 | 0.9987 | 1.8629 | 1.9151 | 1.9162 | 0.9437 |
| 2.000 | 0.9916 | 0.9919 | 0.9920 | 0.9924 | 1.0058 | 0.9999 | 1.9769 | 1.9812 | 1.9813 | 0.9981 |

- **Lowest excitation.** The linearized flow stays within $0.0038$ of the exact gap at $t=0.6$ (0.42%) and within $0.016$ at $t=0.2$ (1.8%, at $g=0.95$). It lies *below* the exact gap at two couplings for $t=0.6$ and one for $t=0.2$: it is not a bound. The frozen gate errs by up to $0.023$ and $0.090$, the quasiparticle energies by up to $0.27$ and $0.23$. The quasiparticle set has no level repulsion between the oscillator and the orbital flip.
- **Second excitation.** Agreement to $6\times10^{-4}$ for $g\le0.57$ at $t=0.6$, then errors up to $0.11$ ($t=0.6$) and $0.21$ ($t=0.2$) at $g=1.24$, where the exact state keeps 0.90 and 0.84 of its norm in the tangent plane.
- **Flow against projection.** The projected levels exceed the flow frequencies by at most $0.009$ and $0.011$. The difference is $h_-$, which is driven by the energy variance (at most $2.2\times10^{-3}$).
- **Third and fourth modes.** For $g\gtrsim0.5$ these are not the third and fourth exact levels. They follow the dressed orbital flip, whose energy grows as $g^2/\omega_b$ and reaches 5.84 and 9.44 at $g=2$, $t=0.6$. The exact levels 3 and 4 there are $2.94$ and $3.78$, with weights $0.011$ and $0.044$ in the tangent plane. The figure shows the two modes rising through the exact ladder. Exact levels above the sixth were not tabulated, so no exact partner of these modes is identified at large $g$.

## What the projection cannot represent

- **States outside the plane.** Three or more oscillator quanta, or two quanta with a flip, are absent. The number of modes equals the number of complex tangent directions, four here, independent of coupling. Exact levels beyond that are either missed or merged.
- **Line shapes.** The spectrum is a finite set of real frequencies. There is no damping, continuum or multi-phonon sideband unless the parameter count grows with system size, and no rigorous width.
- **Odd fermion parity.** Tangent vectors of a Gaussian fermion state contain pairs of quasiparticles. Single-particle addition or removal is not in the plane; that information is in $h_f$ and in a return amplitude with an injected particle.
- **Bounds from the flow.** Only the projected levels are Ritz values, and their bound is relative to the *exact* ground energy plus the variational error $E-E_0$.
- **Large amplitudes.** Frequencies are those of infinitesimal oscillations. A finite displacement samples the nonlinear flow; its return amplitude has harmonics and an overall phase $e^{-iEt}$ that the linearization does not contain.
- **Observables.** A mode predicts the linear response of expectation values that vary at first order along the manifold. Matrix elements to states outside the plane, and sum rules, are not controlled.

## Finite temperature

Everything above assumes a pure state. For a mixed Gaussian reference three things change.

1. The real-time flow preserves the spectrum of $\rho$. The range of $P$ is the isospectral orbit, and the symplectic eigenvalues or occupations are Casimirs. `modes()` still applies and returns the frequencies of the projected von Neumann equation on the orbit. For free fermions at $T>0$ the test finds the particle–hole lines $|\epsilon_i-\epsilon_j|$ in addition to $\epsilon_i+\epsilon_j$.
2. Relaxation moves the spectrum and follows the free energy $E-TS$, not $E$. It needs a metric on mixed states, which is a choice (purification, Bures or Kubo–Mori), and the directions transverse to the orbit. The pure-state mobility is not tangent to the orbit. `kahler_defect` is of order one and `projected_modes()` refuses.
3. There is no projected Hamiltonian with a variational bound. Its analogue is a projected Liouvillian on a purification, with signed weights set by occupation differences.

Only item 1 is implemented, and only checked for free fermions and one oscillator.

## Reproduce

~~~sh
uv pip install -e '.[benchmarks]'
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q test/variational/test_tangent.py
# Exact diagonalization: on a compute node, about one minute per hopping.
JAX_PLATFORMS=cpu python -B -m benchmarks.tangent.bond --hop 0.6 --output benchmarks/tangent/hop0.6
JAX_PLATFORMS=cpu python -B -m benchmarks.tangent.bond --hop 0.2 --output benchmarks/tangent/hop0.2
# Redraw a figure from its stored table without diagonalizing:
JAX_PLATFORMS=cpu python -B -m benchmarks.tangent.bond --hop 0.6 --output benchmarks/tangent/hop0.6 --no-exact
~~~

## Limits

- Dense JAX linear algebra on the full Jacobian: intended for tens to a few thousand stored parameters. No matrix-free or lattice-momentum reduction. Ranks and modes are selected on the host, so `linearize` and `modes` are not traceable; `definite_pencil`, `column_space` and `null_space` are the kernels. Each new matrix size compiles once (about a second in total).
- States without `real_time_rhs`, such as the momentum-only `LangFirsov` chart, have a metric but no symplectic form here; they are not supported.
- The indefinite branch uses a general eigensolver, which JAX provides on CPU only. A nilpotent zero-mode block limits nearby eigenvalues to square-root precision; `zero_rtol` (default $10^{-6}$) separates them.
- The interacting comparison is one model with one oscillator and one electron. No lattice, no many-electron case and no comparison with published spectra, since the paper gives none.
