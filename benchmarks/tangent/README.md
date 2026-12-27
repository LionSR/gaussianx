# Tangent-space excitations of a stationary variational state

[Library module](../../src/gaussianx/observable/tangent.py) · [Tests](../../test/variational/test_tangent.py) · [Dressed bond against exact levels](bond.py) · [Figure](hop0.6/bond.pdf) for $t=0.6$ · [table](hop0.6/bond.csv) · [Figure](hop0.2/bond.pdf) for $t=0.2$ · [table](hop0.2/bond.csv)

- **Target:** Tangent-space excitation spectra—both linearized real-time flow (`modes()`) and projected Hamiltonian (`projected_modes()`)—for any stationary `gaussianx` state with real- and imaginary-time flows, implementing [Shi, Demler & Cirac, `arXiv:1707.05902v1`](https://arxiv.org/abs/1707.05902v1), Sec. II A 3 and App. A (their Fig. 14 is a conceptual schematic of the tangent plane).
- **Main results:** Across $21$ couplings ($g \le 2$) on the interacting one-electron, one-oscillator bond ($t = 0.6$ and $t = 0.2$, moving `ConditionalWeyl` gate), the probe-constructed Gram matrix and projected levels match direct Fock-space central differences to $1.9\times 10^{-8}$ and $6.4\times 10^{-10}$ with zero Ritz-bound violations. Linearized flow tracks the exact lowest excitation within $0.0038$ ($0.42$%) at $t = 0.6$ and $0.016$ ($1.8$%) at $t = 0.2$, versus errors up to $0.090$ for a frozen gate and $0.27$ for mean-field quasiparticle energies.
- **Run** from the repository root:

~~~sh
uv pip install -e '.[benchmarks]'
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q test/variational/test_tangent.py
# Exact diagonalization: about one minute per hopping on CPU.
JAX_PLATFORMS=cpu python -B -m benchmarks.tangent.bond --hop 0.6 --output benchmarks/tangent/hop0.6
JAX_PLATFORMS=cpu python -B -m benchmarks.tangent.bond --hop 0.2 --output benchmarks/tangent/hop0.2
# Redraw a figure from its stored table without diagonalizing:
JAX_PLATFORMS=cpu python -B -m benchmarks.tangent.bond --hop 0.6 --output benchmarks/tangent/hop0.6 --no-exact
~~~

**Four distinct excitation objects** coincide for a quadratic Hamiltonian in its Gaussian ground state and differ for interacting systems:

| Object | Definition | Role and properties |
|---|---|---|
| Linearized flow, `modes()` | Small oscillations of the projected real-time equations, $\dot{\delta x}=K\thinspace\delta x$ | Collective frequencies. Respects conservation laws: a broken continuous symmetry yields an exact zero mode. Unconstrained by a variational upper bound. |
| Projected Hamiltonian, `projected_modes()` | Eigenvalues $\mu$ of $H-E$ restricted to the tangent plane; the paper's $\mathbf L$, Eqs. (15)–(17) | Ritz upper bounds: $E+\mu_k\ge E_k^{\mathrm{exact}}$ in ascending order. Carries spectral weights $Z_k(\omega)$. Broken continuous symmetries remain gapped. |
| Quasiparticle energies, `quasiparticle_energies` | Normal modes of the quadratic mean-field Hamiltonian $h_b$, $h_f$ at frozen fields | One-particle energies in the Gaussian frame. Sums match tangent frequencies in the limit of zero residual interaction. |
| Finite-time return amplitude | $\langle\Psi(0)\vert \Psi(t)\rangle$ along a nonlinear trajectory, [overlap benchmarks](../overlap/README.md) | Depends on the initial state and total phase; contains harmonics and beats. |

## Geometry from the equations of motion

Let $x^\mu$ be real parameters, $|V_\mu\rangle = (1 - |\Psi\rangle\langle\Psi|)\thinspace\partial_\mu|\Psi\rangle$ the centered tangent vectors, and

$$
\langle V_\mu|V_\nu\rangle=\tfrac12\left(g_{\mu\nu}+i\thinspace\omega_{\mu\nu}\right),
$$

with real symmetric metric $g$ and real antisymmetric symplectic form $\omega$. Projecting $-(H - E)|\Psi\rangle$ and $-iH|\Psi\rangle$ onto the tangent plane and using $\partial_\mu E = 2\thinspace\mathrm{Re}\langle V_\mu|H|\Psi\rangle$ yields

$$
g\thinspace\partial_\tau x=-\partial E,\qquad \omega\thinspace\partial_t x=-\partial E .
$$

The two projections of the paper's Eq. (11) merge into one complex equation if and only if the tangent plane is closed under multiplication by $i$: in real coordinates, $J = -\omega^{-1} g$ satisfies $J^2 = -1$ (a Kähler manifold), so real time is $J$ applied to imaginary time.

Every state class implements both flows linearly in the energy differential: $\partial_t x = P\thinspace dE$ and $\partial_\tau x = -N\thinspace dE$. Differentiating the velocity of a linear probe energy $E_c(x) = c\cdot x$ with respect to $c$ recovers $P$ and $N$ directly for any state with no model-specific code, giving

$$
\omega=-P^{-1},\qquad g=N^{-1},\qquad J=P\thinspace g .
$$

`kahler_defect` reports $\max|J^2 + 1|$, which stays below $10^{-11}$ for every pure state tested here, including the moving conditional displacement.

## Linearized flow

At a stationary point, the Jacobian $K = \partial(\partial_t x)/\partial x$ (computed by forward-mode differentiation of `real_time_rhs`) preserves the tangent plane and satisfies

$$
K=P\thinspace h,\qquad h=-\omega K ,
$$

where $h$ is the intrinsic energy Hessian on the manifold (symmetry is verified via `hessian_asymmetry`). A normal mode $\delta x = \mathrm{Re}\thinspace[v\thinspace e^{-iwt}]$ solves

$$
(iP)\thinspace h\thinspace v=w\thinspace v .
$$

At a strict minimum, $h$ is positive definite, making this a Hermitian-definite pencil. `tangent.definite_pencil` factors $h = LL^T$ and solves the Hermitian eigenproblem $L^T(iP)L\thinspace y = w\thinspace y$ with $v = L^{-T}y$ normalized to $v^\dagger h v = 1$, returning one positive frequency from each real pair $\pm w$. When Cholesky factorization fails ($h$ indefinite or semidefinite), the solver falls back to `jax.numpy.linalg.eig` (CPU only), permitting complex frequencies and returning the null space of $K$ as `zero_modes`.

## Projected Hamiltonian

Expanding the energy along a tangent vector $|\delta\rangle = \delta^\mu |V_\mu\rangle$ gives

$$
\tfrac12\thinspace h(\delta,\delta)=\langle\delta|(H-E)|\delta\rangle+\mathrm{Re}\thinspace\langle\Psi|(H-E)\thinspace|\mathrm{II}(\delta,\delta)\rangle ,
$$

where $\mathrm{II}$ is the normal component of the second derivative of the state. On a Kähler manifold, $\mathrm{II}(J\delta, J\delta) = -\mathrm{II}(\delta, \delta)$ while the first term is invariant under $\delta \to J\delta$. Taking the $J$-invariant part isolates the projected Hamiltonian:

$$
h_+=\tfrac12\left(h+J^{T}hJ\right),\qquad h_+(\delta,\delta)=2\thinspace\langle\delta|(H-E)|\delta\rangle .
$$

`projected_modes()` solves the same pencil with $h_+$, while the remainder $h_-$ couples $(H - E)|\Psi\rangle$ to doubly displaced states. In complex coordinates, $h_+$ and $h_-$ correspond to the $A$ and $B$ blocks of a generalized random-phase approximation.

**The paper's Eq. (14), $\mathbf{G}\thinspace d_t\epsilon = -i\mathbf{M}\epsilon$, gives the projected Hamiltonian spectrum ($h_+$).** Because its App. A derivation holds the tangent projector fixed at the stationary point, it drops $h_-$; the projected spectrum and the linearized flow agree when $h_- = 0$, in particular at an exact eigenstate. [Hackl et al., `arXiv:2004.01015`](https://arxiv.org/abs/2004.01015), Sec. 4 treats both spectra separately.

At a stationary point $\langle V_\mu|H|\Psi\rangle = 0$, so $H$ restricted to $\mathrm{span}\lbrace\Psi\rbrace \oplus T\mathcal{M}$ is block diagonal with eigenvalues $E$ and $E + \mu_k$. Whenever all $\mu_k > 0$, the min–max theorem guarantees $E + \mu_k \ge E_k^{\mathrm{exact}}$ for the $k$-th excited level. The weight of a tangent direction on each projected mode, `weights(modes, direction)`, computes the paper's $Z_k(\omega)$ (Eq. 17).

## Null directions

| Kind | Example | Treatment |
|---|---|---|
| Constraint | A stored covariance has $2N\times 2N$ entries; symmetry and purity leave fewer | The tangent plane is the range of $P$ (`tangent.column_space`, singular values above `rtol` times the largest). The complement is discarded before any eigenproblem. `leakage` verifies that $K$ leaves the plane invariant, and mode residuals are evaluated in the full stored coordinates. |
| Pure gauge | A parameter that leaves the state unchanged, such as a gate control with $\langle n_j\rangle\in\lbrace0,1\rbrace$ | Unregularized by the solver: the gate projection divides by $\nu_j(1-\nu_j)$, so gauge-degenerate charts must be reduced before linearization. |
| Physical zero mode | Broken continuous symmetry, or a degenerate family of minima | $h$ is semidefinite. A symmetry generator $Q$ with $[H,Q]=0$ yields the null vector $\partial_\theta x$ and one nilpotent block of $K$, reported explicitly in `zero_modes` and retained in the spectrum. |

## Moving frame

For $|\Psi\rangle = U(w)\thinspace|\mathrm{GS}\rangle$, tangent vectors take the form $U(O + \partial_{\mathrm{GS}})|\mathrm{GS}\rangle$ with $O = U^\dagger dU$. For the [conditional displacement](../moving_frame/README.md#two-quadratures-one-control) $U = \exp(i R^T w\thinspace n_j)$,

$$
O=i\thinspace(R-\sigma w)^Tdw~n_j
 =\underbrace{i\left[(\Delta_R-\sigma w)^Tdw~n_j+\nu_j\thinspace\delta R^Tdw\right]}_{\text{Gaussian}}
 +\thinspace i\thinspace\delta R^Tdw\thinspace\delta n_j ,
$$

with $\nu_j = \langle n_j\rangle$. The bracketed terms are an orbital phase and a displacement, both already tangent to the Gaussian reference. Along the horizontal direction $(C(dw), dw)$ where the reference tracks the compensating connection $C$, the tangent vector reduces purely to $U\thinspace i\thinspace\delta R^T dw\thinspace\delta n_j|\mathrm{GS}\rangle$, orthogonal to every Gaussian tangent vector, so the Gram matrix splits:

$$
\tfrac12(g+i\omega)=\tfrac12(g+i\omega)_{\mathrm{Gaussian}}~\oplus~\nu_j(1-\nu_j)\thinspace(\Gamma_b+i\sigma).
$$

A moving gate enters the excitation spectrum in three places: two additional real tangent directions per oscillator ($U\thinspace\delta R\thinspace\delta n_j|\mathrm{GS}\rangle$), the connection inside $K$ from differentiating the full flow, and off-diagonal blocks of $h$ coupling gate and reference. `test_moving_frame_block_of_the_gram_matrix` recovers this block and its orthogonality to the Gaussian block in both $g$ and $\omega$ from the probe construction at an interacting stationary point, while a frozen gate (`operator.InFrame`) retains only the Gaussian block.

## Checks in the test suite

`test/variational/test_tangent.py` runs 14 tests in about $40\text{ s}$ on CPU:

| Check | Result |
|---|---|
| $H=(k_xx^2+k_pp^2)/4$ on coherent states | Flow gives the exact $\sqrt{k_xk_p}$; projection gives $(k_x+k_p)/2$, the energy of $b^\dagger\vert 0\rangle$ |
| Same $H$, squeezed vacuum; two coupled oscillators | Both spectra give $\Omega_i$, $2\Omega_i$, $\Omega_1+\Omega_2$ within $10^{-8}$ |
| Random BdG Hamiltonian, three modes | Both spectra give the pair energies $\epsilon_i+\epsilon_j$ within $10^{-13}$; rank 6 of 72 stored numbers |
| Metric | $1-\vert \langle\Psi(x)\vert \Psi(x+d)\rangle\vert^2=d^Tg\thinspace d/2$ from the independent overlap code, relative $10^{-5}$ |
| Return probability | $1-\vert \langle\Psi(0)\vert \Psi(t)\rangle\vert^2=\Delta^Tg\Delta/2$, $\Delta=\delta x(t)-\delta x(0)$: beats at sums and differences of mode frequencies |
| Two-site attractive Hubbard pair state, $U=-3$, $\mu=0.2$ from half filling | One null vector equal to the phase rotation $i[N,\Gamma_f]$; exact $\eta$-pair frequency $2\mu$; all six projected levels gapped; same spectra at a rotated pair phase |
| Atomic limit with a moving gate, $\epsilon=g^2/\omega$ | Frequencies $\omega,\omega,2\omega$ within $10^{-12}$ and a flat pair that moves only the orbital |
| Interacting bond | Same spectra in rescaled oscillator coordinates with the opposite hopping gauge, while $g$ and $\omega$ differ as matrices |
| Nonlinear flow | A state displaced by $10^{-4}$ along each mode follows $\mathrm{Re}[v e^{-iwt}]$ to $t=2$ within $2\times10^{-7}$ |

Mode residuals $\lVert Kv + iwv\rVert / \lVert v\rVert$ in stored coordinates remain below $10^{-9}$ in every test, limited by the stationarity of the relaxed ground state.

## One electron on a bond with one oscillator

$$
H=-t\thinspace(c_0^\dagger c_1+\text{h.c.})+\omega_b\thinspace b^\dagger b+g\thinspace x\thinspace n_0,\qquad x=b+b^\dagger,\quad \omega_b=1 .
$$

The variational state is a product Gaussian dressed by a moving `ConditionalWeyl` gate on orbital $0$, giving eight real tangent directions (four complex modes): $U b^\dagger|\mathrm{GS}\rangle$, $U b^\dagger b^\dagger|\mathrm{GS}\rangle$, the orbital flip, and the orbital flip combined with one oscillator quantum.

Exact diagonalization on $80$ oscillator levels ($2\text{ min}$ on a CPU node; six lowest gaps shift by less than $10^{-13}$ at $160$ levels) provides the control. The same run constructs the variational ket and its tangent vectors directly in Fock space via central differences using only the optimized parameters, sharing no Wick contractions, connections, or gradients with the library.

The stored CSV tables predate the migration of the library and script from SciPy to JAX linear algebra; rerunning either version on an Apple M5 matches the stored tables within $3.9\times 10^{-9}$ (weights), and the two versions agree with each other to $10^{-10}$ (the last stored digit).

| Quantity, over 21 couplings $g\le2$ and both hoppings | Largest value |
|---|---|
| Gram matrix, Fock space minus $(g+i\omega)/2$ | $1.9\times10^{-8}$ (difference step $10^{-4}$) |
| Projected levels, Fock space minus `projected_modes()` | $6.4\times10^{-10}$ |
| Energy, Fock space minus Wick | $7.8\times10^{-13}$ |
| Stationarity, leakage, mode residual | $1.2\times10^{-11}$, $1.8\times10^{-11}$, $2.6\times10^{-11}$ |
| Kähler defect | $1.5\times10^{-12}$ |
| Violations of $E+\mu_k\ge E_k^{\mathrm{exact}}$ | none |

The first two rows independently confirm the metric, the symplectic form, and the identification of $h_+$ with the projected Hamiltonian in the moving frame.

Lowest two excitations at $t = 0.6$ (`Frozen` holds the gate fixed at its optimum, leaving three modes; `Quasiparticle` lists the sorted set $\lbrace\tilde\omega_b, 2\tilde\omega_b, \epsilon_1 + \epsilon_2\rbrace$ from the mean-field matrices in that frame; `Weight` is the norm of the exact eigenstate inside $\mathrm{span}\lbrace\Psi\rbrace \oplus T\mathcal{M}$):

| $g$ | Exact 1 | Flow | Projected | Frozen | Quasiparticle | Weight 1 | Exact 2 | Flow | Projected | Weight 2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.286 | 0.9214 | 0.9214 | 0.9214 | 0.9215 | 1.0101 | 1.0000 | 1.2812 | 1.2813 | 1.2813 | 1.0000 |
| 0.571 | 0.8109 | 0.8110 | 0.8111 | 0.8129 | 1.0378 | 0.9999 | 1.4231 | 1.4237 | 1.4237 | 0.9996 |
| 0.857 | 0.7886 | 0.7881 | 0.7888 | 0.8038 | 1.0571 | 0.9998 | 1.4624 | 1.4766 | 1.4769 | 0.9879 |
| 1.143 | 0.8805 | 0.8839 | 0.8859 | 0.9014 | 1.0409 | 0.9965 | 1.5401 | 1.6280 | 1.6301 | 0.9211 |
| 1.524 | 0.9677 | 0.9693 | 0.9701 | 0.9727 | 1.0166 | 0.9987 | 1.8629 | 1.9151 | 1.9162 | 0.9437 |
| 2.000 | 0.9916 | 0.9919 | 0.9920 | 0.9924 | 1.0058 | 0.9999 | 1.9769 | 1.9812 | 1.9813 | 0.9981 |

- **Lowest excitation:** Linearized flow stays within $0.0038$ of the exact gap at $t = 0.6$ ($0.42$%) and within $0.016$ at $t = 0.2$ ($1.8$%, at $g = 0.95$). It dips below the exact gap at two couplings for $t = 0.6$ and one for $t = 0.2$, confirming that linearized flow frequencies carry no Ritz upper bound. By comparison, the frozen gate errs by up to $0.023$ ($t = 0.6$) and $0.090$ ($t = 0.2$), and quasiparticle energies err by up to $0.27$ and $0.23$ because they omit level repulsion between the oscillator and the orbital flip.
- **Second excitation:** Agreement stays within $6\times 10^{-4}$ for $g \le 0.57$ at $t = 0.6$, reaching errors up to $0.11$ ($t = 0.6$) and $0.21$ ($t = 0.2$) near $g = 1.24$, where the exact eigenstate retains $0.90$ and $0.84$ of its norm inside the tangent plane.
- **Flow vs. projection:** Projected levels exceed flow frequencies by at most $0.009$ ($t = 0.6$) and $0.011$ ($t = 0.2$). The gap comes from $h_-$, driven by the ground-state energy variance (at most $2.2\times 10^{-3}$).
- **Third and fourth modes:** For $g \gtrsim 0.5$, these branches follow the dressed orbital flip—growing as $g^2/\omega_b$ and reaching $5.84$ and $9.44$ at $g = 2$, $t = 0.6$—and rise past the third and fourth exact levels ($2.94$ and $3.78$, which carry weights $0.011$ and $0.044$ in the tangent plane). Because exact levels above the sixth were omitted from the table, exact partners of these modes at large $g$ remain unassigned.

## Scope of the tangent-space approximation

- **Subspace truncation:** The tangent plane has fixed dimension equal to the number of complex tangent directions (four here, independent of coupling), omitting states with three or more oscillator quanta or two quanta with an orbital flip; higher exact levels are absent or merged into the available modes.
- **Discrete real spectrum:** For a finite parameter count, the spectrum consists of discrete real frequencies; representing damping, continua, or multi-phonon sidebands requires growing the parameter count with system size.
- **Even fermion parity:** Gaussian fermion tangent vectors span quasiparticle pairs; single-particle addition and removal live in $h_f$ and in return amplitudes with an injected particle.
- **Variational upper bounds:** Ritz bounds apply specifically to `projected_modes()`, measured relative to the exact ground-state energy plus the variational error $E - E_0$.
- **Infinitesimal amplitudes:** Linearization describes infinitesimal oscillations; finite displacements sample the nonlinear flow, producing harmonics and the global phase $e^{-iEt}$.
- **Linear-response observables:** Tangent modes predict linear response for expectation values that vary at first order along the manifold; matrix elements to orthogonal states and full sum rules lie outside the tangent plane.

## Finite temperature

Everything above assumes a pure reference state. For a mixed Gaussian state, three aspects change:

1. **Isospectral real-time flow:** Real-time dynamics preserve the spectrum of $\rho$, so the range of $P$ is the isospectral orbit with symplectic eigenvalues or occupations as Casimirs. `modes()` still applies and returns the frequencies of the projected von Neumann equation on this orbit (for free fermions at $T > 0$, the test recovers particle–hole lines $|\epsilon_i - \epsilon_j|$ alongside $\epsilon_i + \epsilon_j$).
2. **Thermal relaxation and metric choice:** Relaxation modifies the spectrum by descending the free energy $E - TS$, requiring a mixed-state metric (purification, Bures, or Kubo–Mori) and directions transverse to the orbit. Because the pure-state mobility leaves the orbit, `kahler_defect` is $O(1)$ and `projected_modes()` refuses mixed states.
3. **Projected Liouvillian:** Without a pure-state Hamiltonian bound, the finite-temperature analog is a projected Liouvillian on a purification with signed weights determined by occupation differences.

Only item 1 is currently implemented, tested on free fermions and a single oscillator.

## Limits

- **Dense linear algebra:** The implementation forms dense JAX Jacobians suitable for tens to a few thousand stored parameters, with no matrix-free or lattice-momentum reduction. Rank selection and mode extraction run on the host, so `linearize` and `modes` are untraceable while `definite_pencil`, `column_space`, and `null_space` are compiled kernels (compiling once per matrix size in about one second total).
- **Flow requirement:** States without `real_time_rhs`, such as the momentum-only `LangFirsov` chart, define a metric without a symplectic form here and are unsupported.
- **Indefinite spectrum:** The indefinite branch calls `jax.numpy.linalg.eig`, which JAX supports on CPU only. Near a nilpotent zero-mode block, neighboring eigenvalues attain square-root precision; `zero_rtol` (default $10^{-6}$) separates zero modes.
- **Benchmark coverage:** The interacting comparison tests one oscillator coupled to one electron on a bond; lattice and many-electron spectra remain future work, and the reference paper provides no numerical excitation tables.
