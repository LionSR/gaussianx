# Non-Gaussian matrix product states (`[tn]`)

Coupled electron–phonon lattice Hamiltonians such as the two-dimensional Hubbard–Holstein model present a dual bottleneck for standard variational methods: direct Fock-space exact diagonalization (ED) exhausts memory around ten sites ($D_e = \binom{10}{5}^2 = 63{,}504$ in the half-filled spin sector), whereas conventional matrix product states (MPS) suffer from large local phonon Hilbert spaces whenever strong electron–phonon coupling excites many bosons per site. Non-Gaussian MPS (NGSMPS) removes the local phonon truncation by applying a parameterized Weyl–Lang–Firsov unitary to a product of a correlated electronic MPS and a pure bosonic Gaussian phonon state:

$$
|\Psi_{\mathrm{NGSMPS}}\rangle
= U_{\mathrm{WLF}}(W_x, W_p)\,
  \bigl(|\psi_{\mathrm{MPS}}\rangle_{\mathrm{el}}
  \otimes |\psi_{\mathrm{GS}}(\Delta_R, \Gamma_b)\rangle_{\mathrm{ph}}\bigr),
$$

with moving-frame unitary $U_{\mathrm{WLF}}(W_x, W_p) = \exp\!\bigl(i (p^{\mathsf{T}} W_x - x^{\mathsf{T}} W_p) n\bigr)$ acting on the canonical phonon quadratures $x = a + a^\dagger$ and $p = i(a^\dagger - a)$ ($[x_i, p_j] = 2i\delta_{ij}$) and total site densities $n_i = n_{i\downarrow} + n_{i\uparrow}$. The electronic state $|\psi_{\mathrm{MPS}}\rangle_{\mathrm{el}}$ lies in a fixed spin sector $(N_\downarrow, N_\uparrow)$, while the phonon reference $|\psi_{\mathrm{GS}}(\Delta_R, \Gamma_b)\rangle_{\mathrm{ph}}$ is parameterized by its displacement vector $\Delta_R \in \mathbb{R}^{2 N_b}$ and pure symmetric covariance matrix $\Gamma_b \in \mathbb{R}^{2 N_b \times 2 N_b}$. In equilibrium, time-reversal symmetry sets the momentum-coupling matrix $W_p = 0$; on translation-invariant periodic clusters, the real-space polaron matrix $W_x$ reduces to the momentum-space amplitudes $\lambda_{\mathbf{q}}$.

## Two-layer `MatterBackend` architecture

Partially contracting the transformed Hubbard–Holstein Hamiltonian $U_{\mathrm{WLF}}^\dagger H U_{\mathrm{WLF}}$ over the Gaussian phonon reference produces an effective purely electronic Hamiltonian:

$$
H_{\mathrm{eff}}^{\mathrm{el}}
= E_0
  + \sum_{i,j,\sigma} t_{ij}\,
    e^{i (\mathbf{e}_i - \mathbf{e}_j)^{\mathsf{T}} \omega \mathbf{n}}\,
    c_{i\sigma}^\dagger c_{j\sigma}
  + \sum_i U_i\, n_{i\downarrow} n_{i\uparrow}
  + \sum_i h_{n,i}\, n_i
  + \frac{1}{2} \sum_{i,j} V_{nn,ij}\, n_i n_j,
$$

where the Hermitian hopping matrix $t_{ij}$ carries the Franck–Condon renormalization, the scalar or site-resolved repulsion $U_i$ is the bare Hubbard interaction, the linear site potential $h_{n,i}$ encodes density shifts from the phonon displacement $\Delta_R$, the real symmetric matrix $V_{nn}$ encodes the phonon-mediated attraction (and moving-frame gauge connection in real time), the scalar $E_0$ holds the pure-phonon energy, and the optional real skew-symmetric matrix $\omega$ captures density-dependent Peierls phases generated when $W_x$ and $W_p$ do not commute.

gaussianx decouples phonon frame optimization from the correlated electronic solver through a two-layer contract:

1. Layer 1 (`gaussianx.vqs.matter_backend`, pure JAX): Defines the immutable PyTree `EffectiveHubbardHamiltonian`, the canonical observable containers `MatterMoments` and `PairCorrelations`, the runtime-checkable protocol `MatterBackend`, and the exact spin-factorized solver `ExactMatterBackend` (restarted two-pass $O(D)$-memory Lanczos and Krylov propagation). Core `gaussianx` imports zero tensor-network or external ED packages.
2. Optional leaf adapters (`gaussianx.tn` via `.[tn]`, and `gaussianx.ed` via `.[ed]` / `.[quspin]`):
   - `gaussianx.tn` provides `QuimbMPSBackend` and `QuimbMPSConfig`, which compile `EffectiveHubbardHamiltonian` into an SVD-compressed matrix product operator (`build_effective_hubbard_mpo`), solve ground states with `quimb.tensor.DMRG2`, evaluate canonical $O(N^2 \chi^3 d)$ Jordan–Wigner observables, and step real-time trajectories with symmetric two-site TDVP (`tdvp2_step`) backed by `gaussianx.geometry.krylov.krylov_expm_multiply`.
   - `gaussianx.ed` provides `NetKetEDBackend` (`[ed]`) and `QuSpinEDBackend` (`[quspin]`), which implement the same `MatterBackend` protocol over external sparse Lanczos and symmetry-sector ED engines.
   - All `quimb`, `netket`, and `quspin` imports are deferred to call sites so importing `gaussianx`, `gaussianx.tn`, or `gaussianx.ed` remains pure JAX until an adapter routine executes.

## Pure-JAX workflow with `ExactMatterBackend`

Because `solve_ngsed_ground`, `ngsed_observables`, and `evolve_td_ngsed` dispatch through `MatterBackend`, any calculation can be validated against exact diagonalization on small clusters without installing `[tn]`. On a half-filled periodic $2 \times 2$ Hubbard–Holstein cluster ($N = 4$, $N_\downarrow = N_\uparrow = 2$, $U = 3t$, $\omega_0 = 2t$, $g = 1.4t$), passing `ExactMatterBackend` returns a backend-agnostic `HubbardHolsteinNGSState` and propagates it under a Gaussian-enveloped Peierls pump pulse:

```python
import jax
import gaussianx as ng

with jax.enable_x64():
    lat = ng.lattice.PeriodicLattice.square(2, 2)
    backend = ng.vqs.ExactMatterBackend.from_sector(n_sites=4, n_dn=2, n_up=2)

    state0 = ng.models.ngsed.solve_ngsed_ground(
        lat, n_up=2, n_dn=2, U=3.0, omega=2.0, g=1.4, backend=backend
    )
    obs0 = ng.models.ngsed.ngsed_observables(
        lat, state0, U=3.0, omega=2.0, g=1.4, backend=backend
    )
    print(
        f"E/N = {float(obs0['E_per_site']):.8f}, "
        f"N(pi,pi) = {float(obs0['N_pi']):.4f}, "
        f"S(pi,pi) = {float(obs0['S_pi']):.4f}, "
        f"n_d = {float(obs0['n_d']):.4f}"
    )

    pulse = ng.models.ngsed.gaussian_peierls_pulse(A0=0.4, Omega=4.0, sigma=1.0, t0=1.0)
    final, times, energies = ng.models.ngsed.evolve_td_ngsed(
        lat,
        state0,
        U=3.0,
        omega=2.0,
        g=1.4,
        A_fn=pulse,
        dt=0.05,
        n_steps=40,
        stride=10,
        integrator="strang",
        backend=backend,
        observe=lambda t_val, st: ng.models.ngsed.ngsed_observables(
            lat, st, U=3.0, omega=2.0, g=1.4, A_vec=pulse(t_val), backend=backend
        )["E_per_site"],
    )
    print(f"t_final = {float(times[-1]):.2f}, E(t_final)/N = {float(energies[-1]):.8f}")
```

When `backend` is passed to `evolve_td_ngsed`, `integrator="strang"` performs a time-symmetric Strang splitting between a 4th-order symplectic Gauss–Legendre phonon update and a midpoint-corrected `backend.step_real_time` step (two matter propagations per $\mathrm{d}t$), whereas `integrator="gl4"` (default) or `integrator="krylov"` executes a 2-stage 4th-order commutator-free CF4–GL4 step (eight matter propagations per $\mathrm{d}t$).

## Non-Gaussian MPS with `gaussianx[tn]` and `QuimbMPSBackend`

Install the optional tensor-network extra (`uv pip install -e '.[tn]'`) to replace `ExactMatterBackend` with `QuimbMPSBackend`. The example below compiles an effective Hubbard–Holstein MPO on an open $2 \times 4$ ladder ($N = 8$, half-filled $(4, 4)$, $U = 3t$, $\omega_0 = 2t$, $\lambda = g^2 / (t\omega_0) = 1.6$), solves the inhomogeneous real-space ground state via `solve_ngsmps_realspace_ground` (alternating `DMRG2` with compiled L-BFGS updates of the unrestricted real-space polaron matrix $W_x \in \mathbb{R}^{N \times N}$ and diagonal phonon squeezing $\Gamma_b$), and verifies symmetric 2-site TDVP real-time evolution on a periodic $2 \times 2$ cluster:

```python
import math
import jax
import jax.numpy as jnp
import numpy as np
import gaussianx as ng
from gaussianx.tn import (
    QuimbMPSBackend,
    QuimbMPSConfig,
    build_effective_hubbard_mpo,
    snake_order_2d,
)

with jax.enable_x64():
    # 1. Open 2x4 ladder hopping matrix (row-major site = x * Ly + y)
    Lx, Ly = 4, 2
    N = Lx * Ly
    t_bare_np = np.zeros((N, N), dtype=np.float64)
    for x in range(Lx):
        for y in range(Ly):
            i = x * Ly + y
            if x + 1 < Lx:
                j = (x + 1) * Ly + y
                t_bare_np[i, j] = t_bare_np[j, i] = -1.0
            if y + 1 < Ly:
                j = x * Ly + (y + 1)
                t_bare_np[i, j] = t_bare_np[j, i] = -1.0
    t_bare = jnp.asarray(t_bare_np)

    # 2. Build a compressed effective Hubbard-Holstein MPO with snaked 2D ordering
    U, omega, lam = 3.0, 2.0, 1.6
    g = math.sqrt(lam * omega)
    order = snake_order_2d(Lx, Ly)
    H_preview = ng.vqs.EffectiveHubbardHamiltonian(
        t_mat=0.8 * t_bare,
        U=jnp.asarray(U),
        h_n=jnp.zeros((N,)),
        V_nn=-0.4 * jnp.eye(N) - 0.05 * (t_bare != 0).astype(jnp.float64),
        const_shift=jnp.asarray(0.0),
    )
    H_mpo = build_effective_hubbard_mpo(
        H_preview, site_order=order, n_dn=4, n_up=4, penalty=15.0, mpo_cutoff=1e-12
    )
    print(f"Compressed MPO max bond dim (2x4 ladder): {H_mpo.max_bond()}")

    # 3. Inhomogeneous real-space NGSMPS ground state via DMRG2 + L-BFGS
    mps_cfg = QuimbMPSConfig(
        max_bond=48,
        penalty=15.0,
        dmrg_tol=1e-8,
        max_sweeps=10,
        site_order=order,
    )
    mps_backend = QuimbMPSBackend(n_sites=N, n_dn=4, n_up=4, config=mps_cfg)
    res = ng.models.ngsed.solve_ngsmps_realspace_ground(
        t_bare, U, g, omega, mps_backend, max_iter=20, tol=1e-6, multi_start=False
    )
    var_dn, var_up = mps_backend.number_variance(res.matter_state)
    W_diag = np.diag(np.asarray(res.weyl.W_x)) / (g / omega)
    print(
        f"2x4 ladder E/N = {res.energy / N:.6f}, n_d = {float(res.moments.double_occ):.4f}, "
        f"Var(N) = {var_dn + var_up:.2e}, W_edge/W_lf = {W_diag[0]:.3f}, W_bulk/W_lf = {W_diag[2]:.3f}"
    )

    # 4. Real-time TD-NGSMPS via symmetric 2-site TDVP on a periodic 2x2 cluster
    lat2 = ng.lattice.PeriodicLattice.square(2, 2)
    td_backend = QuimbMPSBackend(
        n_sites=4,
        n_dn=2,
        n_up=2,
        config=QuimbMPSConfig(
            max_bond=32, penalty=15.0, dmrg_tol=1e-9, site_order=snake_order_2d(2, 2)
        ),
    )
    st0 = ng.models.ngsed.solve_ngsed_ground(
        lat2, n_up=2, n_dn=2, U=3.0, omega=2.0, g=1.4, backend=td_backend, multi_start=False
    )
    _, times_td, e_td = ng.models.ngsed.evolve_td_ngsed(
        lat2,
        st0,
        U=3.0,
        omega=2.0,
        g=1.4,
        dt=0.05,
        n_steps=8,
        stride=2,
        integrator="strang",
        backend=td_backend,
        observe=lambda _, st: ng.models.ngsed.ngsed_observables(
            lat2, st, U=3.0, omega=2.0, g=1.4, backend=td_backend
        )["E_per_site"],
    )
    drift = float(jnp.max(jnp.abs(e_td - e_td[0])))
    print(f"2x2 autonomous TD-NGSMPS energy drift over t in [0, {float(times_td[-1]):.2f}]: {drift:.2e}")
```

## Writing a custom `MatterBackend` adapter

External tensor-network or exact-diagonalization libraries such as TeNPy, ITensor, NetKet, QuSpin, or GPU cuTensorNet solvers integrate with `solve_ngsed_ground`, `solve_ngsmps_realspace_ground`, `ngsed_observables`, and `evolve_td_ngsed` by implementing the six methods and three sector properties of `gaussianx.vqs.MatterBackend` without modifying core `gaussianx`:

```python
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from jax import Array
from gaussianx.vqs import (
    EffectiveHubbardHamiltonian,
    MatterBackend,
    MatterMoments,
    PairCorrelations,
)


@dataclass
class ExternalDMRGBackend:
    """Skeleton adapter for an external U(1)xU(1) DMRG / TDVP engine."""

    n_sites: int
    n_dn: int
    n_up: int
    chi_max: int = 256

    def solve_ground(
        self,
        H_eff: EffectiveHubbardHamiltonian,
        *,
        tol: float = 1e-10,
        max_sweeps: int = 12,
        init_state: Any = None,
    ) -> tuple[Any, MatterMoments]:
        raise NotImplementedError("Call external DMRG and return (state, unpenalized_moments).")

    def step_real_time(
        self,
        state: Any,
        H_eff: EffectiveHubbardHamiltonian,
        dt: float,
    ) -> tuple[Any, MatterMoments]:
        raise NotImplementedError("Apply exp(-i * dt * H_eff) with zero penalty.")

    def moments(
        self,
        state: Any,
        H_eff: EffectiveHubbardHamiltonian | None = None,
    ) -> MatterMoments:
        raise NotImplementedError("Return 1-RDMs and 2-RDMs in physical site order.")

    def density_density_time_derivative(
        self,
        state: Any,
        H_eff: EffectiveHubbardHamiltonian,
    ) -> Array:
        raise NotImplementedError("Return real (N, N) matrix 2 Im <psi| n_i n_j |T_eff psi>.")

    def pair_correlations(
        self,
        state: Any,
        bonds: Sequence[tuple[int, int]] | Array | None = None,
    ) -> PairCorrelations:
        raise NotImplementedError("Return bare s-wave P_s_ij and singlet-bond P_bond matrices.")

    def expect_operator(
        self,
        state: Any,
        H_eff: EffectiveHubbardHamiltonian,
    ) -> Array:
        raise NotImplementedError("Return exact unpenalized <psi| H_eff |psi>.")


assert isinstance(ExternalDMRGBackend(n_sites=12, n_dn=6, n_up=6), MatterBackend)
```

Every custom adapter must uphold five invariants so phonon optimization and real-time Kähler TDVP remain exact:

1. **Physical site and spin ordering:** Every array inside `MatterMoments`, `PairCorrelations`, and `density_density_time_derivative` must be unpermuted from any internal 1D MPS ordering back to physical lattice indices `0 .. N - 1`, following gaussianx's spin convention $(\downarrow, \uparrow)$ ([Notation](../notation.md)).
2. **Unpenalized energies:** If `solve_ground` adds a particle-number penalty during sweeping, `moments.energy` and `expect_operator` must still evaluate the unpenalized expectation value $\langle\psi | H_{\mathrm{eff}}^{\mathrm{el}} | \psi\rangle$. In `step_real_time`, the propagator must use zero penalty because $[H_{\mathrm{eff}}^{\mathrm{el}}, \hat{N}_\sigma] = 0$.
3. **Hopping-only density–density derivative:** `density_density_time_derivative` must act only with the off-diagonal hopping part $T_{\mathrm{eff}}$ of `H_eff` (zeroing diagonal potentials, $U$, and $V_{nn}$) to return the real symmetric `(N, N)` matrix $\mathrm{d}\langle n_i n_j\rangle / \mathrm{d}t = 2\operatorname{Im}\langle\psi | n_i n_j | T_{\mathrm{eff}} \psi\rangle$ used by the moving-frame phonon equations of motion.
4. **Bare electronic pairing:** `pair_correlations` returns the bare electronic $s$-wave matrix $P_{s,ij} = \langle c_{i\uparrow}^\dagger c_{i\downarrow}^\dagger c_{j\downarrow} c_{j\uparrow}\rangle$ and singlet-bond matrix $\langle b_\alpha^\dagger b_\beta\rangle$ with $b_{(i,j)} = (c_{i\downarrow} c_{j\uparrow} - c_{i\uparrow} c_{j\downarrow})/\sqrt{2}$; `ngsed_observables` applies the analytical Gaussian phonon dressing factor afterward.
5. **Direct operator expectation for nonzero $\omega$:** When `H_eff.peierls_omega` is nonzero, `H_eff.expect_from_moments` cannot evaluate the density-dependent Peierls phase factor, so `moments(..., H_eff=H_eff)` must fall back to `expect_operator`.

## Regimes of validity and numerical guidance

- **Bond dimension $\chi$ (`max_bond`, `bond_dims`, `tdvp_max_bond`):** The Weyl–Lang–Firsov frame absorbs local electron–phonon entanglement into $U_{\mathrm{WLF}}$ and lowers the electronic bond dimension required relative to an unrotated electron–phonon MPS. On a half-filled open $2 \times 6$ Hubbard–Holstein cylinder ($U = 3t$, $\omega_0 = 2t$), the gapped CDW phase ($\lambda = 2.4$) converges within $1.16 \times 10^{-6}\,t/\text{site}$ by $\chi = 64$, whereas the gapless antiferromagnetic regime ($\lambda = 0.8$) converges to $1.32 \times 10^{-3}\,t/\text{site}$ at $\chi = 64$. During real-time evolution, entanglement grows across the pump pulse; raise `tdvp_max_bond` above the equilibrium `max_bond` if energy drift grows with time. Wider four- and six-leg doped cylinders requiring $\chi \gtrsim 1000$ exceed dense 4-state `quimb` DMRG2 and call for a block-sparse $U(1)_\uparrow \times U(1)_\downarrow$ `MatterBackend`.
- **Two-dimensional site ordering (`snake_order_2d`):** Passing `site_order=snake_order_2d(Lx, Ly)` traverses columns of an $L_x \times L_y$ ladder or cylinder in alternating directions so that the nearest-neighbor MPS bond range stays at most $2 L_y - 1$ rather than $2 L_y$ or $L_x$. This reduces both the compressed MPO bond dimension and entanglement across vertical bipartitions.
- **Particle-number penalty (`penalty` vs. `max_number_var`):** Because `quimb.tensor.DMRG2` operates on dense 4-dimensional site tensors without explicit $U(1)$ quantum-number blocks, `QuimbMPSBackend` appends the quadratic penalty $\Lambda\bigl[(\hat{N}_\uparrow - N_\uparrow)^2 + (\hat{N}_\downarrow - N_\downarrow)^2\bigr]$ (two additional MPO channels) during ground-state sweeps, strips it before computing `moments.energy`, and raises `RuntimeError` if $|\langle\hat{N}_\sigma\rangle - N_\sigma| > 10^{-3}$ or if the particle-number variance $\operatorname{Var}(\hat{N}_\downarrow) + \operatorname{Var}(\hat{N}_\uparrow)$ reaches or exceeds `max_number_var` (default $10^{-6}$). Values $\Lambda \in [10t, 20t]$ suppress sector leakage without ill-conditioning the local Lanczos eigensolver; increase `penalty`, `max_bond`, or `max_sweeps` if the sector check triggers.
- **MPO compression (`mpo_cutoff`):** `build_effective_hubbard_mpo` eigendecomposes the full symmetric phonon-mediated matrix $V_{nn}$ without zeroing its diagonal so low-rank structure is preserved, then compresses the assembled MPO with SVD cutoff `mpo_cutoff` (default $10^{-12}$). Keep `mpo_cutoff <= 1e-10` to maintain variational upper-bound accuracy and real-time energy conservation.

For exact $2 \times 4$ cross-checks against `ExactMatterBackend`, beyond-ED $2 \times 6$ cylinder crossover curves, and bond-dimension convergence tables, see [Hubbard–Holstein NGSED and NGSMPS](../benchmarks/electron_phonon/wang_2020_ngsed.md) and [`benchmarks/ngsmps`](https://github.com/LionSR/gaussianx/tree/main/benchmarks/ngsmps).
