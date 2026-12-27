# End-to-End VMC Chains & Rank-k Crossover: `lrux` vs Full `fermix`

End-to-end Metropolis--Hastings VMC chain benchmark (`chain_benchmark.py`) coordinating [issue #30](https://github.com/LionSR/gaussianx/issues/30) and [issue #86](https://github.com/LionSR/gaussianx/issues/86). All Sherman--Morrison--Woodbury algebra is delegated to the optional `lrux` package (`gaussianx[vmc]`, deferred import via `gaussianx.gaussian.low_rank`); all initial and refresh factorizations use `fermix`.

**Main results (CPU x64, Apple M5, `lrux==0.2.2`, `fermix==0.2.0`, `jax==0.12.1`, 16 walkers $\times$ 512 steps = 8,192 proposals per chain, refresh every 128 steps):**

- **Fixed-table Slater chains (`det_lru`):** `2.19x`--`7.18x` end-to-end wall-time and effective-samples/s (ESS/s) speedup across $n \in \lbrace8, 16, 32, 64\rbrace$ (`float64` & `complex128`), with signed complex accepted-ratio errors $\le 5.71\times 10^{-14}$, amplitude drift $\le 9.35\times 10^{-15}$, and pre-refresh inverse residual $\Vert A A^{-1} - I\Vert_\infty \le 7.27\times 10^{-14}$.
- **Fixed-table Pfaffian chains (`pf_lru`):** `1.64x`--`30.02x` end-to-end speedup (`30.02x` `float64` and `17.49x` `complex128` at $n = 64$), with signed complex accepted-ratio errors $\le 1.86\times 10^{-13}$ and pre-refresh residual $\le 2.20\times 10^{-13}$.
- **Control-preserving vs. control-changing Hubbard chain (`SpinControlledRotation`):** Alternating up-spin (rank-1 `lrux`) and down-spin (rank-1 `lrux` on $W_\downarrow$ + full $R_\uparrow(d')W_\uparrow$ refresh + phase) delivers `1.86x` (`2x4`) and `1.85x` (`4x4`) speedup (near the `2.0x` Amdahl ceiling for 50/50 moves) with ratio error $\le 1.68\times 10^{-13}$, while the `stale_control=True` negative control biases local energies by $|{\Delta E_{\mathrm{loc}}}| = 2.66\text{--}5.74$.
- **Global-backflow negative control:** Configuration-dependent global backflow invalidates cached rank-1 `lrux` (relative ratio error `1.67`--`10.85`), and exact `lrux` of rank $n$ is `1.34x` slower than direct `fermix.det` at $n = 32$.
- **Crossover rank fraction $(k / K)^*$:** For full ratio + inverse update on CPU, `det_lru` beats full `fermix.det` up to $k / K \approx 0.19\text{--}0.25$ (ratio-only up to $\sim 0.50$); `pf_lru` beats full `fermix.pf` up to $k / K \approx 0.25\text{--}0.38$.
- **Hardware scope:** Results below are measured on CPU (`JAX_PLATFORMS=cpu`, Fermix on its generic XLA fallback). Run the identical script with `JAX_PLATFORMS=cuda` on a CUDA node to complete Criterion 3 of `#30`.

## Replay

```sh
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -B benchmarks/pfaffian/chain_benchmark.py --walkers 16 --steps 512 --refresh-every 128
```

For CUDA GPU qualification, switch `JAX_PLATFORMS=cuda` without changing any benchmark code.

## Part 1: Fixed-table Slater and Pfaffian Metropolis--Hastings chains

Walkers evolve inside a single JIT-compiled `jax.lax.scan` under `jax.transfer_guard("disallow")` with uniform single-particle hops (including crossing arbitrarily many occupied modes, handled via `low_rank.single_hop_parity` without permuting $A^{-1}$). Periodic refresh uses a block-nested outer/inner `jax.lax.scan` (refreshing once per 128-step block at the outer boundary rather than branching with `lax.cond` inside the hot inner loop, which otherwise doubles buffer-copy overhead at $n \ge 32$). All rejected proposals are executed and counted inside the batched scan. Full CSV: [chain_results.csv](chain_results.csv).

| op | dtype | $n$ | compile full/lrux (s) | wall full/lrux (ms) | speedup | ESS/s full $\to$ lrux | acc% | ref% | temp MB full/lrux | acc ratio err | amp drift | res before $\to$ after |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| det | float64 | 8 | 0.25 / 0.70 | 7.61 / 3.47 | 2.19x | 53.8k $\to$ 117.8k | 31.5 | 0.0 | 0.01 / 0.05 | 1.51e-14 | 2.22e-15 | 2.90e-14 $\to$ 2.00e-15 |
| det | float64 | 16 | 0.27 / 0.90 | 15.77 / 5.36 | 2.94x | 8.3k $\to$ 24.3k | 21.1 | 3.8 | 0.04 / 0.10 | 1.06e-14 | 2.30e-15 | 1.79e-14 $\to$ 4.08e-15 |
| det | float64 | 32 | 0.26 / 0.93 | 56.22 / 10.62 | 5.30x | 1.2k $\to$ 6.4k | 15.8 | 10.1 | 0.15 / 0.40 | 2.68e-14 | 5.24e-15 | 5.67e-14 $\to$ 1.48e-14 |
| det | float64 | 64 | 0.26 / 0.90 | 159.28 / 26.57 | 6.00x | 244.7 $\to$ 1467.2 | 9.2 | 20.8 | 0.54 / 1.57 | 2.59e-14 | 6.71e-15 | 5.63e-14 $\to$ 4.55e-14 |
| det | complex128 | 8 | 0.27 / 0.34 | 22.02 / 3.84 | 5.74x | 26.0k $\to$ 149.3k | 39.0 | 0.0 | 0.02 / 0.08 | 1.27e-14 | 2.66e-15 | 1.29e-14 $\to$ 1.99e-15 |
| det | complex128 | 16 | 0.27 / 0.38 | 40.82 / 5.68 | 7.18x | 4.8k $\to$ 34.8k | 26.9 | 0.0 | 0.08 / 0.23 | 3.49e-14 | 2.65e-15 | 7.27e-14 $\to$ 5.92e-15 |
| det | complex128 | 32 | 0.27 / 0.35 | 111.00 / 25.37 | 4.38x | 628.9 $\to$ 2751.7 | 17.8 | 9.7 | 0.28 / 0.91 | 5.71e-14 | 8.42e-15 | 6.97e-14 $\to$ 7.32e-15 |
| det | complex128 | 64 | 0.27 / 0.35 | 364.20 / 56.87 | 6.40x | 109.8 $\to$ 702.9 | 9.4 | 21.0 | 1.05 / 3.64 | 2.60e-14 | 9.35e-15 | 7.05e-14 $\to$ 2.67e-14 |
| Pf | float64 | 8 | 0.30 / 0.83 | 6.28 / 3.83 | 1.64x | 98.0k $\to$ 160.9k | 36.7 | 2.5 | 0.02 / 0.07 | 3.14e-14 | 3.89e-15 | 2.79e-14 $\to$ 1.40e-15 |
| Pf | float64 | 16 | 0.31 / 0.78 | 29.85 / 7.07 | 4.22x | 12.3k $\to$ 52.1k | 35.7 | 10.2 | 0.07 / 0.17 | 3.44e-14 | 4.31e-15 | 2.57e-14 $\to$ 2.25e-15 |
| Pf | float64 | 32 | 0.29 / 1.09 | 317.79 / 19.67 | 16.16x | 557.7 $\to$ 9011.5 | 36.2 | 22.0 | 0.27 / 0.66 | 1.16e-13 | 7.44e-15 | 2.20e-13 $\to$ 4.37e-15 |
| Pf | float64 | 64 | 0.30 / 1.14 | 2365.83 / 78.81 | 30.02x | 42.8 $\to$ 1284.3 | 35.8 | 41.4 | 1.03 / 2.59 | 7.95e-14 | 9.07e-15 | 1.81e-13 $\to$ 1.11e-14 |
| Pf | complex128 | 8 | 0.34 / 0.50 | 19.64 / 8.81 | 2.23x | 48.1k $\to$ 107.3k | 50.8 | 0.0 | 0.04 / 0.11 | 2.72e-14 | 9.39e-15 | 2.40e-14 $\to$ 1.17e-15 |
| Pf | complex128 | 16 | 0.36 / 0.52 | 91.42 / 24.80 | 3.69x | 5.5k $\to$ 20.2k | 50.6 | 0.0 | 0.13 / 0.36 | 6.81e-14 | 1.21e-14 | 5.68e-14 $\to$ 2.90e-15 |
| Pf | complex128 | 32 | 0.34 / 0.56 | 958.19 / 88.28 | 10.85x | 224.3 $\to$ 2434.8 | 49.6 | 7.6 | 0.52 / 1.42 | 6.42e-14 | 1.17e-14 | 6.45e-14 $\to$ 5.12e-15 |
| Pf | complex128 | 64 | 0.36 / 0.51 | 4332.72 / 247.73 | 17.49x | 33.8 $\to$ 590.4 | 50.2 | 16.3 | 2.03 / 5.66 | 1.86e-13 | 2.66e-14 | 1.06e-13 $\to$ 9.69e-15 |

**Notes:**
- Each chain evaluates 8,192 proposals (`accepted + rejected = 8192`) and 64 total walker refreshes (4 per walker).
- Starting from un-equilibrated random real-space configurations on a Fermi sea produces exponentially suppressed determinants ($\kappa(A_0) \sim 10^{10}$); walkers are initialized from alternating half-filled configurations and burned in for 64 steps before timing, keeping $\Vert A A^{-1} - I\Vert_\infty \sim 10^{-14}$ to $10^{-13}$ over 128-step intervals.

## Part 2: Control-preserving vs. control-changing Hubbard chain

Benchmarked on `NonGaussian(SpinSlater, SpinControlledRotation)` (`complex128` $B_0, B_k$, control phase $\chi_1$) alternating control-preserving up-spin hops and control-changing down-spin hops over 16 walkers $\times$ 512 steps. Full CSV: [control_changing_results.csv](control_changing_results.csv).

| lattice | $L$ | $(n_\downarrow, n_\uparrow)$ | full wall (ms) | hybrid `lrux` wall (ms) | speedup | up ratio err | down ratio err | `stale_control` $\max\vert\Delta E_{\mathrm{loc}}\vert$ |
|:---|---:|:---|---:|---:|---:|---:|---:|---:|
| 2x4 | 8 | (4, 4) | 140.88 | 75.88 | 1.86x | 1.64e-14 | 2.73e-14 | 2.6633 |
| 4x4 | 16 | (8, 8) | 465.29 | 251.72 | 1.85x | 3.45e-14 | 1.68e-13 | 5.7397 |

Because every down-spin move changes the control bitstring $d \to d'$, $R_\uparrow(d') W_\uparrow$ changes globally across all $n_\uparrow$ rows and must be refactored, capping the speedup of 50/50 alternating moves at $2\times$ (hybrid `lrux` reaches 93% of this bound). Freezing $R_\uparrow(d)$ (`stale_control=True`) introduces $O(1)$ bias in $E_{\mathrm{loc}}$.

## Part 3: Global-backflow negative control

Adds dense configuration-dependent shifts $W_{\mathrm{bf}}(I) = W + 0.2\thinspace\tanh(M \cdot \mathrm{bits}(I))$ (`complex128`, batch 16). Full CSV: [backflow_negative_control.csv](backflow_negative_control.csv).

| $n$ | naive rank-1 `lrux` rel. err | exact `lrux` of rank $n$, rel. err | direct `fermix.det` (ms) | full-rank `lrux` (ms) | ratio (`lrux` / direct) |
|---:|---:|---:|---:|---:|---:|
| 16 | 10.85 (invalid) | 4.05e-14 | 0.1691 | 0.1517 | 0.90x |
| 32 | 1.67 (invalid) | 1.71e-14 | 0.3254 | 0.4362 | 1.34x (slower) |

Global backflow changes all $n$ rows on every move, invalidating low-rank inverse caching; dense `fermix.det` should be used directly.

## Part 4: Crossover rank $k / K$ sweep (`#86`)

Simultaneous $k$-particle replacements (`slater_k_hop_ratio` rank $k$, `pfaffian_k_hop_ratio` skew rank $2k$) vs. full batched `fermix` (batch 16). Full CSV: [crossover_rank.csv](crossover_rank.csv).

| op | dtype | $K$ | $k = 1$ speedup (ratio / upd) | ratio-only crossover $(k/K)^*$ | ratio + update crossover $(k/K)^*$ | max rel. err |
|:---|:---|---:|---:|---:|---:|---:|
| det | float64 | 32 | 1.89x / 1.65x | $0.50 < (k/K)^* < 0.75$ | $0.06 < (k/K)^* < 0.125$ | 6.60e-11 |
| det | float64 | 64 | 2.25x / 2.05x | $0.375 < (k/K)^* < 0.50$ | $0.188 < (k/K)^* < 0.25$ | 6.62e-10 |
| det | complex128 | 32 | 3.57x / 3.25x | $0.50 < (k/K)^* < 0.75$ | $0.25 < (k/K)^* < 0.375$ | 8.85e-11 |
| det | complex128 | 64 | 4.08x / 3.10x | $> 0.50$ | $0.188 < (k/K)^* < 0.25$ | 2.63e-10 |
| Pf | float64 | 32 | 5.84x / 5.00x | $0.375 < (k/K)^* < 0.50$ | $0.25 < (k/K)^* < 0.375$ | 9.75e-13 |
| Pf | float64 | 64 | 22.80x / 21.54x | $0.25 < (k/K)^* < 0.375$ | $0.25 < (k/K)^* < 0.375$ | 1.57e-12 |
| Pf | complex128 | 32 | 15.16x / 7.11x | $0.375 < (k/K)^* < 0.50$ | $0.375 < (k/K)^* < 0.50$ | 1.44e-13 |
| Pf | complex128 | 64 | 39.86x / 15.98x | $0.375 < (k/K)^* < 0.50$ | $0.25 < (k/K)^* < 0.375$ | 1.89e-13 |
