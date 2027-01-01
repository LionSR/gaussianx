# Amplitudes of Monte Carlo walkers after moves of fermions

In variational Monte Carlo, $n$ fermions on the modes $I$ have the amplitude $\det W[I, :]$ in a Slater determinant with the orbitals $W$, and $\mathrm{Pf}\thinspace F[I, I]$ in a paired state with the pair function $F$. When $k$ of them move, [`gaussian.low_rank.hop`](../../src/gaussianx/gaussian/low_rank.py) computes the ratio of the two amplitudes and the new inverse matrix from the old inverse, with the package [lrux](https://github.com/ChenAo-Phys/lrux). This takes $O(kn^2)$ steps instead of the $O(n^3)$ of a new factorization. Here we measure on which devices and for how many fermions the updates are faster, and how large their errors are after 1000 steps of a Markov chain.

![Time per walker of updates and of new factorizations on four devices](moves.webp)

Time per walker for a move of $k$ among $n$ fermions with the new inverse matrix (points), and for a new factorization with the inverse (dashed lines). The numbers are complex with double precision. A CPU core treats 64 walkers at once, a GPU 256.

**One fermion moves.** A step of a Markov chain in which one fermion tries to hop is faster with updates on every device and for every size. The table gives the time with a new factorization in each step divided by the time with updates, for real / complex numbers.

| Device | Amplitude | $n=8$ | $n=32$ | $n=128$ | $n=288$ |
|---|---|---|---|---|---|
| CPU core | determinant | 2.1 / 3.7 | 16 / 13 | 20 / 17 | 21 / 14 |
| CPU core | Pfaffian | 1.6 / 5.7 | 12 / 7.5 | 12 / 7.8 | 10 / 10 |
| P100 | determinant | 1.9 / 1.7 | 2.6 / 3.4 | 24 / 6.8 | 32 / 11 |
| P100 | Pfaffian | 3.6 / 3.7 | 10 / 6.2 | 16 / 9.9 | 18 / 12 |
| V100 | determinant | 1.9 / 1.8 | 2.8 / 2.0 | 15 / 10 | 34 / 16 |
| V100 | Pfaffian | 3.6 / 3.2 | 11 / 5.8 | 16 / 10 | 19 / 12 |
| A100 | determinant | 1.9 / 1.8 | 3.6 / 2.9 | 4.2 / 3.8 | 6.7 / 4.7 |
| A100 | Pfaffian | 4.5 / 3.7 | 10 / 7.8 | 13 / 8.6 | 15 / 13 |

**Several fermions move.** For determinants with $n\ge32$ the update is faster for every $k\le n/2$ that we measured. For Pfaffians with $n\ge32$ it is faster on the CPU core, the P100 and the V100 as long as less than about a fifth of the fermions move, and for $n=288$ and $k=128$ it takes 7 to 12 times as long as a new factorization. The two times are equal where 0.19 to 0.32 of the fermions move. On the A100 the update is faster for every $k\le n/2$.

**Small determinants on GPUs.** For $n=8$ an update takes 1.1 to 1.6 times as long as a new determinant with its inverse on the A100. On the P100 and the V100 it is faster only for $k\le2$.

**Errors.** After 1000 steps without a new factorization the amplitude differs from a new factorization of the same configuration by a relative error below $2\times10^{-12}$ for determinants and below $6\times10^{-11}$ for Pfaffians. In longer chains [`low_rank.inverse_error`](../../src/gaussianx/gaussian/low_rank.py) measures the error of the inverse matrix.

## Use

~~~python
from gaussianx.gaussian import low_rank

walker = low_rank.occupy(F, occ, paired=True)           # amplitude and inverse matrix
ratio, moved = low_rank.hop(F, walker, 3, 17, update=True)  # the fermion at occ[3] moves to mode 17
~~~

`hop` takes arrays of places and modes if several fermions move. `FermionGaussian.thouless_matrix` gives the pair function $F$ of a Gaussian state. All functions work under `jax.vmap` and `jax.jit`, where `paired` and `update` have to be static arguments. [`moves.py`](moves.py) contains a Markov chain with many walkers.

The orbitals or the pair function must not depend on the occupied modes. With backflow, or after a move of a fermion that controls a rotation of the others, every row of the matrix changes, and `occupy` has to compute the amplitude again.

## States and measurement

- **States.** Half filling of $L\times L$ sites with $L = 4, 8, 16, 24$, that is $n = L^2/2 = 8, 32, 128, 288$. The determinants belong to free fermions with hopping between nearest neighbors, the Pfaffians to a superconductor with the same hopping and the pairing $c_i^\dagger c_{i+x}^\dagger$ of equal strength. The boundary condition along $x$ is antiperiodic, so that no level lies at zero energy. For complex numbers the same states are written in another gauge.
- **Walkers.** They start from the checkerboard and make 1000 steps before the measurement. In every step one fermion of each walker tries to hop to a neighboring site. Between 25% and 35% of these steps are accepted.
- **Times.** Median of five calls after a first one that compiles, for all walkers at once. On a GPU a call takes at least 0.1 ms, which is longer than the computation for small matrices. One call therefore computes 36, 9, 2 and 1 sets of amplitudes or moves for $n = 8, 32, 128, 288$, one set after the other. In the chain with new factorizations every step computes the amplitude without the inverse. This chain is timed over 20 steps and the chain with updates over 1000. Both use the same random numbers, and the script checks that they reach the same configurations after 20 steps.
- **Devices.** One core of an Intel Xeon (Ice Lake), and the GPUs NVIDIA P100, V100 and A100. New determinants come from `fermix` 0.3.0, new Pfaffians from the elimination in [`gaussian/pfaffian.py`](../../src/gaussianx/gaussian/pfaffian.py). An update contains a determinant of $k$ rows or a Pfaffian of $2k$ rows, which also comes from `fermix`. This package has fast kernels for the A100 and runs general code on the other devices.
- **Singular matrices.** [`test_pfaffian.py`](../../test/operator/test_pfaffian.py) checks values, inverses and derivatives up to the third order for matrices of every rank. These tests pass on all four devices.

## Files

The script needs the extras `vmc` and `benchmarks` of gaussianx, and the package `pfapack` for the comparison.

~~~sh
python moves.py --figures cpu      # runs for one device: cpu, P100, V100 or A100 (6 minutes on the P100 and on the V100, 17 to 18 minutes on the CPU core and on the A100)
python moves.py --stage collect    # tables and figure from the runs of all devices
~~~

| File | Content |
|---|---|
| [`data/walkers.csv`](data/walkers.csv) | For every device and size the times in microseconds per walker: amplitude alone (`value`), with the inverse (`inverse`), one step of the chain with new factorizations (`chain_new`) and with updates (`chain_update`). Then the accepted fraction of the steps, the largest relative error of four amplitudes against PFAPACK or LAPACK (`value_error`), the largest relative error of all amplitudes after 1000 steps with updates (`amplitude_error`), and the largest absolute entry of $AA^{-1}-1$ after these steps (`inverse_error`), where $A$ is the matrix $W[I, :]$ or $F[I, I]$. |
| [`data/moves.csv`](data/moves.csv) | Times for $k$ moved fermions: ratio alone (`ratio`) and with the new inverse (`update`). |

Older measurements with `fermix` 0.2.0, for moves of fermions that control a rotation and for backflow, are in [the version of December 2026](https://github.com/LionSR/gaussianx/tree/a9a9f7ab/benchmarks/pfaffian).
