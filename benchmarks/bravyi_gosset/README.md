# Gaussian rank of impurity ground states (`arXiv:1609.00735`)

Comparison with S. Bravyi and D. Gosset, *Complexity of quantum impurity problems*, Commun. Math. Phys. **356**, 451–500 (2017), [arXiv:1609.00735v1](https://arxiv.org/abs/1609.00735v1). The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/lcgs/bravyi_gosset_2017_impurity/) shows each figure next to the published one and lists the open questions. Equation numbers follow arXiv v1, where the list of energies is Eq. (175).

## Library code

- `gaussianx.observable.non_gaussianity`: `bath_natural_orbitals` (orbitals of the bath, their occupations and the truncation bound from the proof of Corollary 1), `majorana_bath_excitation_spectrum` (covariance eigenvalues of Theorem 2) and `fock_non_gaussianity_diagnostics`.
- `gaussianx.models.impurity_rank`: the Zolotarev approximation of the square root (`zolotarev_sqrt`, `zolotarev_error_bound`) and Newman's (`newman_sqrt`), the Majorana chain with a two-mode impurity (`critical_majorana_impurity_hamiltonian`, `critical_majorana_free_hfb_ket`), the Anderson chain (`siam_chain_hamiltonian`) and its energy with few orbitals of the bath (`compressed_impurity_fock_energy`).
- The energies come from `gaussianx.vqs.GaussianSum` states optimized with `gaussianx.minimizers.minimize_gaussian_sum`.

## Run

```sh
python benchmarks/bravyi_gosset/reproduce_1609_00735.py                               # all stages
python benchmarks/bravyi_gosset/reproduce_1609_00735.py --stages fig2 --shard 3 --shards 27  # one chain of the scan
python benchmarks/bravyi_gosset/reproduce_1609_00735.py --stages fig2                 # assemble saved chains, compute missing ones
python benchmarks/bravyi_gosset/reproduce_1609_00735.py --plot-only                   # redraw from data_1609/
python benchmarks/bravyi_gosset/check_compressed_bath.py                              # independent energies
```

The scan of Fig. 2 saves each chain under the run directory when it finishes and never recomputes a saved chain. A shard computes its chains and exits. A run without `--shard` assembles the table and figures.

## Results and cost

| Stage | Settings | Wall time | Result |
|---|---|---:|---|
| `fig1` | Degrees 4 to 12, 45 values of $\omega$ from $10^{-6}$ to $10^{-2}$ | 2 s | Error $1.33\times10^{-14}$ at $d=12$, $\omega=10^{-2}$ with $m=\mu^2$ and $3.25\times10^{-13}$ with $m=\mu$. The published curve reads about $3.2\times10^{-13}$ |
| `fig2` | 27 chains with $n=8$ to $40$ and $U=1$, $8$, $64$; rank 1 to 3 | 7,388 s summed over 27 tasks of 4 cores | Rank 2 within $2.4\times10^{-6}$ of the lowest energy found. 14 of 15 listed energies within $1.4\times10^{-6}$. For $n=40$, $U=1$ the rank-2 energy $-50.8488012$ is $2.56\times10^{-4}$ below the listed $-50.84854(5)$ |
| `check_compressed_bath.py` | Exact diagonalization in 4 to 16 quasiparticle modes around a mean-field state | 26 s in two processes of 3 cores | $-50.8488013$ for $n=40$, $U=1$. From 12 to 16 modes the energy falls by at most $2.3\times10^{-5}$, at $U=64$ and $n=40$ |
| `fig3` | Majorana chain with 10 fermi modes, six-site Anderson chain | 458 s | Six active bath orbitals leave an energy error $1.1\times10^{-5}$ at $U=4$ |

`fig1` and `fig3` are unchanged from an earlier run on a 20-core Apple Silicon workstation. The paper brackets the ground energy with a semidefinite lower bound, which is not implemented. Fig. 2 therefore shows distances to the lowest upper bound found. The lower bound and the two inferred settings are listed in the [reproduction queue](https://sirui-lu.com/gaussianx/benchmarks/queue/).

## Files

- [reproduce_1609_00735.py](reproduce_1609_00735.py): the stages and plots.
- [check_compressed_bath.py](check_compressed_bath.py): energies from NumPy and QuSpin only, written to `compressed_bath_bounds.csv`.
- `data_1609/`: saved arrays (`fig1_zolotarev.nc`, `fig2_variational.nc`, `fig3_bath_and_rank.nc`, NetCDF with named dimensions) and `summary_metrics.json`.
- `table_energies_1609_00735.csv`, `bath_compression_siam.csv`: tables.
- `fig1_zolotarev.pdf`, `fig2_variational.pdf`, `fig3_bath_compression_and_rank.pdf`: figures.
