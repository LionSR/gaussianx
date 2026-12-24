r"""Spin flips in the four-site Hubbard ring of Kraus and Osborne, arXiv:1206.3102v2.

The exact initial state is the interacting singlet. For the Gaussian
evolution compare the state with the same covariance, the tracial state
and a broken-symmetry Hartree–Fock state. The first is fixed by the
singlet, the second is suggested by the initial distances in Fig. 2(b).
The source does not specify a Gaussian initial covariance. A separate
test evolves the correlated state for a finite interval before the first
Gaussian projection and checks the effect of this interval on Fig. 2.

Run this script with --plot-only to read the archived trajectories.
The default run also tests the restriction of the alpha metrics to
the Gaussian tangent space (Theorem 1) on an interacting dimer.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import expm_multiply

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gaussianx import dynamics, fock, plotting
from gaussianx.experiment import Config, cache_or_run, read_rows, run_cli, write_rows
from gaussianx.gaussian import fermions, lindblad
from gaussianx.lattice import rectangular_hopping
from gaussianx.minimizers import minimize
from gaussianx.operator import Hubbard
from gaussianx.vqs import FermionGaussian

if __package__:
    from . import kraus_data as kd
else:
    import kraus_data as kd


OUT = Path(__file__).resolve().parent
WEB = OUT.parents[1] / "docs" / "assets" / "benchmarks" / "kraus_hubbard"
CACHE = OUT / "1206_3102_fig2_data.nc"
STARTS = ("matched", "tracial", "neel", "discrete")
KEYS = (
    "dG_fro",
    "drho_fro",
    "pur_ex",
    "pur_fgs",
    "nup_ex",
    "ndn_ex",
    "nup_fgs",
    "ndn_fgs",
)


class Ring(Config):
    u: float = 4.0
    hopping: float = 1.0
    mu: float = -2.0
    kappa: float = 1.0
    length: int = 4
    last: int = 417
    subdivisions: int = 40
    seed: int = 7
    intervals: tuple[int, ...] = (
        1,
        2,
        4,
        5,
        8,
        10,
        12,
        16,
        20,
        25,
        32,
        40,
        50,
        64,
        100,
    )


class Options(Config):
    root: Path = Path("runs/hubbard_loss")
    plot_only: bool = False
    pilot: bool = False


def generator(h, jumps, kappa):
    """QuTiP uses column-major vectorization. Conjugate to act on row vectors of entries."""
    import qutip

    operators = [qutip.Qobj(sparse.csr_matrix(a) * np.sqrt(kappa)) for a in jumps]
    master = qutip.liouvillian(qutip.Qobj(sparse.csr_matrix(h)), operators)
    return master.data.as_scipy().conj().tocsr()


def exact(H, space, kappa, ts):
    """Exponential action of the Lindbladian in a conserved sector.

    A jump preserves total number and raises both spin indices of a
    density-matrix element together. The singlet therefore reaches
    only blocks with equal bra and ket magnetizations, both nonnegative.
    The exponential acts on the row-major vectorization of rho.
    """
    occ = np.asarray(space.occupations)
    D, M = occ.shape
    L = M // 2
    h = np.asarray(fock.to_dense(H, space))
    energies, vectors = np.linalg.eigh(h)
    v = vectors[:, 0]
    rho0 = np.outer(v, v.conj())
    src, dst, sign, i, j = map(np.asarray, space.hop_table)
    ops = np.zeros((M, M, D, D))
    ops[i, j, dst, src] = sign
    sites = np.arange(L)
    ops[np.arange(M), np.arange(M)] = np.eye(D)[None] * occ.T[:, :, None]
    gen = generator(h, ops[sites + L, sites], kappa)
    nup = occ[:, L:].sum(axis=1)
    keep = ((nup[:, None] == nup) & (nup >= L // 2)).ravel()
    if np.max(abs(rho0.ravel()[~keep])) > 1e-12 or energies[1] - energies[0] < 1e-10:
        raise ArithmeticError("Expected a nondegenerate balanced ground state")
    if np.max(abs(gen[~keep][:, keep])) > 1e-12:
        raise ArithmeticError("Spin blocks are not invariant")
    gen = gen[keep][:, keep]
    path = np.zeros((len(ts), D**2), dtype=complex)
    path[:, keep] = expm_multiply(
        gen, rho0.ravel()[keep], start=ts[0], stop=ts[-1], num=len(ts)
    )
    path = path.reshape(-1, D, D)
    trace = np.trace(path, axis1=-2, axis2=-1)
    trace_error = float(np.max(abs(trace - 1)))
    if trace_error > 1e-10:
        raise ArithmeticError(f"Exact trace error {trace_error}")
    path /= trace[:, None, None]
    np.testing.assert_allclose(path, path.conj().transpose(0, 2, 1), atol=1e-12)
    C = np.einsum("tab,ijba->tij", path, ops, optimize=True)
    up = np.einsum("tii->t", C[:, L:, L:]).real
    down = np.einsum("tii->t", C[:, :L, :L]).real
    np.testing.assert_allclose(up + down, L, rtol=0, atol=1e-12)
    af = np.diag(path[0]).real @ (occ[:, L : L + 1] * occ[:, :L])
    fm = np.diag(path[-1]).real @ (occ[:, L : L + 1] * occ[:, L:])
    metrics = dict(
        E0=float(energies[0]),
        gap=float(energies[1] - energies[0]),
        trace_error=trace_error,
        dimension=int(keep.sum()),
        min_eigenvalue=float(np.linalg.eigvalsh(path).min()),
    )
    out = dict(
        nup_ex=up,
        ndn_ex=down,
        pur_ex=np.sum(abs(path) ** 2, axis=(1, 2)),
        af_init=af,
        fm_final=fm,
    )
    return path, C, out, metrics


def initial(H, cfg, C):
    L = cfg.length
    field = 0.35 * cfg.u * jnp.diag((-1.0) ** jnp.arange(L))
    h = jax.scipy.linalg.block_diag(H.hopping + field, H.hopping - field)
    neel = FermionGaussian.fermi_sea(h, L)
    sol = minimize(H, neel, normal_only=True, max_steps=2000, tol=1e-10).checked()
    trial = np.asarray(sol.value.density_matrix)
    np.testing.assert_allclose(np.trace(trial), L, rtol=0, atol=1e-9)
    starts = jnp.stack([C, jnp.eye(2 * L) / 2, trial])
    return jax.vmap(lambda m: FermionGaussian.from_density(m).Gamma_f)(starts), sol


class GaussianPath(NamedTuple):
    """Gaussian states at integer times, with their purity and spin populations."""

    Gammas: np.ndarray
    purities: np.ndarray
    n_up: np.ndarray
    n_dn: np.ndarray


@partial(jax.jit, static_argnames=("last", "subdivisions"))
def gauss(G, H, kappa, last, subdivisions):
    r"""Fourth-order propagation of the Gaussian projection, retaining only the observation times.

    The covariance follows its mean-field Hamiltonian and the dissipator of the jumps
    $c^\dagger_{x\uparrow} c_{x\downarrow}$.
    """
    down = jnp.arange(len(H.hopping))
    up = down + len(down)

    def velocity(g):
        coherent = FermionGaussian(g).real_time_rhs(H).Gamma_f
        return coherent + lindblad.quadratic_jump_dissipator_rhs(g, up, down, kappa)

    def advance(g, _):
        g = dynamics.rk4_step(velocity, g, 1 / subdivisions)
        return fermions.symmetrize_nambu_covariance(g)

    def observe(g):
        n = jnp.diag(FermionGaussian(g).density_matrix).real
        purity = jnp.exp(fermions.log_purity(g))
        return GaussianPath(g, purity, n[up].sum(), n[down].sum())

    def one(g):
        steps, _ = dynamics.strided(last * subdivisions, subdivisions)
        return dynamics.record_steps(advance, g, steps, observe)[1]

    return jax.vmap(one)(G.astype(complex))


def projection_errors(L, alphas, seed, quartic):
    r"""Test Theorem 1 on a random mixed Gaussian state of a Hubbard ring with $L$ sites.

    The state is $\rho(\theta)\propto\exp(-K-\sum_a\theta_a Q_a)$ with a random quadratic $K$ and
    the products $Q_a$ of two Majorana operators. Its tangent vectors at $\theta=0$ are derivatives
    of the matrix exponential in Fock space. For every $\alpha$ project the Lindblad derivative
    $\dot\rho$ onto them with the metric

    $$
    \langle A,B\rangle_\alpha=\tfrac12\,\mathrm{tr}\left[A^\dagger\rho^{-\alpha}B\rho^{\alpha-1}
    +A^\dagger\rho^{\alpha-1}B\rho^{-\alpha}\right].
    $$

    For every $\alpha$ return the largest difference over $a$ between $\mathrm{tr}(Q_a\dot\rho)$ and
    its value for the projected derivative. The theorem states that it vanishes. As a control, `quartic`
    times $\sum_x n_{x\uparrow}n_{x\downarrow}$ is added to $K$. The state is then not Gaussian and the
    differences depend on $\alpha$.
    """
    space = fock.FermionFock(2 * L)
    c, cd = map(np.asarray, space.fermion_ops())
    a, b, p, q = np.random.default_rng(seed).normal(size=(4, 2 * L, 2 * L))
    h = (a + a.T + 1j * (b - b.T)) / 2
    D = 0.15 * (p - p.T + 1j * (q - q.T))
    pairs = np.einsum("ij,iab,jbc->ac", D, cd, cd)
    K = np.einsum("ij,iab,jbc->ac", h, cd, c) + pairs + pairs.conj().T
    K += quartic * (cd[L:] @ c[L:] @ cd[:L] @ c[:L]).sum(axis=0)
    majorana = np.concatenate(space.majorana_ops())
    i, j = np.triu_indices(4 * L, 1)
    Q = 1j * majorana[i] @ majorana[j]

    def state(theta):
        rho = jax.scipy.linalg.expm(-(K + jnp.tensordot(theta, Q, axes=1)))
        return rho / jnp.trace(rho)

    zero = jnp.zeros(len(Q))
    rho = np.asarray(state(zero))
    tangents = np.moveaxis(np.asarray(jax.jacfwd(state)(zero)), -1, 0)
    # A ring of two sites has two bonds.
    hopping = rectangular_hopping((L,), t=-1.0, pbc=True, double_bonds=True)
    H = Hubbard(hopping - 2 * jnp.eye(L), 4.0)
    lindblad_matrix = generator(np.asarray(fock.to_dense(H, space)), cd[L:] @ c[:L], 1.0)
    velocity = (lindblad_matrix @ rho.ravel()).reshape(rho.shape)
    w, U = np.linalg.eigh(rho)
    T, V = (U.conj().T @ x @ U for x in (tangents, velocity))
    errors = []
    for alpha in alphas:
        metric = np.outer(w**-alpha, w ** (alpha - 1))
        metric = (metric + metric.T) / 2
        gram = np.einsum("mab,nab->mn", T.conj(), metric * T).real
        overlap = np.einsum("mab,ab->m", T.conj(), metric * V).real
        projected = np.tensordot(np.linalg.solve(gram, overlap), tangents, axes=1)
        errors.append(np.max(abs(np.einsum("aij,ji->a", Q, projected - velocity))))
    return np.asarray(errors)


def distances(C, rho, space, gaussian, pur):
    # For normal states dGamma = sqrt(8) ||delta C||_F in the real
    # Majorana convention. Only the block with N = L contributes to
    # the cross term in ||rho - rho_G||_F^2. The purity of rho_G
    # must still include all sectors.
    M = C.shape[-1]
    gc = gaussian.Gammas[:, :, M:, M:]
    np.testing.assert_allclose(gaussian.Gammas[:, :, :M, M:], 0, atol=1e-11)
    dg = np.sqrt(8 * np.sum(abs(gc - C) ** 2, axis=(2, 3)))

    def overlap(pair):
        c, r = pair
        return jnp.vdot(fock.normal_sector_density(c, space), r).real

    def inner(path):
        return jax.lax.map(overlap, (path, jnp.asarray(rho)), batch_size=4)

    cross = np.asarray(jax.lax.map(inner, jnp.asarray(gc)))
    squared = pur + gaussian.purities - 2 * cross
    if squared.min() < -1e-10:
        raise ArithmeticError("Negative squared Hilbert-Schmidt distance")
    return dg, np.sqrt(np.maximum(0, squared))


def occupation_kernel(H, kappa, space, rho0):
    r"""Precompute the adjoint channel on momentum occupations.

    Translation, number and axial spin invariance make each projected
    normal density diagonal in spin and momentum. For an occupation word
    $I$ in that basis let $T_{Ik}(h)=\langle I|\exp(h\mathcal L^*) n_k|I\rangle$.
    Each new occupation is the average of this column with respect to the
    independent occupations of the previous Gaussian. The first step can
    act on the correlated ground state itself. All particle sectors enter
    subsequent steps, including those absent in the initial state.
    """
    from scipy.linalg import block_diag

    m = space.n_modes
    L = m // 2
    W = block_diag(*([np.fft.fft(np.eye(L)) / np.sqrt(L)] * 2))
    full = fock.FermionFock(m, spinful=True)
    occ = np.asarray(full.occupations)
    Q = np.asarray(fock.orbital_lift(jnp.asarray(W), full))
    np.testing.assert_allclose(Q.conj().T @ Q, np.eye(full.dim), atol=1e-12)
    c, cd = map(np.asarray, full.fermion_ops())
    gen = generator(
        np.asarray(fock.to_dense(H, full)), [cd[i + L] @ c[i] for i in range(L)], kappa
    )
    # Off-diagonal momentum coherences within a population block are
    # allowed. The two populations agree between bra and ket.
    label = (L + 1) * occ[:, :L].sum(axis=1) + occ[:, L:].sum(axis=1)
    keep = label[:, None] == label
    mask = keep.ravel()
    if gen[~mask][:, mask].nnz:
        raise ArithmeticError("The spin blocks must be invariant.")
    adjoint = gen[mask][:, mask].conj().T.tocsr()
    i, j = np.nonzero(keep)
    weights = Q[i, :] * Q[j, :].conj()
    operators = weights @ occ
    # Embed the correlated state in the full space in its original basis.
    ids = np.asarray(space.occupations, int) @ (1 << np.arange(m - 1, -1, -1))
    np.testing.assert_array_equal(occ[ids], space.occupations)
    initial = np.zeros((full.dim, full.dim), dtype=complex)
    initial[np.ix_(ids, ids)] = rho0
    psi = initial[keep]
    Qn = Q[np.ix_(ids, ids)]

    def step(h):
        obs = expm_multiply(h * adjoint, operators)
        channel = weights.conj().T @ obs
        first = obs.conj().T @ psi
        np.testing.assert_allclose(channel.imag, 0, atol=1e-12)
        np.testing.assert_allclose(first.imag, 0, atol=1e-12)
        np.testing.assert_allclose(
            channel.sum(axis=1), occ.sum(axis=1), atol=1e-11, rtol=0
        )
        return channel.real, first.real

    def forward(h):
        # A non-reflection-symmetric test distinguishes a Fourier mode
        # from its complex conjugate. Propagate a full density matrix.
        p = np.linspace(0.13, 0.81, m)
        probs = np.prod(np.where(occ, p, 1 - p), axis=1)
        full_gaussian = (Q * probs) @ Q.conj().T
        states = np.stack([initial, full_gaussian]).reshape(2, -1)
        propagated = expm_multiply(h * gen, states.T).T.reshape(2, full.dim, full.dim)
        modes = np.einsum("ik,iab->kab", W.conj(), c)
        number = modes.conj().swapaxes(1, 2) @ modes
        return probs, np.einsum("tij,kji->tk", propagated, number)

    return step, forward, W, Qn, full


def interval_test(cfg, H, space, rho, C, out):
    r"""Compare the continuous projection with exact evolution between projections.

    Each time interval $h$ is tested with two rules. One projects the
    initial state before starting, the other projects for the first time
    at $h$. Neither rule changes the exact trajectory used as a reference.
    """
    step, forward, W, Qn, full = occupation_kernel(H, cfg.kappa, space, rho[0])
    L = cfg.length
    initial = W.T @ C[0] @ W.conj()
    p0 = np.diag(initial).real
    np.testing.assert_allclose(initial, np.diag(p0), atol=1e-12)
    exact_prob = np.einsum("ab,tab->tb", Qn.conj(), rho @ Qn).real
    np.testing.assert_allclose(exact_prob.sum(axis=1), 1.0, atol=1e-11)

    @jax.jit
    def advance(matrix, first, n):
        # The state is represented by its occupations in the eigenbasis
        # of translations. Both initial conditions share the same channel.
        def one(p, _):
            return fock.occupation_probabilities(p, full) @ matrix

        # The first short interval has already elapsed on both paths.
        # Complete n - 1 applications before recording t=1, then n
        # applications between successive integer observations.
        p = jnp.stack([one(jnp.asarray(p0), None), first])
        counts = jnp.full((cfg.last,), n).at[0].add(-1)
        inputs = jnp.zeros((cfg.last, max(cfg.intervals)), dtype=bool)
        _, path = dynamics.record_steps(one, p, inputs, lambda occ: occ, counts=counts)
        return path[1:].swapaxes(0, 1)

    values = {}
    for n in cfg.intervals:
        T, first = step(1 / n)
        p = np.asarray(advance(T, first, n))
        if p.min() < -1e-10 or p.max() > 1 + 1e-10:
            raise ArithmeticError("The occupations must be probabilities.")
        np.testing.assert_allclose(p.sum(axis=2), L, rtol=0, atol=1e-9)
        G = (W.conj() * p[..., None, :]) @ W.T
        dg = np.sqrt(8 * np.sum(abs(G - C[None, 1:]) ** 2, axis=(2, 3)))
        purity = (p**2 + (1 - p) ** 2).prod(axis=2)
        prob = np.asarray(fock.occupation_probabilities(p, space))
        cross = np.sum(prob * exact_prob[None, 1:], axis=-1)
        drho = np.sqrt(np.maximum(0, out["pur_ex"][None, 1:] + purity - 2 * cross))
        rows = dict(
            dG_fro=dg,
            drho_fro=drho,
            pur_fgs=purity,
            ndn_fgs=p[:, :, :L].sum(axis=-1),
            nup_fgs=p[:, :, L:].sum(axis=-1),
        )
        for name, a in rows.items():
            values.setdefault("interval_" + name, []).append(a)
            if n == 20:
                # The discrete trajectory begins at the exact ground state.
                start = dict(
                    dG_fro=0.0, drho_fro=0.0, pur_fgs=1.0, ndn_fgs=L / 2, nup_fgs=L / 2
                )
                out[name] = np.vstack([out[name], np.r_[start[name], a[1]]])
        if n == 20:
            probs, evolved = forward(1 / n)
            err = np.max(abs(evolved - np.stack([first, probs @ T])))
            if err > 1e-11:
                raise ArithmeticError(
                    "Forward evolution disagrees with adjoint channel."
                )
            out.update(
                first_occupations=first, channel=T, occupations=p[1], forward_check=err
            )
    out.update({k: np.stack(v) for k, v in values.items()})
    out["intervals"] = np.asarray(cfg.intervals)


def compute(cfg: Ring):
    time0 = perf_counter()
    L = cfg.length
    H = Hubbard(
        rectangular_hopping((L,), t=-cfg.hopping, pbc=True) + cfg.mu * jnp.eye(L), cfg.u
    )
    space = fock.FermionFock(2 * L, L, spinful=True)
    ts = np.arange(cfg.last + 1, dtype=float)
    rho, C, out, metrics = exact(H, space, cfg.kappa, ts)
    print(
        "Fixed-number Lindblad evolution", metrics, perf_counter() - time0, flush=True
    )
    G, sol = initial(H, cfg, C[0])
    out.update(ts=ts, initial_covariances=G)
    coarse, fine = [
        jax.device_get(gauss(G, H, cfg.kappa, cfg.last, n * cfg.subdivisions))
        for n in (1, 2)
    ]
    np.testing.assert_allclose(fine.n_up + fine.n_dn, L, rtol=0, atol=5e-10)
    down = 1 / (2 + cfg.kappa * ts)
    np.testing.assert_allclose(fine.n_dn[1], L * down, atol=1e-8, rtol=0)
    np.testing.assert_allclose(
        fine.purities[1], (down**2 + (1 - down) ** 2) ** (2 * L), atol=1e-9, rtol=0
    )
    # For both translation-invariant initial states, the off-site
    # entries of C obey the same scalar decay equation.
    gc = fine.Gammas[:2, :, 2 * L :, 2 * L :]
    diff = C[0] - np.eye(2 * L) / 2
    check = 2 * down[:, None, None] * diff
    np.testing.assert_allclose(gc[0] - gc[1], check, rtol=0, atol=1e-8)
    dg, drho = distances(C, rho, space, fine, out["pur_ex"])
    out.update(
        dG_fro=dg,
        drho_fro=drho,
        pur_fgs=fine.purities,
        nup_fgs=fine.n_up,
        ndn_fgs=fine.n_dn,
    )
    interval_test(cfg, H, space, rho, C, out)
    metrics.update(
        channel_error=float(out["forward_check"]),
        neel_total=float(sol.objective),
        neel_residual=float(sol.residual),
        neel_steps=int(sol.steps),
        max_step_change=float(np.max(abs(fine.Gammas - coarse.Gammas))),
        max_purity_change=float(np.max(abs(fine.purities - coarse.purities))),
        max_number_change=float(np.max(abs(fine.n_up - coarse.n_up))),
    )
    print(
        "Continuous and finite time projections",
        metrics,
        perf_counter() - time0,
        flush=True,
    )
    alphas = (0.0, 0.25, 0.5)
    out.update(alphas=np.array(alphas))
    for name, strength in (("tangent", 0.0), ("control", 0.5)):
        out[name] = projection_errors(2, alphas, cfg.seed, strength)
    if out["tangent"].max() > 1e-11 or out["control"].min() < 1e-2:
        raise ArithmeticError("The projection test of Theorem 1 failed")
    metrics.update(seconds=perf_counter() - time0)
    return metrics, out


def make_figure(a, ref):
    """Retain the first few samples and the long relaxation tail on one axis."""
    with plotting.style():
        fig, ax = plt.subplots(2, 2, figsize=(9.0, 6.35), layout="constrained")
        t = a["ts"]
        blue, red, green = "#164477", "#b24228", "#077363"

        def markers(panel, key, color, shape="o", step=1):
            points = [r for r in ref if r["quantity"] == key]
            # Thin only the displayed symbols. Keep all vertices in the CSV.
            points = [
                r
                for j, r in enumerate(points)
                if j < 5 or j % step == 0 or j == len(points) - 1
            ]
            x = [r["x"] if r["panel"] == "a" else int(r["elapsed"]) for r in points]
            panel.plot(
                x,
                [r["published"] for r in points],
                linestyle="none",
                marker=shape,
                ms=4,
                mfc="white",
                mew=0.85,
                mec=color,
                zorder=5,
            )

        p = ax[0, 0]
        for key, label, col, mark in [
            ("af_init", r"Ground state, $\uparrow\downarrow$", blue, "s"),
            ("fm_final", r"Steady state, $\uparrow\uparrow$", red, "o"),
        ]:
            p.plot(np.arange(1, 5), a[key], color=col, label=label, lw=1.6)
            markers(p, key, col, mark)
        p.set(
            xticks=[1, 2, 3, 4],
            xlabel="Site $x$",
            ylim=(0, 1.07),
            ylabel=r"$\langle n_{1\uparrow}n_{x\sigma}\rangle$",
        )
        p.legend(loc="center", frameon=False, fontsize=9)
        p = ax[0, 1]
        for j, style in [(0, "--"), (3, "-")]:
            for key, name, col in [
                ("dG_fro", r"$d\Gamma$", blue),
                ("drho_fro", r"$d\rho$", red),
            ]:
                p.plot(
                    t,
                    a[key][j],
                    style,
                    color=col,
                    lw=1.65,
                    label=name + (r", $h\to 0$" if j == 0 else r", $h = 0.05$"),
                )
        markers(p, "dG_fro", blue, "o", 13)
        markers(p, "drho_fro", red, "s", 13)
        p.set(ylim=(-0.04, 2.55), ylabel="Frobenius distance")
        p.legend(loc="upper right", fontsize=8.5, frameon=False)
        p = ax[1, 0]
        p.plot(t, a["pur_ex"], color=blue, lw=1.6, label="Exact")
        p.plot(t, a["pur_fgs"][3], color=red, lw=1.6, label=r"$h = 0.05$")
        p.plot(t, a["pur_fgs"][0], "--", color=green, lw=1.6, label=r"$h\to 0$")
        markers(p, "pur_ex", blue, "o", 4)
        markers(p, "pur_fgs", red, "s", 21)
        p.set(ylim=(-0.03, 1.08), ylabel=r"Purity $\mathrm{tr}(\rho^2)$")
        p.legend(loc="lower right", fontsize=9, frameon=False)
        p = ax[1, 1]
        for key, name, col in [
            ("nup", r"$\uparrow$", blue),
            ("ndn", r"$\downarrow$", red),
        ]:
            p.plot(t, a[key + "_ex"], color=col, lw=1.65, label="Exact " + name)
            p.plot(
                t,
                a[key + "_fgs"][3],
                "--",
                color=col,
                lw=1.65,
                label=r"$h = 0.05$ " + name,
            )
            markers(p, key + "_ex", col, "o", 3)
            markers(p, key + "_fgs", col, "s", 12)
        p.set(ylim=(-0.12, 4.12), ylabel="Particle number", yticks=[0, 1, 2, 3, 4])
        p.legend(loc="center right", ncol=2, fontsize=8.5, frameon=False)
        for label, p in zip(
            [
                "a   Spin correlations",
                "b   Exact and Gaussian states",
                "c   Purity",
                "d   Populations",
            ],
            ax.flat,
            strict=True,
        ):
            p.set_title(label, loc="left", fontsize=11, pad=6)
            if p is not ax[0, 0]:
                p.set_xscale("function", functions=(np.log1p, np.expm1))
                p.set(
                    xlim=(-0.045, 460),
                    xticks=[0, 1, 4, 20, 100, 400],
                    xlabel=r"Elapsed time $\kappa t$",
                )
        fig.supxlabel(
            "Open symbols show published values. Time is spaced logarithmically in 1 + κt.",
            fontsize=9,
            color="#3e4650",
        )
        WEB.mkdir(parents=True, exist_ok=True)
        plotting.savefig(
            fig,
            OUT / "repro_1206_fig2.pdf",
            webp=WEB / "repro_1206_fig2.webp",
            close=True,
        )


def values(a, name, start):
    arr = a[name]
    return arr[start] if arr.ndim == 2 else arr


def collect(run):
    a = run.load_arrays()
    rows = []
    for i, start in enumerate(STARTS):
        for k, t in enumerate(a["ts"]):
            rows.append(
                dict(
                    start=start,
                    t=t,
                    **{
                        ("dGamma_fro" if key == "dG_fro" else key): values(a, key, i)[k]
                        for key in KEYS
                    },
                )
            )
    write_rows(OUT / "1206_3102_dissipative_tdvp.csv", rows, lineterminator="\n")
    write_rows(
        OUT / "1206_3102_alpha.csv",
        [
            dict(alpha=x, gaussian=y, control=z)
            for x, y, z in zip(a["alphas"], a["tangent"], a["control"], strict=True)
        ],
        lineterminator="\n",
    )
    write_rows(
        OUT / "1206_3102_diagnostics.csv",
        [dict(run=run.id, **{k: v for k, v in run.metrics.items() if k != "seconds"})],
        lineterminator="\n",
    )
    kd.open_system(CACHE, a)
    return a


def interval_comparison(a, ref):
    """Use only the early covariance distance to identify the time step."""
    records = []
    for ii, n in enumerate(a["intervals"]):
        for j, first in enumerate(("zero", "after evolution")):
            for name in ("dG_fro", "drho_fro", "pur_fgs", "ndn_fgs", "nup_fgs"):
                for window in ("1 to 29", "30 onwards"):
                    points = [
                        r
                        for r in ref
                        if r["quantity"] == name
                        and r["x"] > 1
                        and ((r["x"] <= 30) == (window == "1 to 29"))
                    ]
                    t = np.array([r["x"] - 1 for r in points])
                    measured = np.array([r["published"] for r in points])
                    error = np.array([r["dy"] for r in points])
                    delta = a["interval_" + name][ii, j, t - 1] - measured
                    records.append(
                        dict(
                            steps_per_unit=n,
                            interval=1 / n,
                            first_projection=first,
                            observable=name,
                            window=window,
                            calibration=name == "dG_fro" and window == "1 to 29",
                            samples=len(t),
                            matched=int(np.sum(abs(delta) <= error)),
                            rms=np.sqrt(np.mean(delta**2)),
                            maximum=np.max(abs(delta)),
                        )
                    )
    write_rows(OUT / "1206_3102_projection_intervals.csv", records, lineterminator="\n")


def spin_counts(a, ref):
    r"""Test the homogeneous Gaussian decay law and the measured total number.

    With no coherences between spins, on a translation-invariant ring at
    half filling, Wick factorization gives $\dot q=-\kappa q^2$ for the
    mean down density. Both spin blocks approach the polarized covariance
    with the same factor $2q$. A staggered spin density is a control.
    """
    t = a["ts"]
    L = len(a["af_init"])
    q = 1 / (2 + Ring().kappa * t)
    final = np.diag(np.repeat([0.0, 1.0], L))
    initial = a["initial_covariances"][:, 2 * L :, 2 * L :]
    C = final + (initial[:, None] - final) * (2 * q[:, None, None])
    eigen = np.linalg.eigvalsh(C)
    purity = np.prod(eigen**2 + (1 - eigen) ** 2, axis=-1)
    down_error = a["ndn_fgs"] - L * q
    purity_error = a["pur_fgs"][: len(initial)] - purity
    np.testing.assert_allclose(down_error[:2], 0, atol=1e-8, rtol=0)
    np.testing.assert_allclose(purity_error[:2], 0, atol=1e-8, rtol=0)
    neel = STARTS.index("neel")
    if abs(down_error[neel, 1]) < 1e-3 or abs(purity_error[neel, 1]) < 1e-3:
        raise ArithmeticError(
            "The staggered determinant failed to distinguish the decay rules"
        )
    readings = {
        (r["quantity"], r["x"] - 1): r
        for r in ref
        if r["quantity"] in ("nup_fgs", "ndn_fgs")
    }
    rows = []
    for i, time in enumerate(t):
        up, dn = (readings.get((name, i)) for name in ("nup_fgs", "ndn_fgs"))
        if up is None or dn is None:
            continue
        total = up["published"] + dn["published"]
        allowance = up["dy"] + dn["dy"]
        row = dict(
            elapsed=time,
            published_up=up["published"],
            published_down=dn["published"],
            total=total,
            reading=allowance,
            delta=L - total,
            contains_half_filling=abs(L - total) <= allowance,
            down_rule=L * q[i],
            down_exact=a["ndn_ex"][i],
        )
        for j, start in enumerate(STARTS):
            row[start + "_down_minus_rule"] = down_error[j, i]
            if j < len(initial):
                row[start + "_purity_minus_rule"] = purity_error[j, i]
        rows.append(row)
    write_rows(OUT / "1206_3102_spin_counts.csv", rows, lineterminator="\n")


def compare(a):
    rows = read_rows(
        OUT / "published_1206_3102_fig2.csv",
        types=dict(x=int, published=float, dy=float),
    )
    table = []
    for r in rows:
        key = r["quantity"]
        for i, start in enumerate(STARTS):
            y = a[key]
            if y.ndim == 1 and i:
                continue
            path = values(a, key, i)
            k = r["x"]
            value = path[k - 1]
            record = dict(
                **r,
                start=start if y.ndim == 2 else "exact",
                calculated=value,
                delta=value - r["published"],
                overlap=abs(value - r["published"]) <= r["dy"],
                at_tick="",
                delta_tick="",
                overlap_tick="",
            )
            if r["panel"] != "a":
                record.update(
                    at_tick=path[k],
                    delta_tick=path[k] - r["published"],
                    overlap_tick=abs(path[k] - r["published"]) <= r["dy"],
                )
            table.append(record)
    write_rows(OUT / "1206_3102_fig2_comparison.csv", table, lineterminator="\n")
    interval_comparison(a, rows)
    spin_counts(a, rows)
    return rows


def main(opts: Options):
    if opts.plot_only:
        a = kd.load(CACHE)
    else:
        cfg = Ring(last=8) if opts.pilot else Ring()
        with jax.enable_x64():
            run = cache_or_run(cfg, lambda _: compute(cfg), root=opts.root)
        if opts.pilot:
            return
        a = collect(run)
    ref = compare(a)
    make_figure(a, ref)


if __name__ == "__main__":
    run_cli(Options, main)
