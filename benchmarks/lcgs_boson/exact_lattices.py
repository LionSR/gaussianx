"""Exact stationary states of driven cavities with losses on rings and square lattices, in the basis of plane waves.

The translations and the parity of the number of photons are symmetries of the master equation. The stationary density
matrix therefore only connects states with the same total momentum and the same parity, and is found as one dense block
for each such sector.
"""

from functools import partial
import math

import numpy as np
import qutip
import scipy.sparse
from scipy.sparse.linalg import LinearOperator, eigs

from gaussianx.models.wigner_vmg import KerrLatticeSpec


def operators(spec: KerrLatticeSpec, shape: tuple[int, ...], photons: int):
    """K = iH + sum J^dag J / 2, the jumps J, and the numbers of photons `(M, states)` in the plane waves.

    The basis contains all states with at most `photons` photons in all.
    """
    M = spec.n_modes
    one = qutip.enr_destroy([2] * M, 1)
    H, jumps = spec.lindblad_operators(one)
    K = 1j * H + 0.5 * sum(J.dag() * J for J in jumps)
    # Energy of one photon in every plane wave, times i, plus half of its loss rate.
    rates = np.fft.fftn(np.reshape([(one[0] * K * x.dag())[0, 0] for x in one], shape)).ravel()

    a = [x.to("csr").data_as("csr_matrix") for x in qutip.enr_destroy([photons + 1] * M, photons)]
    n = np.rint([(x.conj().T @ x).diagonal().real for x in a]).astype(int)
    k = np.indices(shape).reshape(-1, M)
    # Pairs of photons with the total momentum K: sum_j exp(-i K j) a_j^2 / sqrt(M) = sum_q a_q a_(K - q) / sqrt(M)
    partner = partial(np.ravel_multi_index, dims=shape, mode="wrap")
    pairs = [sum(a[i] @ a[j] for i, j in enumerate(partner(total[:, None] - k))) / math.sqrt(M) for total in k.T]
    drive = math.sqrt(M) * spec.G * pairs[0].conj().T
    K = 0.5 * (1j * spec.U + spec.eta) * sum(B.conj().T @ B for B in pairs) + 0.5j * (drive + drive.conj().T)
    jumps = [math.sqrt(2 * rate.real) * x for rate, x in zip(rates, a, strict=True)]
    jumps += [math.sqrt(spec.eta) * B for B in pairs]
    return (K + scipy.sparse.diags(rates @ n)).tocsr(), jumps, n


def stationary_state(spec: KerrLatticeSpec, shape: tuple[int, ...], photons: int) -> dict[str, float]:
    """Photons per cavity, parity and g1 in the stationary state with at most `photons` photons.

    The state fulfils K rho + rho K^dag = sum J rho J^dag. It is the eigenvector with the eigenvalue one of the map from
    rho to the solution X of K X + X K^dag = sum J rho J^dag, and Arnoldi's method finds it in few applications.
    `last_states` is the probability of the two largest numbers of photons, and `deviation` the distance of the computed
    eigenvalue from one.
    """
    K, jumps, n = operators(spec, shape, photons)
    total, k = n.sum(axis=0), np.indices(shape).reshape(-1, len(n))
    momentum = np.ravel_multi_index(k @ n, shape, mode="wrap")
    _, sector = np.unique(2 * momentum + total % 2, return_inverse=True)
    states = [np.flatnonzero(sector == s) for s in range(sector.max() + 1)]
    sizes = [len(rows) for rows in states]
    if 8 * sum(size**2 for size in sizes) >= 2**31:
        raise ValueError("The density matrix is too large for ARPACK, which counts with integers of 32 bits.")

    blocks = []  # Every jump leads from one sector to one other: (after, before, matrix).
    for J in jumps:
        for before, columns in enumerate(states):
            if (part := J[:, columns]).nnz:
                after = sector[part.nonzero()[0][0]]
                blocks.append((after, before, part[states[after]]))
    modes = []  # eigenvectors V of K in every sector, their inverse, and the sums of two eigenvalues
    for rows in states:
        values, V = np.linalg.eig(K[rows][:, rows].toarray())
        modes.append((V, np.linalg.inv(V), values[:, None] + values.conj()))

    def split(x):
        parts = np.split(x, np.cumsum(np.square(sizes))[:-1])
        return [part.reshape(size, size) for part, size in zip(parts, sizes, strict=True)]

    def after_one_jump(x):
        before = split(x)
        source = [np.zeros_like(rho) for rho in before]
        for i, j, J in blocks:
            source[i] += J @ (J.conj() @ before[j].T).T
        solved = (V @ (W @ S @ W.conj().T / r) @ V.conj().T for (V, W, r), S in zip(modes, source, strict=True))
        return np.concatenate([X.ravel() for X in solved])

    start = np.concatenate([np.eye(size).ravel() for size in sizes])
    jump_map = LinearOperator((len(start), len(start)), after_one_jump, dtype=complex)
    # The default of `maxiter` is ten times the length of the vector, which can exceed the integers of ARPACK.
    value, vector = eigs(jump_map, k=1, v0=start, ncv=8, tol=1e-8, maxiter=100)
    p = np.zeros(len(total))
    for rows, rho in zip(states, split(vector[:, 0]), strict=True):
        p[rows] = (np.diag(rho) / vector[0, 0]).real
    p /= p.sum()
    N = total @ p
    return {
        "n": N / len(n),
        "parity": (1 - 2 * (total % 2)) @ p,
        "g1": np.cos(2 * np.pi * k[0] / shape[0]) @ n @ p / N,
        "last_states": p[total >= photons - 1].sum(),
        "deviation": abs(value[0] - 1),
    }
