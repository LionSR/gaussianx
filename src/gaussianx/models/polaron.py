r"""One electron coupled to phonons in the Lee–Low–Pines frame (`1707.05902`, Sec. III).

`operator.Polaron` is the Hamiltonian at one total momentum. Its variational states are the pure Gaussian states of
the phonons with the momenta $q_m = 2\pi m / N$ ($m = 0, \dots, N-1$), in blocked $(x, p)$ order. The minima come
from `minimizers.minimize` and the dynamics after an electron is added from `driver.RealTime`.
"""

import jax
import jax.numpy as jnp
from jax import Array

from ..operator import Polaron
from ..vqs import BosonGaussian


def localized(n: int, g: float, omega: float = 0.5) -> BosonGaussian:
    r"""Ground state of the Holstein model without hopping: the site of the electron is displaced by $-2g/\omega$."""
    return BosonGaussian.coherent(jnp.full(n, -g / (omega * jnp.sqrt(n))))


def residue(state: BosonGaussian) -> Array:
    r"""Weight $Z_k$ of the bare electron, which is the overlap with the phonon vacuum squared (Eq. 61)."""
    d = state.Delta_R
    M = (state.Gamma_b + jnp.eye(d.size)) / 2
    return jnp.exp(-d @ jnp.linalg.solve(M, d) / 4 - jnp.linalg.slogdet(M)[1] / 2)


def cloud(state: BosonGaussian) -> BosonGaussian:
    r"""The phonons on the sites at the distances $0, \dots, N-1$ (modulo $N$) from the electron (Eqs. 63–65)."""

    def rotate(a):
        x, p = jnp.split(a, 2, axis=0)
        z = jnp.fft.ifft(x + 1j * p, axis=0, norm="ortho")
        return jnp.concatenate((z.real, z.imag))

    # VΓVᵀ as two axis transforms, without constructing the dense Fourier map V.
    return BosonGaussian(rotate(state.Delta_R), rotate(rotate(state.Gamma_b).T).T)


def weak_coupling(H: Polaron, n: int) -> tuple[Array, Array]:
    r"""Energy and residue in second-order perturbation theory in the coupling, on a ring of `n` sites.

    One-phonon states only:
    $E = \varepsilon_k - \sum_q |M_q|^2/\Delta_q$, $Z = 1 - \sum_q |M_q|^2/\Delta_q^2$,
    with $\varepsilon_k = -2t_0 \cos k$, $\Delta_q = \omega + \varepsilon_{k-q} - \varepsilon_k$,
    and $|M_q|^2 = g^2/n$ (Holstein) or $4g^2[\sin(k - q) - \sin k]^2/n$ (SSH).
    Meaningful only below the one-phonon threshold, where every $\Delta_q > 0$.
    Coherent states in the Lee–Low–Pines frame have the same $O(g^2)$ terms; squeezing enters at $O(g^4)$.
    """
    k, g, ssh, omega, t0 = H
    q = 2 * jnp.pi * jnp.arange(n) / n
    gap = omega + 2 * t0 * (jnp.cos(k) - jnp.cos(k - q))
    vertex = jnp.where(ssh, 4 * (jnp.sin(k - q) - jnp.sin(k)) ** 2, 1.0) * g**2 / n
    return -2 * t0 * jnp.cos(k) - (vertex / gap).sum(), 1 - (vertex / gap**2).sum()


def strong_coupling(H: Polaron) -> tuple[Array, Array, Array]:
    r"""Holstein expansion about $t_0 = 0$: `(first_order_E, second_order_E, Z)`.

    With $S = (g/\omega)^2$ and $F(x) = \sum_{m \ge 1} x^m/(m \cdot m!) = \mathrm{Ei}(x) - \gamma - \ln x$,
    $E_1 = -S\omega - 2t_0 e^{-S} \cos k$ is the Lang–Firsov band (also the energy of `localized`), and
    $E_2 = E_1 - (2t_0^2/\omega) e^{-2S}[F(2S) + F(S)\cos 2k]$ adds the virtual hops that
    leave the cloud behind ($\to -t_0^2\omega/g^2$ at large $S$). $Z = e^{-S}$ at zeroth order.
    """
    if H.ssh:
        raise ValueError("The expansion about t0 = 0 is that of the Holstein model.")
    S = (H.g / H.omega) ** 2

    def F(x):
        return jnp.where(x > 0, jax.scipy.special.expi(x) - jnp.euler_gamma - jnp.log(x), 0.0)

    first = -S * H.omega - 2 * H.t0 * jnp.exp(-S) * jnp.cos(H.k)
    virtual = F(2 * S) + F(S) * jnp.cos(2 * H.k)
    return first, first - 2 * H.t0**2 / H.omega * jnp.exp(-2 * S) * virtual, jnp.exp(-S)
