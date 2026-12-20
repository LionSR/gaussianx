r"""One spin per MPS site coupled to a conditionally displaced mode.

The Hamiltonian retains every complex force. Only the variational displacement
is restricted: for real weights r we use one complex amplitude multiplying
$A=\sum_i r_i Z_i$. All spin-dependent displacements are collinear, so a spin
flip has no spectator-dependent Weyl phase. The moving-frame spin Hamiltonian
then consists of local fields and one product of longitudinal sums (MPO bond
four). This is not the unrestricted site-dependent polaron TDVP.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import NamedTuple

import jax
from jax import Array, lax
import jax.numpy as jnp

from ..dynamics import rk4_step
from . import tdvp
from .clustered_dicke import _overlap
from .mpo_builder import _require_quimb


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SiteDickeState:
    r"""Local spin cores, displacement $(x+ip)/2=d+\ell A$ and squeezing.

    The spin center is at the left edge. Bulk arrays have padded axes
    (site, left, local, right) with open boundary index zero. The squeezed
    vacuum satisfies $(a-\zeta a^\dagger)|G\rangle=0$. No global phase is stored.
    """

    cores: Array
    displacement: Array
    response: Array
    zeta: Array

    def spin_mps(self):
        """Export the bare spin state to Quimb without merging any sites."""
        a = self.cores
        return _require_quimb().MatrixProductState(
            [a[0, 0], *list(a[1:-1]), a[-1, :, :, 0]], shape="lpr"
        )


class SiteDickeObservables(NamedTuple):
    r"""Per-site and averaged Pauli XYZ, normalized total spin, photons and energy."""

    site_pauli: Array
    pauli: Array
    spin_squared: Array
    photons: Array
    energy: Array


def _channel(e, a):
    # First output index is the input spin of the bra, then the ket.
    return jnp.einsum("aub,ak,ksr->usbr", a.conj(), e, a)


def _boundary(a):
    return jnp.zeros((a.shape[1], a.shape[1]), a.dtype).at[0, 0].set(1)


def _moments(a, r, f):
    r"""One forward/backward pass: 1,A,F,A²,AF and flip insertions."""
    edge = _boundary(a)
    empty = jnp.zeros_like(edge)

    def suffix(carry, inputs):
        core, w = inputs
        tr = jax.vmap(_channel, in_axes=(0, None))(carry, core.transpose(2, 1, 0))
        i, b = tr[:, 0, 0] + tr[:, 1, 1]
        return jnp.stack([i, b + w * (tr[0, 0, 0] - tr[0, 1, 1])]), carry

    _, rights = lax.scan(suffix, jnp.stack([edge, empty]), (a, r), reverse=True)

    def forward(carry, inputs):
        core, w, g, right = inputs
        tr = jax.vmap(_channel, in_axes=(0, None))(carry, core)
        i, b, c, b2, bc = tr[:, 0, 0] + tr[:, 1, 1]
        z, bz, cz = tr[:3, 0, 0] - tr[:3, 1, 1]
        up = tr[0, 0, 1]
        obs = (
            jnp.sum(up * right[0]),
            jnp.sum(tr[1, 0, 1] * right[0] + up * right[1]),
            jnp.sum(z * right[0]).real,
        )
        return jnp.stack(
            [
                i,
                b + w * z,
                c + g * z,
                b2 + 2 * w * bz + w * w * i,
                bc + w * cz + g * bz + w * g * i,
            ]
        ), obs

    sums, obs = lax.scan(
        forward, jnp.stack([edge, empty, empty, empty, empty]), (a, r, f, rights)
    )
    _, mean, force, square, cross = sums[:, 0, 0]
    return mean.real, force, square.real, cross, *obs


def _frame_rhs(frame, model, moments):
    r"""Project onto horizontal displaced one- and two-phonon tangents.

    Weighted linear regression in (1,A) gives the best affine oscillator
    velocity. The off-diagonal matrix elements contain the bra value of A,
    i.e. $A_{\ne i}\pm r_i$ for the two directions of each flip.
    """
    d, l, zeta = frame
    r = model.profile
    mean, force, square, cross, up, up_a, _ = moments
    overlap, beta = _overlap(d, -2 * l * r, zeta)
    flip = model.transverse * overlap
    q = flip * up
    s0 = 2j * jnp.sum(beta * q.imag)
    s1 = 2 * jnp.sum(beta * (1j * (flip * up_a).imag + r * q.real))
    two = 2 * jnp.sum(beta**2 * q.real)

    def unsqueeze(h):
        return (h - zeta * h.conj()) / jnp.sqrt(1 - abs(zeta) ** 2)

    var = square - mean**2
    active = var > 32 * jnp.finfo(var.dtype).eps * jnp.maximum(1.0, square)
    cov = cross - mean * force + unsqueeze(s1 - mean * s0)
    slope = jnp.where(active, cov / jnp.where(active, var, 1.0), 0j)
    intercept = model.drive + force + unsqueeze(s0) - mean * slope
    return -1j * jnp.stack(
        [
            model.omega * d + intercept,
            model.omega * l + slope,
            2 * model.omega * zeta + (1 - abs(zeta) ** 2) * two,
        ]
    )


def _spin_mpo(model, frame, velocity):
    r"""Projection on the vacuum tangent, dropping only scalar terms.

    The diagonal energy plus connection is
    $\mathrm{Re}[\alpha^*(\omega\alpha+2F-i\dot\alpha)]$.
    Factor its quadratic part as $A\sum_i b_i Z_i$.
    """
    d, l, zeta = frame
    r = model.profile
    a0 = model.omega * d + 2 * model.drive - 1j * velocity[0]
    a = model.omega * l * r + 2 * model.force - 1j * velocity[1] * r
    longitudinal = (d.conj() * a + l.conj() * a0 * r).real
    b = (l.conj() * a).real
    flip = model.transverse * _overlap(d, -2 * l * r, zeta)[0]

    def site(w, v, h, u):
        z = jnp.diag(jnp.array([1.0, -1.0]))
        local = jnp.array([[h, u], [u.conj(), -h]])
        eye = jnp.eye(2)
        zero = jnp.zeros_like(eye)
        return jnp.stack(
            [
                jnp.stack([eye, w * z, v * z, local]),
                jnp.stack([zero, eye, zero, v * z]),
                jnp.stack([zero, zero, eye, w * z]),
                jnp.stack([zero, zero, zero, eye]),
            ]
        )

    return jax.vmap(site)(r, b, longitudinal, flip)


def _total_spin(a, r, frame):
    r"""Stream the dressed exchange and ZZ pair sums without storing pairs.

    The overlap for $\sigma_i^+\sigma_j^-$ uses $2\ell(r_j-r_i)$, not
    the product of two one-flip overlaps. This diagnostic is quadratic
    in sites and is not required by an evolution step.
    """
    n = len(a)
    d, l, zeta = frame
    edge = _boundary(a)

    def suffix(right, core):
        tr = _channel(right, core.transpose(2, 1, 0))
        return tr[0, 0] + tr[1, 1], right

    _, rights = lax.scan(suffix, edge, a, reverse=True)

    def forward(carry, inputs):
        left, total_z, flips = carry
        core, right, i = inputs
        tr = _channel(left, core)
        tz = _channel(total_z, core)
        f = jax.vmap(_channel, in_axes=(0, None))(flips, core)
        ov, _ = _overlap(d, 2 * l * (r[i] - r), zeta)
        exchange = jnp.einsum("i,ibr,br->", ov, f[:, 1, 0], right).real
        zz = jnp.sum((tz[0, 0] - tz[1, 1]) * right).real
        return (
            tr[0, 0] + tr[1, 1],
            tz[0, 0] + tz[1, 1] + tr[0, 0] - tr[1, 1],
            (f[:, 0, 0] + f[:, 1, 1]).at[i].set(tr[0, 1]),
        ), 2 * zz + 8 * exchange

    _, pairs = lax.scan(
        forward,
        (edge, jnp.zeros_like(edge), jnp.zeros((n, *edge.shape), a.dtype)),
        (a, rights, jnp.arange(n)),
    )
    return (3 * n + pairs.sum()) / (n * (n + 2))


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SiteDicke:
    r"""One-mode Dicke Hamiltonian with a separate spin-1/2 for every ion.

    $H=\omega a^\dagger a + B\sum_i X_i + a^\dagger F + F^\dagger a$,
    $F=d_0+\sum_i f_i Z_i$. The reference spin MPS is dressed with a common
    squeezed vacuum displaced by $d+\ell\sum_i r_i Z_i$. This restricts the
    response direction, not the Hamiltonian or the spin permutation sector.

    Parameters
    ----------
    force
        Individual complex creation coefficients $f_i$, including any size scaling.
    omega, transverse, drive
        Signed frequency, Pauli field B and complex independent force. All
        Hamiltonian parameters use angular frequencies.
    profile
        Fixed real response weights $r_i$, one per spin. If omitted, use the
        largest principal quadrature of the complex forces, normalized to unit
        Euclidean norm. Supply a direction explicitly for a degenerate profile.
    """

    force: Array
    omega: Array
    transverse: Array
    drive: Array = 0j
    profile: Array | None = None

    def _resolved(self):
        f = jnp.asarray(self.force)
        if (
            f.ndim != 1
            or len(f) < 2
            or any(jnp.shape(x) for x in (self.omega, self.transverse, self.drive))
        ):
            raise ValueError(
                "Provide at least two forces and scalar omega, transverse and drive"
            )
        if jnp.iscomplexobj(self.omega) or jnp.iscomplexobj(self.transverse):
            raise ValueError("omega and transverse must be real")
        if self.profile is None:
            angle = jnp.angle(jnp.sum(f * f)) / 2
            r = (f * jnp.exp(-1j * angle)).real
            norm = jnp.linalg.norm(r)
            r = r / jnp.where(norm > 0, norm, 1)
        else:
            r = jnp.asarray(self.profile)
            if r.shape != f.shape or jnp.iscomplexobj(r):
                raise ValueError("profile must have one real entry per site")
        return replace(self, force=f, profile=r)

    def product_state(
        self,
        phase: Array = 0.0,
        *,
        polar: Array = jnp.pi / 2,
        displacement: Array = 0j,
        max_bond: int = 8,
    ) -> SiteDickeState:
        r"""Prepare $(\cos(\theta_i/2), e^{i\phi_i}\sin(\theta_i/2))$ and a coherent mode.

        The angles may be scalars or site arrays. The allocated width sets
        the bond cap for future pulses; the initial physical rank is one.
        """
        n = len(self._resolved().force)
        if max_bond < 1:
            raise ValueError("max_bond must be positive")
        t, p = (jnp.broadcast_to(jnp.asarray(x), (n,)) for x in (polar, phase))
        spin = jnp.stack([jnp.cos(t / 2), jnp.exp(1j * p) * jnp.sin(t / 2)], axis=1)
        dtype = jnp.result_type(spin, displacement, jnp.asarray(self.force), 1j)
        cores = jnp.zeros((n, max_bond, 2, max_bond), dtype).at[:, 0, :, 0].set(spin)
        zero = jnp.zeros((), dtype)
        return SiteDickeState(cores, jnp.asarray(displacement, dtype), zero, zero)

    @jax.jit
    def measure(self, state: SiteDickeState) -> SiteDickeObservables:
        r"""Return dressed XYZ, $4\langle S^2\rangle/[N(N+2)]$, mode occupation and total energy.

        The exchange sum takes quadratic time in N with linear memory.
        """
        model = self._resolved()
        if len(model.force) != len(state.cores):
            raise ValueError("State and force must have the same number of sites")
        d, l, z = state.displacement, state.response, state.zeta
        mean, force, square, cross, up, _, sz = _moments(
            state.cores, model.profile, model.force
        )
        ov, _ = _overlap(d, -2 * l * model.profile, z)
        plus = ov * up
        site = jnp.stack([2 * plus.real, 2 * plus.imag, sz], axis=1)
        photons = (
            abs(d) ** 2
            + 2 * (d.conj() * l).real * mean
            + abs(l) ** 2 * square
            + abs(z) ** 2 / (1 - abs(z) ** 2)
        )
        interaction = d.conj() * (self.drive + force) + l.conj() * (
            mean * self.drive + cross
        )
        energy = (
            self.omega * photons
            + self.transverse * site[:, 0].sum()
            + 2 * interaction.real
        )
        s2 = _total_spin(state.cores, model.profile, (d, l, z))
        return SiteDickeObservables(site, site.mean(axis=0), s2, photons, energy)

    @partial(jax.jit, static_argnames=("steps", "krylov_m"))
    def evolve(
        self, state: SiteDickeState, duration: float, *, steps: int, krylov_m: int = 6
    ) -> SiteDickeState:
        r"""Evolve a constant pulse in angular-frequency units, up to global phase.

        Use a half-step predictor and a midpoint moving-frame Hamiltonian in
        symmetric two-site TDVP sweeps. Work and storage per step are linear
        in the site count at fixed bond and Krylov dimensions. Check convergence
        separately in time step, bond cap and Krylov dimension. Use float64.
        """
        model = self._resolved()
        if len(model.force) != len(state.cores) or steps < 1 or krylov_m < 2:
            raise ValueError("Check site count, positive steps and krylov_m >= 2")
        dt = duration / steps

        def advance(_, carry):
            a, frame = carry
            initial = _moments(a, model.profile, model.force)
            velocity = _frame_rhs(frame, model, initial)
            guess = tdvp._tdvp2_scan(
                a, _spin_mpo(model, frame, velocity), dt / 2, krylov_m
            )
            mid = rk4_step(_frame_rhs, frame, dt / 2, model, initial)
            moments = _moments(guess, model.profile, model.force)
            w = _spin_mpo(model, mid, _frame_rhs(mid, model, moments))
            return tdvp._tdvp2_scan(a, w, dt, krylov_m), rk4_step(
                _frame_rhs, frame, dt, model, moments
            )

        start = jnp.stack([state.displacement, state.response, state.zeta])
        a, frame = lax.fori_loop(0, steps, advance, (state.cores, start))
        return SiteDickeState(a, *frame)

    @partial(jax.jit, static_argnames=("samples", "steps", "krylov_m"))
    def echo(
        self,
        state: SiteDickeState,
        spacing: float,
        *,
        samples: int,
        steps: int,
        krylov_m: int = 6,
    ) -> SiteDickeObservables:
        r"""Measure independent midpoint-drive echoes including time zero.

        Each duration has its own midpoint. Only the independent force changes
        sign. Use steps substeps per half-spacing; the pulse prefixes are shared.
        The leading axis of each returned array indexes echo duration.
        """
        if samples < 1:
            raise ValueError("samples must be positive")
        second = replace(self, drive=-self.drive)

        def block(model, y):
            return model.evolve(y, spacing / 2, steps=steps, krylov_m=krylov_m)

        def endpoint(prefix, i):
            prefix = lax.cond(i > 0, lambda y: block(self, y), lambda y: y, prefix)
            final = lax.fori_loop(0, i, lambda _, y: block(second, y), prefix)
            return prefix, self.measure(final)

        return lax.scan(endpoint, state, jnp.arange(samples))[1]
