"""Signed returns, stationary-lag matrices and actual two-time Gram matrices.

For kets sampled at t_i the Gram matrix G_ij = ⟨ψ(t_i)|ψ(t_j)⟩ is positive
semidefinite by construction. The injection definition of 1707.05902v1
Eqs. (66)–(68) uses only its first row C(t) = G_0j and assumes the lag matrix
L_ij = C(t_j − t_i). One time-independent Hamiltonian acting exactly gives
G = L; projected nonlinear dynamics need not.
"""

from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import tyro

from gaussianx import driver, operator, plotting, vqs
from gaussianx.observable import spectra

HERE = Path(__file__).parent
N_FFT = 16384
KEYS = ["w", "lag", "gram", "w_hard", "hard", "C"]  # arrays of `curves_N<n>.npz`
CASES = {
    "HB": operator.Polaron(0.0, 0.5),
    "HR": operator.Polaron(0.0, 1.0),
    "SB": operator.Polaron(0.0, 0.5, ssh=True),
    "SR": operator.Polaron(0.88, 1.0, ssh=True),
}


def keep(ket, H, initial):
    return ket


@jax.jit
def gram_matrix(path):
    """All pairwise overlaps, one row at a time to bound memory."""
    return jax.lax.map(lambda bra: jax.vmap(bra.overlap)(path), path)


def kets(H, state, duration, spacing, step):
    """RK4 kets at 0, spacing, …, duration (both ends)."""
    stride = round(spacing / step)
    run = driver.RealTime(H, vqs.BosonKet(state), dt=spacing / stride)
    _, path = run.trajectory(round(duration / spacing) * stride, keep, stride=stride)
    return path


class Window(NamedTuple):
    """Phase-independent comparison of the two matrices on one window."""

    samples: int
    gram_min: float  # lowest eigenvalue of G / M: zero up to roundoff
    lag_min: float  # lowest eigenvalue of L / M: negative excludes any measure
    lag_negative: float  # summed negative eigenvalues of L / M
    defect_max: float  # max |G − L|
    defect_rms: float  # Frobenius norm of G − L over M
    lag_fejer_min: float  # most negative triangular-window injection value
    lag_fejer_negative: float  # its negative weight
    gram_fejer_min: float


def window(gram, spacing):
    gram = jnp.asarray(gram)
    m = len(gram)
    lag = spectra.lag_matrix(gram[0])
    eig_lag = jnp.linalg.eigvalsh(lag) / m
    w, from_lag = spectra.fejer(lag, spacing, n_fft=N_FFT)
    _, from_gram = spectra.fejer(gram, spacing, n_fft=N_FFT)
    summary = Window(
        m,
        *map(
            float,
            (
                jnp.linalg.eigvalsh(gram)[0] / m,
                eig_lag[0],
                jnp.minimum(eig_lag, 0).sum(),
                jnp.abs(gram - lag).max(),
                jnp.linalg.norm(gram - lag) / m,
                from_lag.min(),
                jnp.maximum(-from_lag, 0).sum() * (w[1] - w[0]),
                from_gram.min(),
            ),
        ),
    )
    return summary, *map(np.asarray, (w, from_lag, from_gram))


@partial(jax.jit, static_argnames="size")
def _lines(w, A, floor, size):
    """Rows of `lines` for the first `size` maxima, and the number of maxima. Pure."""
    index = jnp.arange(len(A))
    slope = jnp.diff(A)
    # Strict extrema: a sample exceeds, or lies below, both neighbors.
    peak = (slope[:-1] > 0) & (slope[1:] < 0) & (A[1:-1] >= floor * A.max())
    low = jnp.pad((slope[:-1] < 0) & (slope[1:] > 0), 1)
    (top,) = jnp.nonzero(jnp.pad(peak, 1), size=size, fill_value=0)
    a = jax.lax.cummax(jnp.where(low, index, 0))[top]
    b = jax.lax.cummin(jnp.where(low, index, len(A) - 1), reverse=True)[top]
    half = A[top] / 2

    @partial(jax.vmap, in_axes=(0, 0, 0, None))
    def crossing(level, first, last, sign):
        # sign · A increases from `first` to `last`; ±∞ outside keeps xp sorted.
        inside = jnp.where(index > last, jnp.inf, sign * A)
        return jnp.interp(sign * level, jnp.where(index < first, -jnp.inf, inside), w)

    left = jnp.where(A[a] < half, crossing(half, a, top, 1.0), jnp.nan)
    right = jnp.where(A[b] < half, crossing(half, top, b, -1.0), jnp.nan)
    between = (index >= a[:, None]) & (index <= b[:, None])
    weight = jnp.sum(between * A, axis=1) * (w[1] - w[0])
    return jnp.stack((w[top], A[top], weight, right - left), axis=1), peak.sum()


def lines(w, A, *, floor=0.01, size=256):
    """Local maxima above `floor` of the tallest, with weights between the flanking minima.

    Rows of (ω, height, weight, FWHM), at most `size` of them. The
    half-height crossings are interpolated on the monotone flanks and are NaN
    where a flank stays above half height.
    """
    rows, count = _lines(jnp.asarray(w), jnp.asarray(A), floor, size)
    if count > size:
        raise ValueError(f"{count} maxima exceed size={size}.")
    return np.asarray(rows)[:count]


def refine(H, state, duration, spacing, step):
    """Windows T/8…T, a doubled spacing, and the change under a halved step."""
    coarse = np.asarray(gram_matrix(kets(H, state, duration, spacing, step)))
    fine = np.asarray(gram_matrix(kets(H, state, duration, spacing, step / 2)))
    np.testing.assert_allclose(np.diag(fine), 1, atol=1e-6)
    m = len(fine) - 1
    rows = []
    for divisor, stride in [(8, 1), (4, 1), (2, 1), (1, 1), (1, 2)]:
        index = np.arange(0, m // divisor + 1, stride)
        cut = np.ix_(index, index)
        summary, *_ = window(fine[cut], spacing * stride)
        rows.append(
            {
                "T": duration / divisor,
                "spacing": spacing * stride,
                "step": step / 2,
                **summary._asdict(),
                "step_gram": abs(fine[cut] - coarse[cut]).max(),
                "step_return": abs(fine[0, index] - coarse[0, index]).max(),
            }
        )
    return fine, rows


def controls(duration=20.0, spacing=0.2, step=0.01):
    """Cases where the Gaussian manifold contains the exact evolution."""
    t = np.arange(round(duration / spacing) + 1) * spacing
    r = 0.55
    mixer = operator.Harmonic(jnp.kron(jnp.eye(2), jnp.array([[1.0, 0.4], [0.4, 1.0]])))
    squeezed = vqs.BosonGaussian(
        jnp.zeros(4), jnp.diag(jnp.exp(jnp.array([-2 * r, 0, 2 * r, 0])))
    )
    u = np.exp(-1j * t) * np.cos(0.4 * t)
    vacuum = vqs.BosonGaussian.vacuum(8)
    S = 4.0  # (g/ω)² of the atomic control
    cases = {
        "harmonic": (
            mixer,
            squeezed,
            np.exp(-1j * t) / np.sqrt(np.cosh(r) ** 2 - u**2 * np.sinh(r) ** 2),
        ),
        "atomic": (
            operator.Polaron(0.0, 1.0, t0=0.0),
            vacuum,
            np.exp(S * (np.expm1(-0.5j * t) + 0.5j * t)),
        ),
        "zero coupling": (
            operator.Polaron(0.88, 0.0),
            vacuum,
            np.exp(2j * np.cos(0.88) * t),
        ),
    }
    rows = []
    for name, (H, state, exact) in cases.items():
        gram, table = refine(H, state, duration, spacing, step)
        error = abs(gram[0] - exact).max()
        for row in table:
            rows.append({"case": name, "N": state.Delta_R.size // 2, **row})
            assert row["defect_max"] < 1e-7 and row["lag_min"] > -1e-9, (name, row)
        assert error < 1e-7, (name, error)
        print(
            f"{name}: max |C − exact|={error:.2g}, max |G − L|={table[3]['defect_max']:.2g}"
        )
    return rows


def injections(n, duration, spacing, step, cases=CASES):
    rows, peaks, curves = [], [], {}
    for name, H in cases.items():
        gram, table = refine(H, vqs.BosonGaussian.vacuum(n), duration, spacing, step)
        rows += [{"case": name, "N": n, **row} for row in table]
        _, w, from_lag, from_gram = window(gram, spacing)
        # Rectangular window: the bare finite-time transform of Eqs. (66)–(68).
        w_hard, G = map(
            np.asarray, spectra.retarded(jnp.asarray(gram[0]), spacing, n_fft=N_FFT)
        )
        hard = -G.imag / np.pi
        for definition, grid, A in [
            ("injection, rectangular", w_hard, hard),
            ("injection, triangular", w, from_lag),
            ("Gram, triangular", w, from_gram),
        ]:
            for omega, height, weight, fwhm in lines(grid, A):
                peaks.append(
                    {
                        "case": name,
                        "N": n,
                        "T": duration,
                        "definition": definition,
                        "omega": omega,
                        "height": height,
                        "weight": weight,
                        "FWHM": fwhm,
                    }
                )
        curves[name] = dict(
            zip(KEYS, (w, from_lag, from_gram, w_hard, hard, gram[0]), strict=True)
        )
        print(name, {k: f"{v:.3g}" for k, v in table[3].items()}, flush=True)
    return rows, peaks, curves


@plotting.style()
def figure(curves, n, duration, path):
    """Published definition under two windows, and the two-time alternative."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(7.4, 5.6))
    axes = fig.subplots(3, 4, sharex=True)
    printed = pd.read_csv(HERE / "fig5" / "peaks.csv")
    rows = [
        ("w_hard", "hard", "Injection\nrectangular", plotting.INK),
        ("w", "lag", "Injection\ntriangular", plotting.BLUE),
        ("w", "gram", "Gram matrix\ntriangular", plotting.RUST),
    ]
    for column, (case, data) in zip(axes.T, curves.items(), strict=True):
        H = CASES[case]
        column[0].set_title(
            f"{'SSH' if H.ssh else 'Holstein'}   $g={H.g:g}$\n$k={H.k:g}$", fontsize=9
        )
        for ax, (grid, key, label, colour) in zip(column, rows, strict=True):
            w, A = data[grid], data[key]
            band = (w >= -4.5) & (w <= 0)
            ax.axhline(0, color=plotting.GRAY, lw=0.55)
            ax.plot(w[band], A[band], color=colour, lw=0.8)
            for omega in printed.omega_t0[printed.series == case]:
                ax.axvline(omega, color=plotting.GRAY, lw=0.4, ls=":")
            if case == "HB":
                ax.set_ylabel(label + "\n$t_0A$")
        column[-1].set(xlim=(-4.5, 0), xlabel=r"$\omega/t_0$")
    fig.suptitle(
        rf"Vacuum injection     $N={n}$     $T t_0={duration:g}$     no damping"
        "     dotted: printed Fig. 5 features",
        fontsize=9,
    )
    plotting.savefig(fig, path)


def main(
    n: int = 8,
    duration: float = 40.0,
    spacing: float = 0.2,
    step: float = 0.005,
    output: Path | None = None,
    replot: bool = False,
):
    """Run the exact controls and the four Fig. 5 injections.

    Args:
        n: Ring size (the paper uses 50).
        duration: Longest window in units of 1/t0.
        spacing: Sampling interval of the kets; Nyquist bound π/spacing.
        step: Coarser RK4 step; every row uses step/2 and reports the change.
        output: Directory for `gram_N<n>.csv`, `peaks_N<n>.csv`, `gram_N<n>.pdf`
            and the plotted curves `curves_N<n>.npz`.
        replot: Only redraw the figure from the curves in `output`.
    """
    if replot:
        with np.load(output / f"curves_N{n}.npz") as data:
            curves = {
                case: {key: data[f"{case}_{key}"] for key in KEYS} for case in CASES
            }
        figure(curves, n, duration, output / f"gram_N{n}.pdf")
        return
    rows = controls()
    table, peaks, curves = injections(n, duration, spacing, step)
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        for name, data in [("gram", rows + table), ("peaks", peaks)]:
            pd.DataFrame(data).to_csv(
                output / f"{name}_N{n}.csv",
                index=False,
                lineterminator="\n",
                float_format="%.8g",
            )
        np.savez_compressed(
            output / f"curves_N{n}.npz",
            **{
                f"{case}_{key}": value
                for case, values in curves.items()
                for key, value in values.items()
            },
        )
        figure(curves, n, duration, output / f"gram_N{n}.pdf")


if __name__ == "__main__":
    with jax.enable_x64():
        tyro.cli(main)
