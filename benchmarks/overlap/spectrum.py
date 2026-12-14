"""Finite-time LLP vacuum injection, arXiv:1707.05902v1 Sec. III B."""

import argparse
import csv
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from flowngs import driver, operator, plotting, vqs
from flowngs.observable import spectra

T, DT, ETA = 40, 0.02, 0.15  # observation time, sample spacing, damping
N_FFT = 32768
TIMES = np.arange(round(T / DT) + 1) * DT


class Samples(NamedTuple):
    C: jax.Array
    phase: jax.Array
    energy: jax.Array
    purity: jax.Array
    least_eigenvalue: jax.Array
    squeezed_number: jax.Array


def measure(ket, H, initial):
    if isinstance(ket.state, vqs.Coherent):
        return Samples(
            initial.overlap(ket), ket.phase, ket.state.expect(H), 0.0, 1.0, 0.0
        )
    G = ket.state.Gamma_b
    sigma = jnp.kron(jnp.array([[0, 1], [-1, 0]]), jnp.eye(len(G) // 2))
    return Samples(
        initial.overlap(ket),
        ket.phase,
        ket.state.expect(H),
        jnp.max(abs(G @ sigma @ G - sigma)),
        jnp.linalg.eigvalsh(G)[0],
        (jnp.trace(G) - len(G)) / 4,
    )


def trajectory(state, H, stride):
    start = perf_counter()
    run = driver.RealTime(H, vqs.BosonKet(state), dt=DT / stride)
    _, observed = run.trajectory((len(TIMES) - 1) * stride, measure, stride=stride)
    y = jax.device_get(observed)
    drift = abs(y.energy - y.energy[0]).max()
    print(
        f"  h={DT / stride} {perf_counter() - start:.2f}s: "
        f"E(0)={y.energy[0]:.8f} drift={drift:.3g} "
        f"purity={y.purity.max():.3g} min eig={y.least_eigenvalue.min():.3g}"
    )
    for key, values in y._asdict().items():
        bad = np.flatnonzero(~np.isfinite(values))
        if bad.size:
            raise FloatingPointError(f"nonfinite {key} at t={TIMES[bad[0]]}")
    assert_allclose(y.C[0], 1, atol=1e-13, rtol=0)
    assert abs(y.C).max() < 1 + 1e-10 and y.least_eigenvalue.min() > 0
    assert max(drift, y.purity.max()) < 2e-5
    return y


def transform(C, *, eta=ETA, decimate=1):
    omega, G = jax.device_get(
        spectra.retarded(
            jnp.asarray(C[::decimate]),
            DT * decimate,
            eta=eta,
            n_fft=N_FFT // decimate,
        )
    )
    A = -G.imag / np.pi
    area = A.sum() * (2 * np.pi / (N_FFT * DT))
    assert_allclose(area, 1, atol=2e-13, rtol=0)
    return omega, G, A


def controls():
    # Analytic continuous finite-T resolvents, not FFTs of reference traces.
    vacuum = vqs.BosonGaussian.vacuum(8)
    for name, H in [
        ("bare", operator.Polaron(0.0, 0.0)),
        ("atomic", operator.Polaron(0.0, 1.0, t0=0.0)),
    ]:
        print(name)
        y = trajectory(vacuum, H, 4)
        S = (H.g / H.omega) ** 2
        n = np.arange(40)
        weights = np.exp(-S) * np.cumprod(np.r_[1, S / n[1:]])
        energies = -2 * H.t0 + H.omega * (n - S)
        assert_allclose(weights.sum(), 1)
        assert_allclose(y.energy[0], weights @ energies, atol=1e-13)
        exact = weights @ np.exp(-1j * np.outer(energies, TIMES))
        w, G, A = transform(y.C)
        band = abs(w) <= 8
        z = w[band] - energies[:, None] + 1j * ETA
        finite = weights @ (-np.expm1(1j * T * z) / z)
        infinite = weights @ (1 / z)
        error = abs(G[band] - finite).max()
        print(
            f"  max ΔC={abs(y.C - exact).max():.3g} ΔG={error:.3g} "
            f"finite vs infinite ΔA={abs(A[band] + infinite.imag / np.pi).max():.3g}"
        )
        assert abs(y.C - exact).max() < 1e-8 and error < 4e-4

    # Passive two-mode mixer: n quanta on input 1 return with amplitude u^n.
    # Include the zero point of Harmonic (unlike operator.Polaron).
    H = operator.Harmonic(jnp.kron(jnp.eye(2), jnp.array([[1.0, 0.4], [0.4, 1.0]])))
    z = np.exp(-1j * TIMES)
    u = z * np.cos(0.4 * TIMES)
    alpha, r = 0.6 + 0.4j, 0.55
    for a, s in [(alpha, 0.0), (0j, r)]:
        print(f"passive {a=} {s=}")
        d = 2 * jnp.array([a.real, 0, a.imag, 0])
        G = jnp.diag(jnp.exp(jnp.array([-2 * s, 0, 2 * s, 0])))
        y = trajectory(vqs.BosonGaussian(d, G), H, 8)
        assert_allclose(y.energy[0], 1 + abs(a) ** 2 + np.sinh(s) ** 2)
        exact = z * np.exp(abs(a) ** 2 * (u - 1))
        exact /= np.sqrt(np.cosh(s) ** 2 - u**2 * np.sinh(s) ** 2)
        error = abs(y.C - exact).max()
        minimum = transform(y.C * (1 - TIMES / T), eta=0)[2].min()
        print(f"  max ΔC={error:.3g} min triangular A={minimum:.3g}")
        assert error < 1e-8 and minimum > -1e-9


def check_moments(H, y):
    # C(-t)=C(t)*; sixth-order centered differences at zero before damping.
    c = y.C[1:4]
    m1 = -np.dot([45, -9, 1], c.imag) / (30 * DT)
    m2 = -np.dot([270, -27, 2], c.real - 1) / (90 * DT**2)
    bare = -2 * H.t0 * np.cos(H.k)
    variance = H.g**2 * (2 + 4 * np.sin(H.k) ** 2 if H.ssh else 1)
    assert_allclose(y.energy[0], bare, atol=1e-13)
    print(f"  moment errors {m1 - bare:.3g}, {m2 - bare**2 - variance:.3g}")
    assert_allclose([m1, m2], [bare, bare**2 + variance], rtol=0, atol=1e-4)


def injection(H, coherent, n=8):
    model = "SSH" if H.ssh else "Holstein"
    chart = "coherent" if coherent else "squeezed"
    print(f"{model} {chart} k={H.k} N={n}")
    vacuum = vqs.Coherent(jnp.zeros(2 * n)) if coherent else vqs.BosonGaussian.vacuum(n)
    coarse = trajectory(vacuum, H, 4)
    fine = trajectory(vacuum, H, 8)
    check_moments(H, fine)
    if coherent:
        assert np.all(fine.squeezed_number == 0)
    w, _, A = transform(fine.C)
    _, _, triangle = transform(fine.C * (1 - TIMES / T), eta=0)
    dw = 2 * np.pi / (N_FFT * DT)

    def difference(C, **kwargs):
        freq, _, other = transform(C, **kwargs)
        return abs(A[abs(w) <= 8] - other[abs(freq) <= 8]).max()

    row = {
        "model": model,
        "chart": chart,
        "N": n,
        "k": H.k,
        "g": H.g,
        "E_initial": fine.energy[0],
        "Re_C_end": fine.C[-1].real,
        "Im_C_end": fine.C[-1].imag,
        "max_drift": abs(fine.energy - fine.energy[0]).max(),
        "max_purity": fine.purity.max(),
        "min_eig": fine.least_eigenvalue.min(),
        "max_n_sq": fine.squeezed_number.max(),
        "step_C": abs(fine.C - coarse.C).max(),
        "step_phase": abs(fine.phase - coarse.phase).max(),
        "step_A": difference(coarse.C),
        "sampling_A": difference(fine.C, decimate=2),
        "shorter_A": difference(fine.C[: 3 * (len(TIMES) - 1) // 4 + 1]),
        "lower_eta_A": difference(fine.C, eta=0.10),
        "area": A.sum() * dw,
        "band_area": A[abs(w) <= 8].sum() * dw,
        "negative_area": np.maximum(-A, 0).sum() * dw,
        "min_A": A.min(),
        "min_triangular_A": triangle.min(),
        "max_bin": w[A.argmax()],
    }
    print(f"  ΔC={row['step_C']:.3g} ΔA={row['step_A']:.3g} min A={A.min():.3g}")
    return row, w, A


def run():
    controls()
    rows, curves = [], []
    for H in (operator.Polaron(0.0, 1.0), operator.Polaron(0.88, 1.0, ssh=True)):
        coherent, w, A = injection(H, True)
        squeezed, _, B = injection(H, False)
        larger, _, other = injection(H, False, n=12)
        print(f"  N=8 vs 12: max ΔA={abs(B - other)[abs(w) <= 8].max():.4g}")
        rows.extend((coherent, squeezed, larger))
        curves.append((f"{squeezed['model']}   $k={H.k:g}$", w, A, B))
    return rows, curves


@plotting.style()
def write(rows, curves):
    import matplotlib.pyplot as plt

    with Path(__file__).with_suffix(".csv").open("w", newline="") as f:
        table = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        table.writeheader()
        for row in rows:
            table.writerow(
                {k: f"{v:.10g}" if isinstance(v, float) else v for k, v in row.items()}
            )

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.65))
    fig.suptitle(
        r"Vacuum injection     $N=8$     $g/t_0=1$     $\omega_0/t_0=0.5$"
        rf"     $T t_0={T}$     $\eta/t_0={ETA}$",
        fontsize=9,
    )
    for ax, (title, w, A, B), limits in zip(
        axes, curves, [(-4, 1), (-7, 3)], strict=True
    ):
        band = (w >= limits[0]) & (w <= limits[1])
        ax.axhline(0, color=plotting.GRAY, lw=0.55)
        ax.plot(w[band], A[band], "--", color=plotting.RUST, label="Coherent")
        ax.plot(w[band], B[band], color=plotting.BLUE, label="Squeezed")
        ax.set_title(title)
        ax.set(xlim=limits, xlabel=r"$\omega/t_0$")
    axes[0].set_ylabel(r"$t_0\, A(\omega)$")
    axes[0].legend(loc="upper right")
    plotting.savepdf(fig, Path(__file__).with_suffix(".pdf"))
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate CSV and PDF")
    args = parser.parse_args()
    with jax.enable_x64():
        rows, curves = run()
    if args.write:
        write(rows, curves)
