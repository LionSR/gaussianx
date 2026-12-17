"""Standalone node-qualification script for Pfaffian, determinant, and fermion overlap AD.

Compares raw upstream `fermix` (`fermix.det`, `fermix.pf`) and `gaussianx`'s
singular-safe wrappers (`pfaffian.det_smooth`, `pfaffian.pf`, `slater_overlap`,
`bipartite_thouless_overlap`, `thouless_overlap`) against independent exact
cofactor and roots-of-unity Cauchy-integral oracles across regular,
approaching-zero, and exact-zero real and complex matrices (0th, 1st, and 2nd
derivatives).

Run with:
    python benchmarks/pfaffian/qualify_nodes.py --self-test
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import sys
import warnings

import fermix
import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.gaussian import pfaffian
from gaussianx.gaussian.fermion_overlap import (
    bipartite_thouless_overlap,
    slater_overlap,
    thouless_overlap,
)
from gaussianx.observable.fock_estimators import UNSUPPORTED_DERIVATIVE_REGIMES


@dataclass(frozen=True)
class QualificationRow:
    kernel: str
    dtype: str
    regime: str
    eps: float
    raw_errs: tuple[float, float, float] | None
    gx_errs: tuple[float, float, float]
    gx_passed: bool
    note: str = ""


def _cauchy_oracle(holo_fn, *, radius: float = 0.25, n_roots: int = 32) -> tuple[complex, complex, complex]:
    """Roots-of-unity Cauchy-integral oracle for (f(0), f'(0), f''(0))."""
    k = np.arange(n_roots, dtype=np.float64)
    omega = np.exp(2j * np.pi * k / n_roots)
    vals = np.array([complex(holo_fn(radius * w)) for w in omega], dtype=np.complex128)
    d0 = np.mean(vals)
    d1 = np.mean(vals * omega ** (-1)) / radius
    d2 = 2.0 * np.mean(vals * omega ** (-2)) / (radius**2)
    return d0, d1, d2


def _exact_det_cofactor_oracle(M0: np.ndarray, M1: np.ndarray) -> tuple[complex, complex, complex]:
    """Exact polynomial cofactor expansion for det(M0 + t M1) at t = 0."""
    n = M0.shape[0]
    c0 = np.linalg.det(M0)
    c1 = 0.0 + 0.0j
    for j in range(n):
        B = M0.copy()
        B[:, j] = M1[:, j]
        c1 += np.linalg.det(B)
    c2 = 0.0 + 0.0j
    for j1 in range(n):
        for j2 in range(j1 + 1, n):
            B = M0.copy()
            B[:, j1] = M1[:, j1]
            B[:, j2] = M1[:, j2]
            c2 += np.linalg.det(B)
    return c0, c1, 2.0 * c2


def _laplace_pfaffian(A: np.ndarray) -> complex:
    """Memoized Laplace expansion of Pf(A) for small skew matrices (exact, O(2^n n))."""
    n = len(A)
    if n == 0:
        return 1.0 + 0.0j
    if n % 2 == 1:
        return 0.0 + 0.0j
    memo: dict[int, complex] = {0: 1.0 + 0.0j}

    def _rec(mask: int) -> complex:
        cached = memo.get(mask)
        if cached is not None:
            return cached
        lsb = mask & -mask
        i = lsb.bit_length() - 1
        rem = mask ^ lsb
        total = 0.0 + 0.0j
        pos = 0
        m = rem
        while m:
            b = m & -m
            j = b.bit_length() - 1
            val = A[i, j]
            if val != 0:
                sub = _rec(rem ^ b)
                total += (val * sub) if (pos % 2 == 0) else (-val * sub)
            pos += 1
            m ^= b
        memo[mask] = total
        return total

    return _rec((1 << n) - 1)


def _random_unitary(rng: np.random.Generator, n: int, *, complex_: bool) -> np.ndarray:
    m = rng.normal(size=(n, n))
    if complex_:
        m = m + 1j * rng.normal(size=(n, n))
    q, r = np.linalg.qr(m)
    d = np.diag(r)
    ph = np.where(np.abs(d) > 0, d / np.where(np.abs(d) > 0, np.abs(d), 1.0), 1.0)
    return q * ph[None, :]


def _make_jitted_eval_012(fn_of_args_and_t):
    @jax.jit
    def _eval(*args):
        t0 = jnp.asarray(0.0, dtype=jnp.float64)

        def f(t):
            return fn_of_args_and_t(*args, t)

        return f(t0), jax.jacfwd(f)(t0), jax.jacfwd(jax.jacfwd(f))(t0)

    def _call(*args) -> tuple[complex, complex, complex]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", fermix.FermixFallbackWarning)
            d0, d1, d2 = _eval(*args)
        return complex(d0), complex(d1), complex(d2)

    return _call


_RAW_DET_012 = _make_jitted_eval_012(lambda M0, H1, t: fermix.det(M0 + t * H1))
_GX_DET_012 = _make_jitted_eval_012(lambda M0, H1, t: pfaffian.det_smooth(M0 + t * H1))
_RAW_PF_012 = _make_jitted_eval_012(lambda A0, B1, t: fermix.pf(A0 + t * B1))
_GX_PF_012 = _make_jitted_eval_012(lambda A0, B1, t: pfaffian.pf(A0 + t * B1))
_GX_SLATER_012 = _make_jitted_eval_012(lambda X, Y0, Y1, t: slater_overlap(X, Y0 + t * Y1))
_GX_BIP_012 = _make_jitted_eval_012(lambda F, G0, G1, t: bipartite_thouless_overlap(F, G0 + t * G1))
_GX_TH_012 = _make_jitted_eval_012(lambda F, G0, G1, t: thouless_overlap(F, G0 + t * G1))


def _rel_or_abs_errs(
    got: tuple[complex, complex, complex],
    ref: tuple[complex, complex, complex],
) -> tuple[float, float, float]:
    out = []
    for g, r in zip(got, ref, strict=True):
        if not (np.isfinite(g.real) and np.isfinite(g.imag)):
            out.append(float("inf"))
        else:
            out.append(float(abs(g - r) / max(abs(r), 1.0)))
    return (out[0], out[1], out[2])


def run_qualification(*, tol: float = 1e-10) -> list[QualificationRow]:
    """Run all matrix and overlap node-qualification checks and return rows."""
    jax.config.update("jax_enable_x64", True)
    rows: list[QualificationRow] = []

    for complex_ in (False, True):
        dt_name = "complex128" if complex_ else "float64"
        dtype = np.complex128 if complex_ else np.float64
        rng = np.random.default_rng(20260 + int(complex_))

        def rmat(r: int, c: int) -> np.ndarray:
            m = rng.normal(scale=0.6, size=(r, c))
            return (m + 1j * rng.normal(scale=0.6, size=(r, c))) if complex_ else m

        # 1. Determinant: regular, near-zero, exact corank-1, exact corank-2 (axis-aligned & dense)
        U4 = _random_unitary(rng, 4, complex_=complex_)
        V4 = _random_unitary(rng, 4, complex_=complex_)
        H1 = rmat(4, 4).astype(dtype)
        det_cases = [
            ("regular", 0.5, 1, True),
            ("near_zero", 1e-6, 1, True),
            ("near_zero", 1e-14, 1, True),
            ("exact_r1", 0.0, 1, True),
            ("exact_r2", 0.0, 2, False),
        ]
        for label, eps, corank, rotated in det_cases:
            diag = np.array([eps if i < corank else 1.0 + 0.3 * i for i in range(4)], dtype=dtype)
            M0 = (U4 @ np.diag(diag) @ V4.conj().T) if rotated else np.diag(diag)
            ref = _exact_det_cofactor_oracle(M0, H1)
            M0_j, H1_j = jnp.asarray(M0), jnp.asarray(H1)
            raw_errs = _rel_or_abs_errs(_RAW_DET_012(M0_j, H1_j), ref)
            gx_errs = _rel_or_abs_errs(_GX_DET_012(M0_j, H1_j), ref)
            note = "upstream fermix.det d2 fails" if max(raw_errs) > 1e-3 else ""
            rows.append(
                QualificationRow(
                    kernel="det",
                    dtype=dt_name,
                    regime=label,
                    eps=eps,
                    raw_errs=raw_errs,
                    gx_errs=gx_errs,
                    gx_passed=max(gx_errs) < tol,
                    note=note,
                )
            )

        # 2. Pfaffian: regular, near-zero, exact corank-2, exact corank-4
        Q6 = _random_unitary(rng, 6, complex_=complex_)
        B1_raw = rmat(6, 6).astype(dtype)
        B1 = 0.5 * (B1_raw - B1_raw.T)
        J2 = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=dtype)
        pf_cases = [
            ("regular", 0.5, 1),
            ("near_zero", 1e-6, 1),
            ("near_zero", 1e-14, 1),
            ("exact_c2", 0.0, 1),
            ("exact_c4", 0.0, 2),
        ]
        for label, eps, n_zero in pf_cases:
            ts = [eps if k < n_zero else 0.9 + 0.25 * k for k in range(3)]
            T0 = np.zeros((6, 6), dtype=dtype)
            for k, tk in enumerate(ts):
                T0[2 * k : 2 * k + 2, 2 * k : 2 * k + 2] = tk * J2
            A0 = Q6 @ T0 @ Q6.T
            A0 = 0.5 * (A0 - A0.T)
            ref = _cauchy_oracle(lambda z: _laplace_pfaffian(A0 + z * B1), radius=0.3, n_roots=24)
            A0_j, B1_j = jnp.asarray(A0), jnp.asarray(B1)
            raw_errs = _rel_or_abs_errs(_RAW_PF_012(A0_j, B1_j), ref)
            gx_errs = _rel_or_abs_errs(_GX_PF_012(A0_j, B1_j), ref)
            note = "upstream fermix.pf fails" if max(raw_errs) > 1e-3 else ""
            rows.append(
                QualificationRow(
                    kernel="pf",
                    dtype=dt_name,
                    regime=label,
                    eps=eps,
                    raw_errs=raw_errs,
                    gx_errs=gx_errs,
                    gx_passed=max(gx_errs) < tol,
                    note=note,
                )
            )

        # 3. Canonical sparse 8x8 zero-pivot Pfaffian (benchmarks/pfaffian/README.md)
        A_sp_base = np.zeros((8, 8), dtype=dtype)
        A_sp_base[1, 4] = 1.0
        A_sp_base[3, 5] = 1.0
        A_sp_base[6, 7] = 1.0
        A_sp_base = A_sp_base - A_sp_base.T
        A_sp_dir = np.zeros((8, 8), dtype=dtype)
        A_sp_dir[0, 2] = 1.0 + (0.5j if complex_ else 0.0)
        A_sp_dir = A_sp_dir - A_sp_dir.T
        ref_sp = (0.0 + 0.0j, A_sp_dir[0, 2], 0.0 + 0.0j)
        A_sp_j, D_sp_j = jnp.asarray(A_sp_base), jnp.asarray(A_sp_dir)
        raw_sp = _rel_or_abs_errs(_RAW_PF_012(A_sp_j, D_sp_j), ref_sp)
        gx_sp = _rel_or_abs_errs(_GX_PF_012(A_sp_j, D_sp_j), ref_sp)
        rows.append(
            QualificationRow(
                kernel="pf_sparse8",
                dtype=dt_name,
                regime="exact_node",
                eps=0.0,
                raw_errs=raw_sp,
                gx_errs=gx_sp,
                gx_passed=max(gx_sp) < tol,
                note="KNOWN_UPSTREAM_FAIL" if max(raw_sp) > 0.5 else "",
            )
        )

        # 4. Fermion overlaps: slater_overlap, bipartite_thouless_overlap, thouless_overlap
        Q5 = _random_unitary(rng, 5, complex_=complex_)
        X_sl = Q5[:, :2]
        Y1_sl = rmat(5, 2).astype(dtype)
        for label, eps in (("regular", 0.5), ("near_zero", 1e-10), ("exact_zero", 0.0)):
            Y0_sl = np.stack(
                [
                    eps * Q5[:, 0] + np.sqrt(1.0 - eps * eps) * Q5[:, 2],
                    np.sqrt(0.7) * Q5[:, 1] + np.sqrt(0.3) * Q5[:, 3],
                ],
                axis=-1,
            ).astype(dtype)
            ref_sl = _exact_det_cofactor_oracle(X_sl.conj().T @ Y0_sl, X_sl.conj().T @ Y1_sl)
            X_j, Y0_j, Y1_j = jnp.asarray(X_sl), jnp.asarray(Y0_sl), jnp.asarray(Y1_sl)
            gx_sl = _rel_or_abs_errs(_GX_SLATER_012(X_j, Y0_j, Y1_j), ref_sl)
            rows.append(
                QualificationRow(
                    kernel="slater_ov",
                    dtype=dt_name,
                    regime=label,
                    eps=eps,
                    raw_errs=None,
                    gx_errs=gx_sl,
                    gx_passed=max(gx_sl) < tol,
                )
            )

        # Bipartite & full Thouless overlaps at exact zero and regular
        U3 = _random_unitary(rng, 3, complex_=complex_)
        V3 = _random_unitary(rng, 3, complex_=complex_)
        f_b = np.array([1.4, 0.9, 0.6], dtype=dtype) * (
            np.exp(1j * np.array([0.3, -0.4, 0.2])) if complex_ else 1.0
        )
        F_b = (U3 * f_b[None, :]) @ V3.T
        G1_b = rmat(3, 3).astype(dtype)
        det_Fb = np.linalg.det(np.eye(3) + F_b.conj().T @ F_b).real
        for label, eps in (("regular", 0.5), ("exact_zero", 0.0)):
            g_b = np.array([(eps - 1.0) / np.conj(f_b[0]), 0.5, 0.3], dtype=dtype)
            G0_b = (U3 * g_b[None, :]) @ V3.T

            def _holo_bip(z):
                Gz = G0_b + z * G1_b
                GHz = G0_b.conj().T + z * G1_b.conj().T
                return np.linalg.det(np.eye(3) + F_b.conj().T @ Gz) / np.sqrt(
                    det_Fb * np.linalg.det(np.eye(3) + GHz @ Gz)
                )

            ref_b = _cauchy_oracle(_holo_bip, radius=0.05, n_roots=32)
            gx_b = _rel_or_abs_errs(
                _GX_BIP_012(jnp.asarray(F_b), jnp.asarray(G0_b), jnp.asarray(G1_b)),
                ref_b,
            )
            rows.append(
                QualificationRow(
                    kernel="bip_th_ov",
                    dtype=dt_name,
                    regime=label,
                    eps=eps,
                    raw_errs=None,
                    gx_errs=gx_b,
                    gx_passed=max(gx_b) < tol,
                )
            )

        # Full Thouless overlap (n=4)
        U4t = _random_unitary(rng, 4, complex_=complex_)
        f_t = np.array([1.5, 0.8], dtype=dtype) * (np.exp(1j * np.array([0.25, -0.5])) if complex_ else 1.0)

        def _skew4(vals):
            S = np.zeros((4, 4), dtype=dtype)
            S[0, 1], S[1, 0] = vals[0], -vals[0]
            S[2, 3], S[3, 2] = vals[1], -vals[1]
            M = U4t @ S @ U4t.T
            return 0.5 * (M - M.T)

        F_t = _skew4(f_t)
        G1_t_raw = rmat(4, 4).astype(dtype)
        G1_t = 0.5 * (G1_t_raw - G1_t_raw.T)
        det_Ft = np.linalg.det(np.eye(4) + F_t.conj().T @ F_t).real
        eye4 = np.eye(4, dtype=np.complex128)
        for label, eps in (("regular", 0.5), ("exact_zero", 0.0)):
            g_t = np.array([(eps - 1.0) / np.conj(f_t[0]), 0.4], dtype=dtype)
            G0_t = _skew4(g_t)

            def _holo_th(z):
                Gz = G0_t + z * G1_t
                GHz = G0_t.conj().T + z * G1_t.conj().T
                rob = np.block([[Gz, -eye4], [eye4, -F_t.conj()]])
                return _laplace_pfaffian(rob) * ((det_Ft * np.linalg.det(np.eye(4) + GHz @ Gz)) ** (-0.25))

            ref_t = _cauchy_oracle(_holo_th, radius=0.05, n_roots=32)
            gx_t = _rel_or_abs_errs(
                _GX_TH_012(jnp.asarray(F_t), jnp.asarray(G0_t), jnp.asarray(G1_t)),
                ref_t,
            )
            rows.append(
                QualificationRow(
                    kernel="thouless_ov",
                    dtype=dt_name,
                    regime=label,
                    eps=eps,
                    raw_errs=None,
                    gx_errs=gx_t,
                    gx_passed=max(gx_t) < tol,
                )
            )

    return rows


def _fmt_triplet(errs: tuple[float, float, float] | None) -> str:
    if errs is None:
        return f"{'-':>26}"
    return "/".join(f"{e:8.1e}" for e in errs)


def print_table(rows: list[QualificationRow]) -> None:
    header = (
        f"{'kernel':11} {'dtype':10} {'regime':10} {'eps':>7} "
        f"{'raw_fermix (d0/d1/d2)':>26} {'gaussianx (d0/d1/d2)':>26}  {'status':6}  note"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        status = "PASS" if r.gx_passed else "FAIL"
        print(
            f"{r.kernel:11} {r.dtype:10} {r.regime:10} {r.eps:7.0e} "
            f"{_fmt_triplet(r.raw_errs):>26} {_fmt_triplet(r.gx_errs):>26}  {status:6}  {r.note}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Qualify raw fermix vs gaussianx singular-safe Pfaffian/det/overlap derivatives."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Assert all gaussianx checks pass (< tol) and known upstream fermix node failures are flagged.",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-10,
        help="Maximum relative/absolute derivative error tolerance for gaussianx kernels (default: 1e-10).",
    )
    args = parser.parse_args(argv)

    rows = run_qualification(tol=args.tol)
    print_table(rows)
    print("\nDocumented unsupported log-derivative regimes:")
    for item in UNSUPPORTED_DERIVATIVE_REGIMES:
        print(f"  - {item}")

    all_gx_ok = all(r.gx_passed for r in rows)
    sparse_fail_seen = any(
        r.kernel == "pf_sparse8" and r.raw_errs is not None and max(r.raw_errs) > 0.5
        for r in rows
    )
    det_r2_fail_seen = any(
        r.kernel == "det"
        and r.regime == "exact_r2"
        and r.raw_errs is not None
        and r.raw_errs[2] > 0.5
        for r in rows
    )

    if args.self_test:
        if not all_gx_ok:
            print("\nSELF-TEST FAILED: one or more gaussianx singular-safe checks exceeded tolerance.", file=sys.stderr)
            return 1
        if not (sparse_fail_seen and det_r2_fail_seen):
            print("\nSELF-TEST WARNING: expected upstream fermix exact-node failures were not observed.", file=sys.stderr)
            return 1
        print(
            f"\nSELF-TEST PASSED: {len(rows)}/{len(rows)} gaussianx checks < {args.tol:.1e} "
            "(upstream fermix exact-zero failures isolated and bypassed)."
        )
    return 0 if all_gx_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
