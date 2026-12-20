"""Cross-package matched-energy CSV comparator for the open transverse-field Ising chain.

Ingests independent Gibbs or Rényi-2 VMC CSV records (zero cross-package imports),
evaluates exact quadratic-fermion references from `gaussianx.models.ising` at **matched
energy density** (never comparing equal β against β_R), propagates sampling,
matched-energy, and interpolation uncertainties, decomposes deterministic ensemble
difference (S₂ Rényi vs Gibbs) from estimator/variational error, and writes a
publication-grade PDF summary figure.

Example usage
-------------
Verify end-to-end against the committed deterministic tables:

    python -B -m benchmarks.ising.compare --self-test

Compare an external VMC thermal CSV (e.g. from FeedforwardTNS#13) against exact references:

    python -B -m benchmarks.ising.compare --input vmc.csv --target renyi --output fig_ising.pdf
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx import plotting
from gaussianx.models import ising

HERE = Path(__file__).parent

_OBSERVABLES = ("mx", "zz", "renyi2")
_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "energy": ("energy", "energy_per_site", "e", "E_per_site"),
    "energy_se": ("energy_se", "energy_err", "e_se", "E_per_site_se"),
    "mx": ("mx", "m_x"),
    "mx_se": ("mx_se", "mx_err", "m_x_se"),
    "zz": ("zz", "c_zz", "C_zz", "czz"),
    "zz_se": ("zz_se", "zz_err", "c_zz_se", "C_zz_se"),
    "renyi2": ("renyi2", "s2", "S2", "s_2"),
    "renyi2_se": ("renyi2_se", "renyi2_err", "s2_se", "S2_se"),
}


def _resolve_column(frame, canonical: str, *, required: bool = False) -> str | None:
    """Find the first matching column name for `canonical` in `frame`."""
    for name in _COLUMN_ALIASES[canonical]:
        if name in frame.columns:
            return name
    if required:
        raise ValueError(
            f"Input CSV is missing required column {canonical!r} "
            f"(accepted aliases: {_COLUMN_ALIASES[canonical]})."
        )
    return None


def _extract_chain_params(
    frame, L: int | None, J: float | None, h: float | None
) -> tuple[int, float, float]:
    """Resolve constant chain parameters (L, J, h) from CSV columns or CLI defaults."""

    def resolve_one(col: str, override, default, cast):
        if col in frame.columns:
            vals = frame[col].dropna().unique()
            if len(vals) != 1:
                raise ValueError(
                    f"Input CSV must describe a single chain, but column {col!r} "
                    f"has multiple values: {vals.tolist()}."
                )
            val = cast(vals[0])
            if override is not None and not np.isclose(val, cast(override)):
                raise ValueError(
                    f"CLI --{col}={override} conflicts with CSV column value {val}."
                )
            return val
        return cast(default if override is None else override)

    return (
        resolve_one("L", L, 8, int),
        resolve_one("J", J, 1.0, float),
        resolve_one("h", h, 1.0, float),
    )


def _safe_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Elementwise `num / den` where `den > 0`, else `NaN` (no division warnings)."""
    num_a, den_a = np.broadcast_arrays(
        np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    )
    out = np.full(num_a.shape, np.nan, dtype=float)
    np.divide(num_a, den_a, out=out, where=den_a > 0.0)
    return out


def _deduplicate_monotone_curve(
    e_grid: np.ndarray, y_grid: np.ndarray, tol: float = 1e-13
) -> tuple[np.ndarray, np.ndarray]:
    """Sort by ascending energy and collapse duplicate plateau points (e.g. ground state)."""
    order = np.argsort(e_grid, kind="mergesort")
    e_s = np.asarray(e_grid, dtype=float)[order]
    y_s = np.asarray(y_grid, dtype=float)[order]
    keep = np.ones(e_s.size, dtype=bool)
    for i in range(1, e_s.size):
        if abs(e_s[i] - e_s[i - 1]) <= tol:
            keep[i] = False
    return e_s[keep], y_s[keep]


def _lagrange3(
    x: float, x0: float, y0: float, x1: float, y1: float, x2: float, y2: float
) -> float:
    """Three-point Lagrange quadratic interpolant evaluated at `x`."""
    l0 = ((x - x1) * (x - x2)) / ((x0 - x1) * (x0 - x2))
    l1 = ((x - x0) * (x - x2)) / ((x1 - x0) * (x1 - x2))
    l2 = ((x - x0) * (x - x1)) / ((x2 - x0) * (x2 - x1))
    return l0 * y0 + l1 * y1 + l2 * y2


def interpolate_curve_with_uncertainty(
    e_query: np.ndarray,
    e_se: np.ndarray,
    e_grid: np.ndarray,
    y_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Piecewise-linear interpolation in energy with matched-energy and bracket uncertainties.

    Parameters
    ----------
    e_query : np.ndarray
        Query energy densities $e_i$, shape ``(N,)``.
    e_se : np.ndarray
        Sampling standard errors $\\sigma_{e, i} \\ge 0$, shape ``(N,)``.
    e_grid, y_grid : np.ndarray
        Tabulated reference energies and observable values.

    Returns
    -------
    y_val : np.ndarray
        Linearly interpolated reference values at `e_query`.
    match_se : np.ndarray
        Abscissa-to-ordinate uncertainty propagated from `e_se`:
        $\\max(|y(e_+) - y(e)|, |y(e) - y(e_-)|)$ on $[e_{\\min}, e_{\\max}]$.
    interp_se : np.ndarray
        Local grid interpolation uncertainty estimated as the maximum discrepancy between
        the linear interpolant and adjacent 3-point Lagrange quadratics on the enclosing
        energy bracket (identically zero at grid nodes).
    """
    e_u, y_u = _deduplicate_monotone_curve(e_grid, y_grid)
    e_min, e_max = float(e_u[0]), float(e_u[-1])
    e_q = np.clip(np.asarray(e_query, dtype=float), e_min, e_max)
    se_q = np.maximum(np.asarray(e_se, dtype=float), 0.0)

    y_val = np.interp(e_q, e_u, y_u)
    e_lo = np.clip(np.asarray(e_query, dtype=float) - se_q, e_min, e_max)
    e_hi = np.clip(np.asarray(e_query, dtype=float) + se_q, e_min, e_max)
    y_lo = np.interp(e_lo, e_u, y_u)
    y_hi = np.interp(e_hi, e_u, y_u)
    match_se = np.where(
        se_q > 0.0, np.maximum(np.abs(y_hi - y_val), np.abs(y_val - y_lo)), 0.0
    )

    interp_se = np.zeros_like(y_val)
    n_grid = e_u.size
    if n_grid >= 3:
        idx = np.searchsorted(e_u, e_q, side="right") - 1
        idx = np.clip(idx, 0, n_grid - 2)
        for i, (xq, k) in enumerate(zip(e_q, idx, strict=True)):
            if abs(xq - e_u[k]) <= 1e-13 or abs(xq - e_u[k + 1]) <= 1e-13:
                continue
            errs = []
            if k >= 1:
                q_left = _lagrange3(
                    xq,
                    e_u[k - 1],
                    y_u[k - 1],
                    e_u[k],
                    y_u[k],
                    e_u[k + 1],
                    y_u[k + 1],
                )
                errs.append(abs(q_left - y_val[i]))
            if k + 2 < n_grid:
                q_right = _lagrange3(
                    xq,
                    e_u[k],
                    y_u[k],
                    e_u[k + 1],
                    y_u[k + 1],
                    e_u[k + 2],
                    y_u[k + 2],
                )
                errs.append(abs(q_right - y_val[i]))
            if errs:
                interp_se[i] = max(errs)
    return y_val, match_se, interp_se


def _dense_gibbs_curve(chain: ising.OpenIsingChain) -> dict[str, np.ndarray]:
    """Smooth exact Gibbs reference curve spanning β ∈ [0, ∞] for plotting."""
    beta = jnp.concatenate(
        (
            jnp.linspace(0.0, 2.0, 81),
            jnp.geomspace(2.05, 64.0, 120),
            jnp.array([jnp.inf]),
        )
    )
    out = ising.gibbs_observables(chain, beta)
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def _dense_renyi_curve(chain: ising.OpenIsingChain) -> dict[str, np.ndarray]:
    """Exact Rényi-2 reference curve spanning β_R ∈ [0, β_R*] for L <= 16."""
    beta_star = float(chain.renyi2_ground_threshold())
    beta_r = jnp.concatenate(
        (
            jnp.linspace(0.0, min(beta_star, 12.0), 241),
            jnp.array([beta_star, jnp.inf]),
        )
    )
    out = ising.renyi2_observables(chain, beta_r)
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def compare_records(
    frame,
    *,
    target: Literal["auto", "gibbs", "renyi"] = "auto",
    gibbs_ref=None,
    renyi_ref=None,
    L: int | None = None,
    J: float | None = None,
    h: float | None = None,
    flip_zz: bool = False,
):
    """Compare an input thermal CSV DataFrame against exact references at matched energy density.

    Parameters
    ----------
    frame : pandas.DataFrame
        Input thermal record containing at least ``energy``, ``mx``, and ``zz`` (with
        optional ``*_se`` error columns, ``renyi2``, ``beta`` / ``beta_r``, and ``L, J, h``).
    target : {"auto", "gibbs", "renyi"}, default="auto"
        Intended ensemble of `frame`. ``"auto"`` chooses ``"renyi"`` when ``beta_r`` is
        present (and ``beta`` is absent), otherwise ``"gibbs"``.
    gibbs_ref : pandas.DataFrame or None, default=None
        Optional tabulated Gibbs reference; when ``None``, exact $O(L^3)$
        `gaussianx.models.ising.gibbs_at_energy` is used with zero interpolation error.
    renyi_ref : pandas.DataFrame or None, default=None
        Optional tabulated Rényi-2 reference; when ``None`` and $L \\le 16$, computed
        directly from `gaussianx.models.ising.renyi2_observables`.
    L, J, h : int or float, optional
        Chain parameters if absent from `frame` (default ``L=8, J=1.0, h=1.0``).
    flip_zz : bool, default=False
        Flip sign of input ``zz`` (useful when ingesting $+J\\sum ZZ$ records).

    Returns
    -------
    result : pandas.DataFrame
        Row-by-row matched-energy comparison with uncertainty propagation and
        ensemble-vs-variational decomposition.
    meta : dict
        Resolved metadata (``chain``, ``target``, ``has_renyi_ref``, ``has_renyi2_col``).
    """
    import pandas as pd

    L_val, J_val, h_val = _extract_chain_params(frame, L, J, h)
    chain = ising.OpenIsingChain(L_val, J=J_val, h=h_val)

    e_col = _resolve_column(frame, "energy", required=True)
    mx_col = _resolve_column(frame, "mx", required=True)
    zz_col = _resolve_column(frame, "zz", required=True)
    e_se_col = _resolve_column(frame, "energy_se")
    mx_se_col = _resolve_column(frame, "mx_se")
    zz_se_col = _resolve_column(frame, "zz_se")
    r2_col = _resolve_column(frame, "renyi2")
    r2_se_col = _resolve_column(frame, "renyi2_se")

    if target == "auto":
        resolved_target: Literal["gibbs", "renyi"] = (
            "renyi" if ("beta_r" in frame.columns and "beta" not in frame.columns) else "gibbs"
        )
    else:
        resolved_target = target

    energy = frame[e_col].to_numpy(dtype=float)
    energy_se = (
        frame[e_se_col].to_numpy(dtype=float) if e_se_col else np.zeros_like(energy)
    )
    mx = frame[mx_col].to_numpy(dtype=float)
    mx_se = frame[mx_se_col].to_numpy(dtype=float) if mx_se_col else np.zeros_like(mx)
    zz = frame[zz_col].to_numpy(dtype=float) * (-1.0 if flip_zz else 1.0)
    zz_se = frame[zz_se_col].to_numpy(dtype=float) if zz_se_col else np.zeros_like(zz)
    has_r2 = r2_col is not None
    renyi2 = frame[r2_col].to_numpy(dtype=float) if has_r2 else None
    renyi2_se = (
        frame[r2_se_col].to_numpy(dtype=float)
        if (has_r2 and r2_se_col)
        else (np.zeros_like(energy) if has_r2 else None)
    )

    out: dict[str, np.ndarray] = {}
    if "beta" in frame.columns:
        out["beta"] = frame["beta"].to_numpy(dtype=float)
    if "beta_r" in frame.columns:
        out["beta_r"] = frame["beta_r"].to_numpy(dtype=float)

    out["energy"] = energy
    out["energy_se"] = energy_se
    out["mx"] = mx
    out["mx_se"] = mx_se
    out["zz"] = zz
    out["zz_se"] = zz_se
    if has_r2 and renyi2 is not None and renyi2_se is not None:
        out["renyi2"] = renyi2
        out["renyi2_se"] = renyi2_se

    # Hamiltonian identity check catches sign or normalization mismatches immediately.
    out["energy_identity_residual"] = energy - (
        -h_val * mx - J_val * (L_val - 1) / L_val * zz
    )

    with jax.enable_x64():
        e_gs = float(ising.gibbs_observables(chain, jnp.inf)["energy"])
        out["energy_clipped"] = (energy < e_gs - 1e-12) | (energy > 1e-12)

        # 1. Exact Gibbs reference at matched energy density.
        if gibbs_ref is None:
            e_arr = jnp.asarray(energy, dtype=jnp.float64)
            se_arr = jnp.asarray(np.maximum(energy_se, 0.0), dtype=jnp.float64)
            g_mid = ising.gibbs_at_energy(chain, e_arr, clip=True)
            g_lo = ising.gibbs_at_energy(chain, e_arr - se_arr, clip=True)
            g_hi = ising.gibbs_at_energy(chain, e_arr + se_arr, clip=True)
            out["beta_gibbs_matched"] = np.asarray(g_mid["beta"], dtype=float)
            for obs in _OBSERVABLES:
                mid = np.asarray(g_mid[obs], dtype=float)
                lo = np.asarray(g_lo[obs], dtype=float)
                hi = np.asarray(g_hi[obs], dtype=float)
                out[f"{obs}_gibbs"] = mid
                out[f"{obs}_gibbs_match_se"] = np.where(
                    energy_se > 0.0,
                    np.maximum(np.abs(hi - mid), np.abs(mid - lo)),
                    0.0,
                )
                out[f"{obs}_gibbs_interp_se"] = np.zeros_like(mid)
        else:
            e_tab = gibbs_ref["energy"].to_numpy(dtype=float)
            out["beta_gibbs_matched"] = np.asarray(
                ising.matched_gibbs_beta(chain, jnp.asarray(energy, dtype=jnp.float64)),
                dtype=float,
            )
            for obs in _OBSERVABLES:
                val, m_se, i_se = interpolate_curve_with_uncertainty(
                    energy, energy_se, e_tab, gibbs_ref[obs].to_numpy(dtype=float)
                )
                out[f"{obs}_gibbs"] = val
                out[f"{obs}_gibbs_match_se"] = m_se
                out[f"{obs}_gibbs_interp_se"] = i_se

        # Deviations and total propagated uncertainty relative to Gibbs.
        input_map = {"mx": (mx, mx_se), "zz": (zz, zz_se)}
        if has_r2 and renyi2 is not None and renyi2_se is not None:
            input_map["renyi2"] = (renyi2, renyi2_se)

        for obs, (val_in, se_in) in input_map.items():
            delta = val_in - out[f"{obs}_gibbs"]
            tot_se = np.sqrt(
                se_in**2
                + out[f"{obs}_gibbs_match_se"] ** 2
                + out[f"{obs}_gibbs_interp_se"] ** 2
            )
            out[f"delta_{obs}_gibbs"] = delta
            out[f"delta_{obs}_gibbs_se"] = tot_se
            out[f"pull_{obs}_gibbs"] = _safe_ratio(delta, tot_se)

        # 2. Exact Rényi-2 reference & decomposition: Δ_vs_Gibbs = Δ_ensemble + Δ_vs_Renyi.
        has_renyi_ref = renyi_ref is not None or L_val <= ising.MAX_RENYI2_L
        if has_renyi_ref:
            if renyi_ref is not None:
                r_tab = {
                    k: renyi_ref[k].to_numpy(dtype=float)
                    for k in ("energy", "mx", "zz", "renyi2")
                }
            else:
                r_tab = _dense_renyi_curve(chain)

            for obs in _OBSERVABLES:
                r_val, r_m_se, r_i_se = interpolate_curve_with_uncertainty(
                    energy, energy_se, r_tab["energy"], r_tab[obs]
                )
                out[f"{obs}_renyi"] = r_val
                out[f"{obs}_renyi_match_se"] = r_m_se
                out[f"{obs}_renyi_interp_se"] = r_i_se
                out[f"ensemble_shift_{obs}"] = r_val - out[f"{obs}_gibbs"]

            for obs, (val_in, se_in) in input_map.items():
                delta_r = val_in - out[f"{obs}_renyi"]
                tot_se_r = np.sqrt(
                    se_in**2
                    + out[f"{obs}_renyi_match_se"] ** 2
                    + out[f"{obs}_renyi_interp_se"] ** 2
                )
                out[f"delta_{obs}_renyi"] = delta_r
                out[f"delta_{obs}_renyi_se"] = tot_se_r
                out[f"pull_{obs}_renyi"] = _safe_ratio(delta_r, tot_se_r)
                denom = out[f"delta_{obs}_gibbs_se"]
                out[f"ensemble_snr_{obs}"] = _safe_ratio(
                    np.abs(out[f"ensemble_shift_{obs}"]), denom
                )

        # 3. Optional temperature-calibration energy check at stated β or β_R.
        if resolved_target == "gibbs" and "beta" in frame.columns:
            b_arr = jnp.asarray(frame["beta"].to_numpy(dtype=float), dtype=jnp.float64)
            e_ref_p = np.asarray(ising.gibbs_observables(chain, b_arr)["energy"], dtype=float)
            out["energy_at_param"] = e_ref_p
            out["delta_energy_at_param"] = energy - e_ref_p
        elif resolved_target == "renyi" and "beta_r" in frame.columns and L_val <= ising.MAX_RENYI2_L:
            br_arr = jnp.asarray(frame["beta_r"].to_numpy(dtype=float), dtype=jnp.float64)
            e_ref_p = np.asarray(ising.renyi2_observables(chain, br_arr)["energy"], dtype=float)
            out["energy_at_param"] = e_ref_p
            out["delta_energy_at_param"] = energy - e_ref_p

    meta = {
        "chain": chain,
        "target": resolved_target,
        "has_renyi_ref": has_renyi_ref,
        "has_renyi2_col": has_r2,
    }
    return pd.DataFrame(out), meta


@plotting.style()
def plot_comparison(
    table,
    meta: dict,
    path: Path,
    *,
    label: str = "Input",
) -> None:
    """Render a 2×2 publication PDF comparing observables and error decomposition at matched E/L."""
    from matplotlib.figure import Figure

    chain: ising.OpenIsingChain = meta["chain"]
    target: str = meta["target"]
    has_renyi_ref: bool = meta["has_renyi_ref"]
    has_r2: bool = meta["has_renyi2_col"]

    with jax.enable_x64():
        g_curve = _dense_gibbs_curve(chain)
        r_curve = _dense_renyi_curve(chain) if chain.L <= ising.MAX_RENYI2_L else None

    fig = Figure(figsize=(8.6, 5.8))
    axes = fig.subplots(2, 2)
    ax_mx, ax_zz, ax_dec, ax_s2 = axes.flat

    e_in = table["energy"].to_numpy(dtype=float)
    e_se = table["energy_se"].to_numpy(dtype=float)
    has_err = bool(np.any(e_se > 0) or np.any(table["mx_se"].to_numpy(dtype=float) > 0))

    # Panels (a) and (b): m_x and C_zz versus matched energy density E/L.
    for ax, obs, ylabel, title in (
        (ax_mx, "mx", r"$m_x = \langle X\rangle_{\mathrm{site}}$", "(a) Transverse magnetization"),
        (ax_zz, "zz", r"$C_{zz} = \langle Z_i Z_{i+1}\rangle_{\mathrm{bond}}$", "(b) Bond correlation"),
    ):
        ax.plot(g_curve["energy"], g_curve[obs], color=plotting.INK, label="Exact Gibbs")
        if r_curve is not None:
            ax.plot(
                r_curve["energy"],
                r_curve[obs],
                "--",
                color=plotting.RUST,
                label=r"Exact Rényi-2 ($S_2$)",
            )
        y_in = table[obs].to_numpy(dtype=float)
        y_se = table[f"{obs}_se"].to_numpy(dtype=float)
        if has_err:
            ax.errorbar(
                e_in,
                y_in,
                xerr=e_se,
                yerr=y_se,
                fmt="o",
                color=plotting.BLUE,
                ms=3.2,
                capsize=1.8,
                lw=0.8,
                label=label,
            )
        else:
            ax.plot(e_in, y_in, "o", color=plotting.BLUE, ms=2.8, mfc="none", label=label)
        ax.set(xlabel=r"Energy per site $E/L$", ylabel=ylabel, title=title)
        ax.legend(loc="best")

    # Panel (c): Matched-energy error decomposition (ensemble shift vs estimator/variational error).
    ax_dec.axhline(0.0, color=plotting.GRAY, lw=0.6)
    if r_curve is not None:
        with jax.enable_x64():
            g_at_r = ising.gibbs_at_energy(
                chain, jnp.asarray(r_curve["energy"], dtype=jnp.float64)
            )
        shift_mx = r_curve["mx"] - np.asarray(g_at_r["mx"], dtype=float)
        shift_zz = r_curve["zz"] - np.asarray(g_at_r["zz"], dtype=float)
        ax_dec.plot(
            r_curve["energy"],
            shift_mx,
            "--",
            color=plotting.RUST,
            label=r"Rényi − Gibbs ($m_x$)",
        )
        ax_dec.plot(
            r_curve["energy"],
            shift_zz,
            ":",
            color=plotting.TEAL,
            lw=1.35,
            label=r"Rényi − Gibbs ($C_{zz}$)",
        )

    ax_dec.errorbar(
        e_in,
        table["delta_mx_gibbs"].to_numpy(dtype=float),
        yerr=table["delta_mx_gibbs_se"].to_numpy(dtype=float) if has_err else None,
        fmt="o",
        color=plotting.RUST,
        ms=3.0,
        capsize=1.5,
        lw=0.8,
        label=r"$\hat{m}_x - m_x^{\mathrm{Gibbs}}$",
    )
    ax_dec.errorbar(
        e_in,
        table["delta_zz_gibbs"].to_numpy(dtype=float),
        yerr=table["delta_zz_gibbs_se"].to_numpy(dtype=float) if has_err else None,
        fmt="s",
        color=plotting.TEAL,
        ms=2.8,
        capsize=1.5,
        lw=0.8,
        label=r"$\hat{C}_{zz} - C_{zz}^{\mathrm{Gibbs}}$",
    )
    if target == "renyi" and has_renyi_ref:
        ax_dec.errorbar(
            e_in,
            table["delta_mx_renyi"].to_numpy(dtype=float),
            yerr=table["delta_mx_renyi_se"].to_numpy(dtype=float) if has_err else None,
            fmt="^",
            color=plotting.BLUE,
            mfc="none",
            ms=3.2,
            capsize=1.5,
            lw=0.8,
            label=r"$\hat{m}_x - m_x^{\mathrm{R\acute{e}nyi}}$",
        )
    ax_dec.set(
        xlabel=r"Energy per site $E/L$",
        ylabel=r"Difference at matched $E/L$",
        title="(c) Ensemble shift vs. estimator error",
    )
    ax_dec.legend(loc="upper right", ncol=2, fontsize=6.8, columnspacing=1.0, handlelength=1.4)

    # Panel (d): Rényi-2 entropy per site S₂/L versus matched energy density E/L.
    ax_s2.plot(
        g_curve["energy"],
        g_curve["renyi2"],
        color=plotting.INK,
        label=r"Gibbs $S_2/L$",
    )
    if r_curve is not None:
        with jax.enable_x64():
            g_s2_at_r = np.asarray(
                ising.gibbs_at_energy(
                    chain, jnp.asarray(r_curve["energy"], dtype=jnp.float64)
                )["renyi2"],
                dtype=float,
            )
        ax_s2.plot(
            r_curve["energy"],
            r_curve["renyi2"],
            "--",
            color=plotting.RUST,
            label=r"Rényi-2 $S_2/L$ ($\geq$ Gibbs)",
        )
        ax_s2.fill_between(
            r_curve["energy"],
            g_s2_at_r,
            r_curve["renyi2"],
            color=plotting.RUST,
            alpha=0.12,
        )
    if has_r2:
        y_s2 = table["renyi2"].to_numpy(dtype=float)
        y_s2_se = table["renyi2_se"].to_numpy(dtype=float)
        if has_err or np.any(y_s2_se > 0):
            ax_s2.errorbar(
                e_in,
                y_s2,
                xerr=e_se,
                yerr=y_s2_se,
                fmt="o",
                color=plotting.BLUE,
                ms=3.2,
                capsize=1.8,
                lw=0.8,
                label=label,
            )
        else:
            ax_s2.plot(e_in, y_s2, "o", color=plotting.BLUE, ms=2.8, mfc="none", label=label)
    ax_s2.set(
        xlabel=r"Energy per site $E/L$",
        ylabel=r"Rényi-2 entropy $S_2/L$ (nats)",
        title=r"(d) Purity entropy at matched $E/L$",
    )
    ax_s2.legend(loc="best")

    fig.suptitle(
        rf"Open Ising chain matched-energy benchmark ($L={chain.L},\; J={float(chain.J):g},\; h={float(chain.h):g}$)"
    )
    plotting.savefig(fig, path)


def _print_summary(title: str, table, meta: dict) -> None:
    """Print concise matched-energy comparison diagnostics."""
    print(f"=== {title} (L={meta['chain'].L}, target={meta['target']}, rows={len(table)}) ===")
    id_res = float(np.abs(table["energy_identity_residual"]).max())
    print(f"  max |E/L - (-h m_x - J(L-1)/L C_zz)| : {id_res:.3e}")
    if id_res > 1e-2:
        print("  WARNING: large energy-identity residual; check C_zz sign (--flip-zz) or normalization.")
    for obs in ("mx", "zz", "renyi2"):
        col = f"delta_{obs}_gibbs"
        if col not in table.columns:
            continue
        max_g = float(np.abs(table[col]).max())
        msg = f"  {obs:6s} | max |Δ vs Gibbs| = {max_g:.4e}"
        if f"ensemble_shift_{obs}" in table.columns:
            max_ens = float(np.abs(table[f"ensemble_shift_{obs}"]).max())
            max_r = float(np.abs(table[f"delta_{obs}_renyi"]).max())
            msg += f" | max |ensemble shift| = {max_ens:.4e} | max |Δ vs Rényi| = {max_r:.4e}"
        print(msg)


def run_self_test(output: Path | None = None) -> None:
    """End-to-end self-test against committed `gibbs.csv` and `renyi.csv` plus synthetic noisy VMC data."""
    import pandas as pd

    gibbs_df = pd.read_csv(HERE / "gibbs.csv")
    renyi_df = pd.read_csv(HERE / "renyi.csv")

    # 1. Gibbs CSV self-check against exact O(L^3) Gibbs matched-energy reference.
    res_g, meta_g = compare_records(gibbs_df, target="gibbs", renyi_ref=renyi_df)
    _print_summary("Self-test 1: gibbs.csv vs exact Gibbs", res_g, meta_g)
    assert float(np.abs(res_g["energy_identity_residual"]).max()) < 1e-10
    for obs in ("mx", "zz", "renyi2"):
        err = float(np.abs(res_g[f"delta_{obs}_gibbs"]).max())
        assert err < 1e-10, f"gibbs.csv round-trip failed for {obs}: {err}"

    # 2. Rényi CSV self-check: exact ensemble shifts and zero residual error vs Rényi.
    res_r, meta_r = compare_records(renyi_df, target="renyi", renyi_ref=renyi_df)
    _print_summary("Self-test 2: renyi.csv decomposition", res_r, meta_r)
    assert float(np.abs(res_r["energy_identity_residual"]).max()) < 1e-10
    # Verify exact additive identity Δ_vs_Gibbs == Δ_ensemble + Δ_vs_Renyi.
    for obs in ("mx", "zz", "renyi2"):
        decomp_err = float(
            np.abs(
                res_r[f"delta_{obs}_gibbs"]
                - (res_r[f"ensemble_shift_{obs}"] + res_r[f"delta_{obs}_renyi"])
            ).max()
        )
        assert decomp_err < 1e-14
        res_err = float(np.abs(res_r[f"delta_{obs}_renyi"]).max())
        assert res_err < 1e-10, f"renyi.csv residual failed for {obs}: {res_err}"

    min_shift_mx = float(res_r["ensemble_shift_mx"].min())
    max_shift_zz = float(res_r["ensemble_shift_zz"].max())
    max_shift_s2 = float(res_r["ensemble_shift_renyi2"].max())
    min_shift_s2 = float(res_r["ensemble_shift_renyi2"].min())
    assert abs(min_shift_mx - (-0.020575)) < 1e-4, f"unexpected min Δmx: {min_shift_mx}"
    assert abs(max_shift_zz - 0.023514) < 1e-4, f"unexpected max Δzz: {max_shift_zz}"
    assert abs(max_shift_s2 - 0.04400) < 2e-4, f"unexpected max Δs2: {max_shift_s2}"
    assert min_shift_s2 >= -1e-10, f"Rényi S2 fell below Gibbs S2: {min_shift_s2}"

    # 3. Synthetic off-grid noisy Rényi-like VMC record testing uncertainty propagation & PDF render.
    rng = np.random.default_rng(2026)
    chain = ising.OpenIsingChain(8, J=1.0, h=1.0)
    beta_r_offgrid = jnp.array([0.35, 0.75, 1.15, 1.65, 2.15, 3.05, 4.55])
    with jax.enable_x64():
        exact_off = ising.renyi2_observables(chain, beta_r_offgrid)
    se_mx = np.full(beta_r_offgrid.size, 2.5e-3)
    se_zz = np.full(beta_r_offgrid.size, 2.8e-3)
    se_s2 = np.full(beta_r_offgrid.size, 3.0e-3)
    mx_noisy = np.asarray(exact_off["mx"], dtype=float) + rng.normal(0.0, se_mx)
    zz_noisy = np.asarray(exact_off["zz"], dtype=float) + rng.normal(0.0, se_zz)
    s2_noisy = np.asarray(exact_off["renyi2"], dtype=float) + rng.normal(0.0, se_s2)
    e_noisy = -1.0 * mx_noisy - (7.0 / 8.0) * zz_noisy
    se_e = np.hypot(se_mx, (7.0 / 8.0) * se_zz)
    synth_df = pd.DataFrame(
        {
            "beta_r": np.asarray(beta_r_offgrid, dtype=float),
            "energy": e_noisy,
            "energy_se": se_e,
            "mx": mx_noisy,
            "mx_se": se_mx,
            "zz": zz_noisy,
            "zz_se": se_zz,
            "renyi2": s2_noisy,
            "renyi2_se": se_s2,
            "L": 8,
            "J": 1.0,
            "h": 1.0,
        }
    )
    res_s, meta_s = compare_records(synth_df, target="renyi", renyi_ref=renyi_df)
    _print_summary("Self-test 3: synthetic off-grid noisy Rényi VMC", res_s, meta_s)
    assert bool(np.all(res_s["mx_gibbs_match_se"] > 0.0))
    assert bool(np.any(res_s["mx_renyi_interp_se"] > 0.0))
    assert bool(np.all(np.isfinite(res_s["pull_mx_renyi"])))
    print(
        f"  max interp SE (mx): {float(res_s['mx_renyi_interp_se'].max()):.3e} | "
        f"max match SE (mx): {float(res_s['mx_gibbs_match_se'].max()):.3e} | "
        f"max ensemble SNR (mx): {float(res_s['ensemble_snr_mx'].max()):.2f}"
    )

    if output is not None:
        plot_comparison(res_s, meta_s, output, label="Synthetic Rényi VMC (self-test)")
        assert output.exists() and output.stat().st_size > 4096
        print(f"  wrote self-test PDF: {output} ({output.stat().st_size} bytes)")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "ising_compare_selftest.pdf"
            plot_comparison(
                res_s, meta_s, pdf_path, label="Synthetic Rényi VMC (self-test)"
            )
            raw = pdf_path.read_bytes()
            assert raw.startswith(b"%PDF-") and len(raw) > 4096
            print(f"  verified publication PDF render ({len(raw)} bytes, clean %PDF header)")
    print("Self-test PASSED.")


def main(
    input: Path | None = None,
    *,
    output: Path | None = None,
    out_csv: Path | None = None,
    target: Literal["auto", "gibbs", "renyi"] = "auto",
    gibbs_ref: Path | None = None,
    renyi_ref: Path | None = None,
    L: int | None = None,
    J: float | None = None,
    h: float | None = None,
    flip_zz: bool = False,
    label: str = "VMC",
    self_test: bool = False,
) -> None:
    """Compare external open-Ising CSV records against exact references at matched energy density."""
    if self_test:
        run_self_test(output=output)
        return
    if input is None:
        raise ValueError("Specify --input <path/to/records.csv> or pass --self-test.")

    import pandas as pd

    frame = pd.read_csv(input)
    g_ref = pd.read_csv(gibbs_ref) if gibbs_ref is not None else None
    r_ref = pd.read_csv(renyi_ref) if renyi_ref is not None else None
    table, meta = compare_records(
        frame,
        target=target,
        gibbs_ref=g_ref,
        renyi_ref=r_ref,
        L=L,
        J=J,
        h=h,
        flip_zz=flip_zz,
    )
    _print_summary(str(input), table, meta)
    if out_csv is not None:
        table.to_csv(out_csv, index=False, lineterminator="\n", float_format="%.12g")
        print(f"  wrote comparison CSV: {out_csv}")
    if output is not None:
        plot_comparison(table, meta, output, label=label)
        print(f"  wrote comparison PDF: {output}")


if __name__ == "__main__":
    import tyro

    with jax.enable_x64():
        tyro.cli(main)
