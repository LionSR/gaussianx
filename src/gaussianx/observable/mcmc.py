"""NumPy diagnostics for individual draws or block summaries of Markov chains."""

import numpy as np


def split_rhat(mean: np.ndarray, variance: np.ndarray, half: int) -> np.ndarray:
    r"""Classical split $\widehat R$ from per-half means and sample variances.

    Pool independent chains along the first axis before applying this
    function. A constant common value has diagnostic 1, whereas distinct
    constant chains cannot establish equilibration.
    """
    mean = np.asarray(mean, dtype=np.float64)
    variance = np.asarray(variance, dtype=np.float64)
    if (half < 2 or mean.shape != variance.shape or mean.ndim != 3
            or not len(mean) or mean.shape[1] != 2):
        raise ValueError("Expected per-chain, per-half moments with at least two draws per half.")
    within = variance.mean(axis=(0, 1))
    # Subtract a common origin before averaging. This matters when all
    # chains have the same energy up to a few floating-point spacings.
    between = (mean - mean[0, 0]).var(axis=(0, 1), ddof=1)
    ratio = np.divide(between, within, out=np.zeros_like(between), where=within > 0)
    ok = np.isfinite(mean) & np.isfinite(variance) & (variance >= 0)
    result = np.where(within > 0, np.sqrt(1 - 1 / half + ratio),
                      np.where(np.ptp(mean, axis=(0, 1)) == 0, 1, np.inf))
    return np.where(ok.all(axis=(0, 1)), result, np.inf)


def diagnostics(values) -> dict[str, float]:
    r"""Estimate the mean, Monte Carlo error and mixing of scalar chains.

    Parameters
    ----------
    values : array_like
        Finite real samples of shape (chains, draws), with at least one
        chain and four draws per chain, after warmup.

    Returns
    -------
    dict[str, float]
        Pooled mean, its standard error (mcse), effective sample size (ess),
        classical split Rhat (rhat) and integrated autocorrelation time (tau).
        For odd lengths the middle draw is omitted only when splitting.
        Tau is floored at one, so ESS never exceeds the sample count.
        A constant chain or zero pooled within-split variance gives zero
        ESS and infinite mcse, rhat and tau to flag unreliable inference.
    """
    x = np.asarray(values)
    if x.ndim != 2 or not x.shape[0] or x.shape[1] < 4:
        raise ValueError(
            "expected (chains, draws) with at least one chain and four draws"
        )
    if np.iscomplexobj(x) or not np.isfinite(x).all():
        raise ValueError("expected finite real samples")
    x = x.astype(float, copy=False)
    mean = float(x.mean())
    n = x.shape[1] // 2
    split = np.concatenate((x[:, :n], x[:, -n:]))
    if np.any(np.ptp(x, axis=1) == 0) or not np.any(np.ptp(split, axis=1)):
        return dict(mean=mean, mcse=np.inf, ess=0.0, rhat=np.inf, tau=np.inf)

    means = split.mean(axis=1, keepdims=True)
    centered = split - means
    variances = np.sum(centered**2, axis=1) / (n - 1)
    within = variances.mean()
    # The frozen-chain checks above also reject a constant observable.
    paired = (2, len(x), 1)
    rhat = float(split_rhat(means.reshape(paired).swapaxes(0, 1),
                           variances.reshape(paired).swapaxes(0, 1), n)[0])
    variance = within * rhat**2

    # Zero padding prevents wraparound. Pool power before the inverse FFT.
    power = np.abs(np.fft.rfft(centered, n=2 * n)) ** 2
    acov = np.fft.irfft(power.mean(axis=0))[:n] / n
    rho = 1 - (within - acov) / variance
    rho[0] = 1.0
    # Geyer's initial monotone sequence: truncate at the first nonpositive pair.
    pairs = rho[: 2 * (n // 2)].reshape(-1, 2).sum(axis=1)
    positive = np.maximum(np.minimum.accumulate(pairs), 0)
    tau = max(1.0, float(2 * positive.sum() - 1))
    ess = x.size / tau
    mcse = float(x.std(ddof=1) / np.sqrt(ess))
    return dict(mean=mean, mcse=mcse, ess=ess, rhat=rhat, tau=tau)


def importance_statistics(values, log_weights) -> dict[str, float]:
    r"""Self-normalized mean, delta-method error and Kish ESS for IID proposals.

    This is not a Markov-chain error estimate. Zero weights are represented
    by negative infinity. A small ESS warns of poor proposal overlap.
    """
    x, lw = np.asarray(values, float), np.asarray(log_weights, float)
    if x.ndim != 1 or x.shape != lw.shape or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("expected matching sample vectors of length at least two")
    if not np.isfinite(lw.max()):
        raise ValueError("expected finite log weights or -inf, with some finite mass")
    w = np.exp(lw - lw.max())
    w /= w.sum()
    mu = np.sum(w * x)
    se = np.sqrt(len(x) / (len(x) - 1) * np.sum((w * (x - mu)) ** 2))
    return dict(mean=float(mu), mcse=float(se), ess=float(1 / np.sum(w**2)))
