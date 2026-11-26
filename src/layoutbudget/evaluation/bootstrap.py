"""Paired domain-stratified bootstrap of the macro nDCG difference."""

import numpy as np


def paired_bootstrap(a, b, domains, seed=42, resamples=5000):
    a, b, domains = np.asarray(a, float), np.asarray(b, float), np.asarray(domains)
    if a.ndim != 1 or a.shape != b.shape or a.shape != domains.shape or not len(a):
        raise ValueError("unpaired observations")
    delta = a - b
    if not np.isfinite(delta).all() or resamples < 1:
        raise ValueError("invalid bootstrap inputs")
    rng = np.random.default_rng(seed)
    draws = np.zeros(resamples)
    means = []
    for domain in np.unique(domains):
        values = delta[domains == domain]
        # Sampling the paired differences uses the same index for both systems.
        draws += values[rng.integers(len(values), size=(resamples, len(values)))].mean(axis=1)
        means.append(values.mean())
    draws /= len(means)
    effect = float(np.mean(means))
    lo, hi = np.quantile(draws, [0.025, 0.975])
    # Null-centered one-sided test H0: mean difference <= 0.
    p = (1 + np.count_nonzero(draws - effect >= effect)) / (resamples + 1)
    return {
        "delta": effect,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_one_sided": float(p),
        "resamples": resamples,
        "seed": seed,
    }
