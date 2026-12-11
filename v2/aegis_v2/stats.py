"""Seed-level statistics. The unit of replication is the training seed."""
from __future__ import annotations
import numpy as np


def boot_ci(x, n_boot=10_000, seed=0):
    """Mean and percentile-bootstrap 95% interval over seeds."""
    x = np.asarray(x, dtype=float); x = x[~np.isnan(x)]
    if len(x) == 0: return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(1)
    return {"mean": float(x.mean()), "lo": float(np.percentile(means, 2.5)), "hi": float(np.percentile(means, 97.5)), "n": int(len(x))}


def signflip_p(a, b, n_perm=200_000, seed=0):
    """Two-sided paired sign-flip randomisation test on per-seed differences (Monte-Carlo, add-one corrected)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[~np.isnan(d)]
    if len(d) == 0 or np.allclose(d, 0): return 1.0
    obs, rng, hits, done, chunk = abs(d.mean()), np.random.default_rng(seed), 0, 0, 20_000
    while done < n_perm:
        k = min(chunk, n_perm - done)
        s = rng.choice([-1.0, 1.0], size=(k, len(d)))
        hits += int(np.sum(np.abs((s * d).mean(1)) >= obs - 1e-12)); done += k
    return float((hits + 1) / (n_perm + 1))


def reduction_ci(ref, new, n_boot=10_000, seed=0):
    """Relative reduction 1 - mean(new)/mean(ref) with a seed-level bootstrap interval (percent)."""
    ref, new = np.asarray(ref, float), np.asarray(new, float)
    if ref.mean() < 1e-9:                      # reduction is undefined against a zero baseline
        return {"pct": float("nan"), "lo": float("nan"), "hi": float("nan")}
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(ref), size=(n_boot, len(ref)))
    r = 100 * (1 - new[idx].mean(1) / np.maximum(ref[idx].mean(1), 1e-12))
    return {"pct": float(100 * (1 - new.mean() / max(ref.mean(), 1e-12))), "lo": float(np.percentile(r, 2.5)), "hi": float(np.percentile(r, 97.5))}


def holm(pvals):
    p = np.asarray(pvals, float); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj.tolist()


def fmt_p(p): return "<0.001" if p < 0.001 else f"{p:.3f}"
