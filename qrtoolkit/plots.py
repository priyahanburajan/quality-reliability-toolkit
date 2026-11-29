"""Optional plotting helpers (need matplotlib)."""
from __future__ import annotations

import numpy as np

from qrtoolkit import lifetests, sampling


def _plt():
    import matplotlib.pyplot as plt  # imported lazily so the package works without matplotlib
    return plt


def plot_oc(plans, p_max: float = 0.15, model: str = "binomial", ax=None):
    """OC curves for one or more single sampling plans given as (n, c) pairs."""
    plt = _plt()
    ax = ax or plt.subplots(figsize=(7, 4.5))[1]
    for n, c in plans:
        p, pa = sampling.oc_curve(n, c, p_max, model=model)
        ax.plot(p, pa, label=f"n={n}, c={c}")
    ax.set(xlabel="Lot fraction defective p", ylabel="Probability of acceptance Pa",
           title="Operating characteristic curves", ylim=(0, 1.02))
    ax.grid(alpha=0.3)
    ax.legend()
    return ax


def plot_life_oc(n: int, c: int, a: float, dist: str = "exponential", shape=None, quality="mean",
                 max_ratio: float = 12, ax=None):
    """OC curve of a truncated life-test plan against θ/θ0."""
    plt = _plt()
    ax = ax or plt.subplots(figsize=(7, 4.5))[1]
    r = np.linspace(0.2, max_ratio, 300)
    ax.plot(r, lifetests.oc_life(n, c, a, r, dist, shape, quality))
    ax.set(xlabel="θ / θ0", ylabel="Probability of acceptance",
           title=f"Life-test plan n={n}, c={c}, a={a} ({dist})", ylim=(0, 1.02))
    ax.grid(alpha=0.3)
    return ax
