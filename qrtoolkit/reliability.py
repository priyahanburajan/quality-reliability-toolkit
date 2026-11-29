"""Reliability basics: R(t), hazard rate, MTTF, and system reliability."""
from __future__ import annotations

import math
from functools import reduce

import numpy as np
from scipy import stats

from qrtoolkit.lifetests import unit_distribution


def lifetime(dist: str = "exponential", scale: float = 1.0, shape: float | None = None):
    """Frozen scipy lifetime distribution with the given scale (e.g. θ or Weibull η)."""
    g = unit_distribution(dist, shape)
    return g.dist(*g.args, **{**g.kwds, "scale": scale})


def reliability(t, dist: str = "exponential", scale: float = 1.0, shape: float | None = None):
    """R(t) = P(T > t)."""
    return lifetime(dist, scale, shape).sf(t)


def hazard(t, dist: str = "exponential", scale: float = 1.0, shape: float | None = None):
    """h(t) = f(t) / R(t)."""
    d = lifetime(dist, scale, shape)
    return d.pdf(t) / d.sf(t)


def mttf(dist: str = "exponential", scale: float = 1.0, shape: float | None = None) -> float:
    return float(lifetime(dist, scale, shape).mean())


def series(reliabilities) -> float:
    """All components must work: R = Π R_i."""
    return float(reduce(lambda x, y: x * y, reliabilities, 1.0))


def parallel(reliabilities) -> float:
    """At least one component must work: R = 1 - Π (1 - R_i)."""
    return 1.0 - float(np.prod([1 - r for r in reliabilities]))


def k_out_of_n(k: int, n: int, r: float) -> float:
    """At least k of n identical, independent components must work."""
    return float(sum(math.comb(n, i) * r**i * (1 - r) ** (n - i) for i in range(k, n + 1)))


def k_out_of_n_general(k: int, reliabilities) -> float:
    """At least k of n non-identical, independent components (Poisson-binomial)."""
    dist = np.array([1.0])                      # dist[j] = P(exactly j working so far)
    for r in reliabilities:
        dist = np.convolve(dist, [1 - r, r])
    return float(dist[k:].sum())
