"""Acceptance sampling plans based on truncated life tests.

The setup follows Gupta & Groll (1961) and the many later papers that extend it to
other lifetime distributions:

* n items are put on test for a fixed time t = a * θ0, where θ0 is the specified
  quality (mean or median life) and a is the test termination ratio.
* The lot is accepted if at most c items fail before time t.
* The consumer wants confidence P* that a lot with true quality θ < θ0 is rejected,
  so n is the smallest integer with

      sum_{i=0}^{c} C(n, i) p^i (1 - p)^(n - i)  <=  1 - P*,     p = F(t; θ0).

Because θ is a scale parameter, p only depends on a / (θ/θ0). Every distribution is
therefore handled through its unit-scale CDF G:  F(t; θ) = G( (t/θ) * q ), where q is
the mean (or median) of the unit-scale distribution.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import optimize, stats

# name -> (scipy distribution, names of its shape parameters)
DISTRIBUTIONS = {
    "exponential": (stats.expon, ()),
    "weibull": (stats.weibull_min, ("shape",)),
    "rayleigh": (stats.rayleigh, ()),
    "gamma": (stats.gamma, ("shape",)),
    "lognormal": (stats.lognorm, ("sigma",)),
    "loglogistic": (stats.fisk, ("shape",)),
    "birnbaum-saunders": (stats.fatiguelife, ("shape",)),
    "generalized-exponential": (stats.exponweib, ("shape",)),   # exponweib(a=shape, c=1)
}

CLASSIC_RATIOS = (0.628, 0.942, 1.257, 1.571, 2.356, 3.141, 3.927, 4.712)
CLASSIC_CONFIDENCE = (0.75, 0.90, 0.95, 0.99)


def unit_distribution(dist: str = "exponential", shape: float | None = None):
    """Frozen unit-scale scipy distribution."""
    if dist not in DISTRIBUTIONS:
        raise ValueError(f"dist must be one of {sorted(DISTRIBUTIONS)}")
    family, shapes = DISTRIBUTIONS[dist]
    if shapes and shape is None:
        raise ValueError(f"the {dist} distribution needs a shape parameter")
    if dist == "generalized-exponential":
        return family(shape, 1.0)
    return family(shape) if shapes else family()


def failure_prob(a: float, ratio: float = 1.0, dist: str = "exponential", shape: float | None = None,
                 quality: str = "mean") -> float:
    """p = P(an item fails before t = a·θ0) when the true quality is θ = ratio·θ0."""
    g = unit_distribution(dist, shape)
    q = {"mean": g.mean, "median": g.median}[quality]()
    if not math.isfinite(q):
        raise ValueError(f"the {quality} of this {dist} distribution is not finite — use quality='median'")
    return float(g.cdf(a / ratio * q))


def prob_accept(n: int, c: int, p: float) -> float:
    return float(stats.binom.cdf(c, n, p))


def min_sample_size(c: int, a: float, confidence: float, dist: str = "exponential",
                    shape: float | None = None, quality: str = "mean", n_max: int = 100_000) -> int:
    """Smallest n with P(accept | θ = θ0) <= 1 - P*."""
    p = failure_prob(a, 1.0, dist, shape, quality)
    lo, hi = c + 1, n_max
    if prob_accept(hi, c, p) > 1 - confidence:
        raise ValueError("n_max too small for these inputs")
    while lo < hi:
        mid = (lo + hi) // 2
        if prob_accept(mid, c, p) <= 1 - confidence:
            hi = mid
        else:
            lo = mid + 1
    return lo


def life_test_table(dist: str = "exponential", shape: float | None = None, quality: str = "mean",
                    confidences=CLASSIC_CONFIDENCE, cs=range(0, 11), ratios=CLASSIC_RATIOS) -> dict:
    """{P*: {c: [n for each a]}} — the classic table layout."""
    return {P: {c: [min_sample_size(c, a, P, dist, shape, quality) for a in ratios] for c in cs}
            for P in confidences}


def format_table(table: dict, ratios=CLASSIC_RATIOS) -> str:
    head = "P*     c  | " + " ".join(f"{a:>6}" for a in ratios)
    lines = [head, "-" * len(head)]
    for P, rows in table.items():
        for c, ns in rows.items():
            lines.append(f"{P:<6} {c:>2} | " + " ".join(f"{n:>6}" for n in ns))
    return "\n".join(lines)


def oc_life(n: int, c: int, a: float, ratios, dist: str = "exponential", shape: float | None = None,
            quality: str = "mean") -> np.ndarray:
    """Pa as a function of the true-to-specified quality ratio θ/θ0."""
    return np.array([prob_accept(n, c, failure_prob(a, r, dist, shape, quality)) for r in ratios])


def min_ratio(n: int, c: int, a: float, producer_risk: float = 0.05, dist: str = "exponential",
              shape: float | None = None, quality: str = "mean") -> float:
    """Smallest θ/θ0 at which the lot is accepted with probability at least 1 - producer_risk."""
    f = lambda r: prob_accept(n, c, failure_prob(a, r, dist, shape, quality)) - (1 - producer_risk)  # noqa: E731
    hi = 2.0
    while f(hi) < 0:
        hi *= 2
        if hi > 1e7:
            raise ValueError("no finite ratio meets this producer's risk")
    return float(optimize.brentq(f, 1e-9, hi, xtol=1e-10))
