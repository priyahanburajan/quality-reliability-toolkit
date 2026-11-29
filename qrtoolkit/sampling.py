"""Attribute acceptance sampling: OC curves, AOQ, AOQL, ATI, ASN and plan design.

Notation
--------
N  lot size              n  sample size           c  acceptance number
p  lot fraction defective      Pa  probability of accepting the lot

Single sampling: take n items and accept if the number of defectives d <= c.
Double sampling (n1, c1, n2, c2): accept if d1 <= c1, reject if d1 > c2.
Otherwise take n2 more items and accept if d1 + d2 <= c2.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats

MODELS = ("binomial", "poisson", "hypergeometric")


def _pmf(k, n, p, model, N):
    if model == "binomial":
        return stats.binom.pmf(k, n, p)
    if model == "poisson":
        return stats.poisson.pmf(k, n * p)
    if model == "hypergeometric":
        _need_lot(N)
        return stats.hypergeom.pmf(k, N, int(round(p * N)), n)
    raise ValueError(f"model must be one of {MODELS}")


def _cdf(k, n, p, model, N):
    if k < 0:
        return 0.0
    if model == "binomial":
        return stats.binom.cdf(k, n, p)
    if model == "poisson":
        return stats.poisson.cdf(k, n * p)
    if model == "hypergeometric":
        _need_lot(N)
        return stats.hypergeom.cdf(k, N, int(round(p * N)), n)
    raise ValueError(f"model must be one of {MODELS}")


def _need_lot(N):
    if N is None:
        raise ValueError("the hypergeometric model needs the lot size N")


# --------------------------------------------------------------------------- single sampling
def prob_accept(n: int, c: int, p, model: str = "binomial", N: int | None = None):
    """Pa = P(d <= c) for a single sampling plan (works on scalars or arrays of p)."""
    if np.ndim(p) == 0:
        return float(_cdf(c, n, float(p), model, N))
    return np.array([_cdf(c, n, float(x), model, N) for x in p])


def oc_curve(n: int, c: int, p_max: float = 0.2, points: int = 201, model: str = "binomial", N=None):
    """Return (p, Pa) arrays for plotting the operating-characteristic curve."""
    p = np.linspace(0.0, p_max, points)
    return p, prob_accept(n, c, p, model, N)


def aoq(n: int, c: int, p, N: int, model: str = "binomial"):
    """Average outgoing quality with rectifying inspection: AOQ = Pa * p * (N - n) / N."""
    return prob_accept(n, c, p, model, N) * np.asarray(p) * (N - n) / N


def aoql(n: int, c: int, N: int, model: str = "binomial") -> tuple[float, float]:
    """Average outgoing quality limit: max over p of AOQ. Returns (AOQL, p at the maximum)."""
    grid = np.linspace(1e-6, min(1.0, 10 * (c + 1) / n), 400)
    values = aoq(n, c, grid, N, model)
    i = int(np.argmax(values))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    res = optimize.minimize_scalar(lambda x: -float(aoq(n, c, x, N, model)), bounds=(lo, hi), method="bounded",
                                   options={"xatol": 1e-10})
    return float(-res.fun), float(res.x)


def ati(n: int, c: int, p, N: int, model: str = "binomial"):
    """Average total inspection per lot: ATI = n + (1 - Pa)(N - n)."""
    return n + (1 - prob_accept(n, c, p, model, N)) * (N - n)


# --------------------------------------------------------------------------- plan design
@dataclass(frozen=True)
class SamplingPlan:
    n: int
    c: int
    producer_risk: float   # P(reject | p = AQL)
    consumer_risk: float   # P(accept | p = LTPD)

    def __str__(self):
        return (f"n = {self.n}, c = {self.c}  (producer's risk {self.producer_risk:.4f}, "
                f"consumer's risk {self.consumer_risk:.4f})")


def design_single_plan(aql: float, alpha: float, ltpd: float, beta: float,
                       model: str = "binomial", n_max: int = 100_000) -> SamplingPlan:
    """Smallest-n single sampling plan with P(reject|AQL) <= alpha and P(accept|LTPD) <= beta.

    For each c, the smallest n that meets the consumer's risk is found first. The
    producer's risk grows with n for a fixed c, so a c that fails at that n fails for
    every larger n. The smallest n_min(c) increases with c, so the first c that works
    gives the plan with the smallest n.
    """
    if not 0 < aql < ltpd < 1:
        raise ValueError("need 0 < AQL < LTPD < 1")
    if model == "hypergeometric":
        raise ValueError("design uses the binomial or poisson model")
    for c in range(0, n_max):
        lo, hi = c + 1, n_max
        if prob_accept(hi, c, ltpd, model) > beta:
            break
        while lo < hi:                                   # binary search: Pa(LTPD) falls as n grows
            mid = (lo + hi) // 2
            if prob_accept(mid, c, ltpd, model) <= beta:
                hi = mid
            else:
                lo = mid + 1
        n = lo
        producer = 1 - prob_accept(n, c, aql, model)
        if producer <= alpha:
            return SamplingPlan(n, c, producer, prob_accept(n, c, ltpd, model))
    raise ValueError("no plan found within n_max — check the inputs")


# --------------------------------------------------------------------------- double sampling
def prob_accept_double(n1: int, c1: int, n2: int, c2: int, p, model: str = "binomial", N=None):
    """Pa for a double sampling plan (scalar p)."""
    p = float(p)
    pa = _cdf(c1, n1, p, model, N)
    for d1 in range(c1 + 1, c2 + 1):
        pa += _pmf(d1, n1, p, model, N) * _cdf(c2 - d1, n2, p, model, N)
    return float(pa)


def asn_double(n1: int, c1: int, n2: int, c2: int, p, model: str = "binomial", N=None) -> float:
    """Average sample number: n1 + n2 * P(a second sample is needed)."""
    p = float(p)
    need_second = _cdf(c2, n1, p, model, N) - _cdf(c1, n1, p, model, N)
    return float(n1 + n2 * need_second)
