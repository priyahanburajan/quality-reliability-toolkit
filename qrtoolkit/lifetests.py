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

class _MarshallOlkin(stats.rv_continuous):
    """Marshall–Olkin extension of a base lifetime: S(x) = γ·S0(x) / (1 − (1 − γ)·S0(x))."""

    def _base(self, x, *base_args):  # returns (S0, f0)
        raise NotImplementedError

    def _base_isf(self, s, *base_args):
        raise NotImplementedError

    def _sf(self, x, *args):
        *base, g = args
        s0, _ = self._base(x, *base)
        return g * s0 / (1 - (1 - g) * s0)

    def _cdf(self, x, *args):
        return 1 - self._sf(x, *args)

    def _pdf(self, x, *args):
        *base, g = args
        s0, f0 = self._base(x, *base)
        return g * f0 / (1 - (1 - g) * s0) ** 2

    def _ppf(self, q, *args):
        *base, g = args
        s = 1 - q
        return self._base_isf(s / (g + s * (1 - g)), *base)

    def _mean_by_quantile(self, *args):
        from scipy import integrate
        return integrate.quad(lambda u: self._ppf(u, *args), 0, 1, limit=400, epsabs=0, epsrel=1e-12)[0]


class _MOExponential(_MarshallOlkin):
    def _base(self, x, g=None):
        e = np.exp(-x)
        return e, e

    def _base_isf(self, s):
        return -np.log(s)

    def _stats(self, g):
        m = np.where(np.isclose(g, 1.0), 1.0, -g * np.log(g) / (1 - g))
        return m, None, None, None


class _MOLomax(_MarshallOlkin):
    def _base(self, x, c):
        return (1 + x) ** (-c), c * (1 + x) ** (-c - 1)

    def _base_isf(self, s, c):
        return s ** (-1 / c) - 1

    def _stats(self, c, g):
        c0, g0 = float(np.ravel(c)[0]), float(np.ravel(g)[0])
        if c0 <= 1:
            return np.inf, None, None, None
        return self._mean_by_quantile(c0, g0), None, None, None


class _MOBirnbaumSaunders(_MarshallOlkin):
    def _base(self, x, b):
        return stats.fatiguelife.sf(x, b), stats.fatiguelife.pdf(x, b)

    def _base_isf(self, s, b):
        return stats.fatiguelife.isf(s, b)


class _Custom(stats.rv_continuous):
    """A lifetime given by its CDF (and density); scipy supplies the rest numerically."""


class _Lindley(_Custom):
    def _cdf(self, x, t):
        return 1 - (1 + t + t * x) / (1 + t) * np.exp(-t * x)

    def _pdf(self, x, t):
        return t**2 / (1 + t) * (1 + x) * np.exp(-t * x)

    def _stats(self, t):
        return (t + 2) / (t * (t + 1)), None, None, None


class _PowerLindley(_Custom):
    def _cdf(self, x, a, b):
        xa = x**a
        return 1 - (1 + b / (b + 1) * xa) * np.exp(-b * xa)

    def _pdf(self, x, a, b):
        xa = x**a
        return a * b**2 / (b + 1) * (1 + xa) * x ** (a - 1) * np.exp(-b * xa)


class _XGamma(_Custom):
    def _cdf(self, x, t):
        return 1 - (1 + t + t * x + t**2 * x**2 / 2) / (1 + t) * np.exp(-t * x)

    def _pdf(self, x, t):
        return t**2 / (1 + t) * (1 + t * x**2 / 2) * np.exp(-t * x)


class _NadarajahHaghighi(_Custom):
    def _cdf(self, x, a):
        return -np.expm1(1 - (1 + x) ** a)

    def _pdf(self, x, a):
        return a * (1 + x) ** (a - 1) * np.exp(1 - (1 + x) ** a)

    def _ppf(self, q, a):
        return (1 - np.log1p(-q)) ** (1 / a) - 1


class _Chen(_Custom):
    def _cdf(self, x, b, lam):
        return -np.expm1(lam * (1 - np.exp(x**b)))

    def _pdf(self, x, b, lam):
        return lam * b * x ** (b - 1) * np.exp(x**b) * np.exp(lam * (1 - np.exp(x**b)))

    def _ppf(self, q, b, lam):
        return np.log1p(-np.log1p(-q) / lam) ** (1 / b)


class _ExpHalfLogistic(_Custom):
    def _cdf(self, x, a):
        e = np.exp(-x)
        return ((1 - e) / (1 + e)) ** a

    def _pdf(self, x, a):
        e = np.exp(-x)
        f0 = (1 - e) / (1 + e)
        return a * f0 ** (a - 1) * 2 * e / (1 + e) ** 2

    def _ppf(self, q, a):
        v = q ** (1 / a)
        return np.log((1 + v) / (1 - v))


_mo_birnbaum_saunders = _MOBirnbaumSaunders(a=0.0, name="mo_bs", shapes="b, g")
_lindley = _Lindley(a=0.0, name="lindley", shapes="t")
_power_lindley = _PowerLindley(a=0.0, name="power_lindley", shapes="a, b")
_xgamma = _XGamma(a=0.0, name="xgamma", shapes="t")
_nadarajah_haghighi = _NadarajahHaghighi(a=0.0, name="nh", shapes="a")
_chen = _Chen(a=0.0, name="chen", shapes="b, lam")
_exp_half_logistic = _ExpHalfLogistic(a=0.0, name="ehl", shapes="a")
_mo_exponential = _MOExponential(a=0.0, name="mo_exponential", shapes="g")
_mo_lomax = _MOLomax(a=0.0, name="mo_lomax", shapes="c, g")

# name -> (label, shape-parameter names, function building the frozen unit-scale distribution)
DISTRIBUTIONS = {
    "exponential": ("Exponential", (), lambda: stats.expon()),
    "weibull": ("Weibull", ("β",), lambda b: stats.weibull_min(b)),
    "rayleigh": ("Rayleigh", (), lambda: stats.rayleigh()),
    "gamma": ("Gamma", ("k",), lambda k: stats.gamma(k)),
    "lognormal": ("Log-normal", ("σ",), lambda s: stats.lognorm(s)),
    "loglogistic": ("Log-logistic", ("β",), lambda b: stats.fisk(b)),
    "birnbaum-saunders": ("Birnbaum–Saunders", ("γ",), lambda g: stats.fatiguelife(g)),
    "generalized-exponential": ("Generalized exponential", ("α",), lambda a: stats.exponweib(a, 1.0)),
    "half-normal": ("Half-normal", (), lambda: stats.halfnorm()),
    "inverse-rayleigh": ("Inverse Rayleigh", (), lambda: stats.invweibull(2.0)),
    "inverse-weibull": ("Inverse Weibull", ("β",), lambda b: stats.invweibull(b)),
    "lomax": ("Lomax (Pareto II)", ("α",), lambda a: stats.lomax(a)),
    "burr-xii": ("Burr XII", ("c", "k"), lambda c, k: stats.burr12(c, k)),
    "generalized-rayleigh": ("Generalized Rayleigh (Burr X)", ("α",), lambda a: stats.exponweib(a, 2.0)),
    "exponentiated-weibull": ("Exponentiated Weibull", ("α", "β"), lambda a, b: stats.exponweib(a, b)),
    "exponentiated-loglogistic": ("Exponentiated log-logistic", ("β", "θ"), lambda b, t: stats.burr(b, t)),
    "mo-exponential": ("Marshall–Olkin extended exponential", ("γ",), lambda g: _mo_exponential(g)),
    "mo-lomax": ("Marshall–Olkin extended Lomax", ("α", "γ"), lambda a, g: _mo_lomax(a, g)),
    "mo-birnbaum-saunders": ("Marshall–Olkin Birnbaum–Saunders", ("γ (BS shape)", "δ (MO)"),
                             lambda b, g: _mo_birnbaum_saunders(b, g)),
    "lindley": ("Lindley", ("θ",), lambda t: _lindley(t)),
    "power-lindley": ("Power Lindley", ("α", "β"), lambda a, b: _power_lindley(a, b)),
    "x-gamma": ("X-gamma", ("θ",), lambda t: _xgamma(t)),
    "gompertz": ("Gompertz", ("c",), lambda c: stats.gompertz(c)),
    "nadarajah-haghighi": ("Nadarajah–Haghighi", ("α",), lambda a: _nadarajah_haghighi(a)),
    "chen": ("Chen (bathtub hazard)", ("β", "λ"), lambda b, lam: _chen(b, lam)),
    "exponentiated-half-logistic": ("Exponentiated half-logistic", ("α",), lambda a: _exp_half_logistic(a)),
    "inverse-gaussian": ("Inverse Gaussian", ("φ = λ/μ",), lambda f: stats.invgauss(1.0 / f)),
}

# Families that appear under other names in the literature (same distribution, different parameters)
ALIASES = {
    "Fréchet": "inverse-weibull", "Pareto II": "lomax", "Dagum (Burr III)": "exponentiated-loglogistic",
    "Burr X": "generalized-rayleigh", "Power Lomax": "burr-xii", "Tsallis q-exponential (1<q<2)": "lomax",
    "Topp–Leone Weibull": "exponentiated-weibull",
    "Quasi Lindley": "lindley", "Gamma Lindley": "lindley",   # all three: w·Exp(1) + (1 − w)·Gamma(2) after scaling
}

CLASSIC_RATIOS = (0.628, 0.942, 1.257, 1.571, 2.356, 3.141, 3.927, 4.712)
CLASSIC_CONFIDENCE = (0.75, 0.90, 0.95, 0.99)


def _shapes(shape) -> tuple:
    if shape is None:
        return ()
    if isinstance(shape, (int, float)):
        return (float(shape),)
    return tuple(float(s) for s in shape)


def unit_distribution(dist: str = "exponential", shape=None):
    """Frozen unit-scale scipy distribution. `shape` is a number, or a pair for two-shape families."""
    if dist not in DISTRIBUTIONS:
        raise ValueError(f"dist must be one of {sorted(DISTRIBUTIONS)}")
    _, names, make = DISTRIBUTIONS[dist]
    args = _shapes(shape)
    if len(args) != len(names):
        need = ", ".join(names) or "none"
        raise ValueError(f"the {dist} distribution needs {len(names)} shape parameter(s): {need}")
    if any(not (a > 0 and math.isfinite(a)) for a in args):
        raise ValueError("shape parameters must be positive numbers")
    return make(*args)


def quality_value(dist: str = "exponential", shape=None, quality: str = "mean") -> float:
    """Mean or median of the unit-scale distribution (the q in F(t; θ) = G((t/θ)·q))."""
    g = unit_distribution(dist, shape)
    with np.errstate(all="ignore"):
        q = float({"mean": g.mean, "median": g.median}[quality]())
    if not math.isfinite(q) or q <= 0:
        raise ValueError(f"the {quality} of this {dist} distribution is not finite — use quality='median'")
    return q


def failure_prob(a: float, ratio: float = 1.0, dist: str = "exponential", shape=None,
                 quality: str = "mean") -> float:
    """p = P(an item fails before t = a·θ0) when the true quality is θ = ratio·θ0."""
    q = quality_value(dist, shape, quality)
    return float(unit_distribution(dist, shape).cdf(a / ratio * q))


def prob_accept(n: int, c: int, p: float) -> float:
    return float(stats.binom.cdf(c, n, p))


def min_sample_size(c: int, a: float, confidence: float, dist: str = "exponential",
                    shape=None, quality: str = "mean", n_max: int = 100_000) -> int:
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


def life_test_table(dist: str = "exponential", shape=None, quality: str = "mean",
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


def oc_life(n: int, c: int, a: float, ratios, dist: str = "exponential", shape=None,
            quality: str = "mean") -> np.ndarray:
    """Pa as a function of the true-to-specified quality ratio θ/θ0."""
    return np.array([prob_accept(n, c, failure_prob(a, r, dist, shape, quality)) for r in ratios])


def min_ratio(n: int, c: int, a: float, producer_risk: float = 0.05, dist: str = "exponential",
              shape=None, quality: str = "mean") -> float:
    """Smallest θ/θ0 at which the lot is accepted with probability at least 1 - producer_risk."""
    f = lambda r: prob_accept(n, c, failure_prob(a, r, dist, shape, quality)) - (1 - producer_risk)  # noqa: E731
    hi = 2.0
    while f(hi) < 0:
        hi *= 2
        if hi > 1e7:
            raise ValueError("no finite ratio meets this producer's risk")
    return float(optimize.brentq(f, 1e-9, hi, xtol=1e-10))
