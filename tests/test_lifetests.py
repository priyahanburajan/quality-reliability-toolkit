import math

import numpy as np
import pytest

import qrtoolkit as q
from qrtoolkit.lifetests import CLASSIC_RATIOS


@pytest.mark.parametrize("a", CLASSIC_RATIOS)
@pytest.mark.parametrize("P", [0.75, 0.90, 0.95, 0.99])
def test_exponential_c0_closed_form(a, P):
    # c = 0: (1 - p)^n = exp(-a n) <= 1 - P*  =>  n = ceil(-ln(1 - P*) / a)
    assert q.min_sample_size(0, a, P) == max(1, math.ceil(-math.log(1 - P) / a - 1e-12))


def test_weibull_shape_one_is_exponential():
    for a in CLASSIC_RATIOS:
        assert q.failure_prob(a, 1, "weibull", 1.0) == pytest.approx(q.failure_prob(a, 1))


def test_rayleigh_is_weibull_shape_two():
    assert q.failure_prob(1.3, 2.0, "rayleigh") == pytest.approx(q.failure_prob(1.3, 2.0, "weibull", 2.0))


def test_generalized_exponential_cdf():
    # GE(α) with unit scale: F(x) = (1 - e^{-x})^α ; median quality avoids digamma terms
    alpha, a = 2.0, 1.0
    med = -math.log(1 - 0.5 ** (1 / alpha))
    assert q.failure_prob(a, 1, "generalized-exponential", alpha, "median") == pytest.approx((1 - math.exp(-a * med)) ** alpha)


def test_sample_size_is_minimal():
    for dist, shape, quality in [("exponential", None, "mean"), ("gamma", 2.0, "mean"),
                                 ("loglogistic", 2.0, "median"), ("birnbaum-saunders", 0.5, "median")]:
        for c in (0, 2, 5):
            n = q.min_sample_size(c, 1.257, 0.95, dist, shape, quality)
            p = q.failure_prob(1.257, 1, dist, shape, quality)
            assert q.lifetests.prob_accept(n, c, p) <= 0.05
            if n - 1 > c:
                assert q.lifetests.prob_accept(n - 1, c, p) > 0.05


def test_oc_increases_with_quality_ratio():
    pa = q.oc_life(10, 2, 1.0, np.linspace(0.5, 10, 50))
    assert np.all(np.diff(pa) > 0)


def test_min_ratio_hits_producer_risk():
    r = q.min_ratio(12, 2, 0.942, 0.05, "weibull", 2.0)
    pa = q.oc_life(12, 2, 0.942, [r], "weibull", 2.0)[0]
    assert pa == pytest.approx(0.95, abs=1e-8)


def test_loglogistic_mean_undefined_for_small_shape():
    with pytest.raises(ValueError):
        q.failure_prob(1.0, 1, "loglogistic", 1.0, "mean")


# ---------------------------------------------------------------- added distributions
from qrtoolkit.lifetests import DISTRIBUTIONS, quality_value  # noqa: E402

EXAMPLE_SHAPES = {"weibull": 2, "gamma": 2, "lognormal": 0.5, "loglogistic": 3, "birnbaum-saunders": 0.5,
                  "generalized-exponential": 2, "inverse-weibull": 3, "lomax": 3, "burr-xii": (2, 3),
                  "generalized-rayleigh": 1.5, "exponentiated-weibull": (2, 1.5),
                  "exponentiated-loglogistic": (3, 2), "mo-exponential": 2, "mo-lomax": (3, 0.5),
                  "mo-birnbaum-saunders": (0.5, 2), "lindley": 1.5, "power-lindley": (1.5, 1.2), "x-gamma": 1.5,
                  "gompertz": 0.5, "nadarajah-haghighi": 0.8, "chen": (0.7, 0.5), "exponentiated-half-logistic": 2,
                  "inverse-gaussian": 2}


@pytest.mark.parametrize("dist", list(DISTRIBUTIONS))
def test_every_distribution_gives_a_valid_minimal_plan(dist):
    s = EXAMPLE_SHAPES.get(dist)
    for quality in ("mean", "median"):
        n = q.min_sample_size(2, 0.942, 0.95, dist, s, quality)
        p = q.failure_prob(0.942, 1, dist, s, quality)
        assert 0 < p < 1
        assert q.lifetests.prob_accept(n, 2, p) <= 0.05 < q.lifetests.prob_accept(n - 1, 2, p) or n == 3


@pytest.mark.parametrize("dist,shape,cdf", [
    ("inverse-rayleigh", None, lambda x: math.exp(-1 / x**2)),
    ("inverse-weibull", 3.0, lambda x: math.exp(-x**-3)),
    ("lomax", 3.0, lambda x: 1 - (1 + x) ** -3),
    ("burr-xii", (2.0, 3.0), lambda x: 1 - (1 + x**2) ** -3),
    ("generalized-rayleigh", 1.5, lambda x: (1 - math.exp(-x**2)) ** 1.5),
    ("exponentiated-weibull", (2.0, 1.5), lambda x: (1 - math.exp(-x**1.5)) ** 2),
    ("exponentiated-loglogistic", (3.0, 2.0), lambda x: (x**3 / (1 + x**3)) ** 2),
    ("mo-exponential", 2.0, lambda x: 1 - 2 * math.exp(-x) / (1 + math.exp(-x))),
    ("mo-lomax", (3.0, 0.5), lambda x: 1 - 0.5 * (1 + x) ** -3 / (1 - 0.5 * (1 + x) ** -3)),
    ("half-normal", None, lambda x: math.erf(x / math.sqrt(2))),
    ("lindley", 1.5, lambda x: 1 - (1 + 1.5 + 1.5 * x) / 2.5 * math.exp(-1.5 * x)),
    ("power-lindley", (1.5, 1.2), lambda x: 1 - (1 + 1.2 / 2.2 * x**1.5) * math.exp(-1.2 * x**1.5)),
    ("x-gamma", 1.5, lambda x: 1 - (1 + 1.5 + 1.5 * x + 2.25 * x**2 / 2) / 2.5 * math.exp(-1.5 * x)),
    ("gompertz", 0.5, lambda x: 1 - math.exp(-0.5 * (math.exp(x) - 1))),
    ("nadarajah-haghighi", 0.8, lambda x: 1 - math.exp(1 - (1 + x) ** 0.8)),
    ("chen", (0.7, 0.5), lambda x: 1 - math.exp(0.5 * (1 - math.exp(x**0.7)))),
    ("exponentiated-half-logistic", 2.0, lambda x: ((1 - math.exp(-x)) / (1 + math.exp(-x))) ** 2),
])
def test_unit_cdfs_match_closed_forms(dist, shape, cdf):
    g = q.lifetests.unit_distribution(dist, shape)
    for x in (0.2, 0.7, 1.0, 1.9, 4.0):
        assert g.cdf(x) == pytest.approx(cdf(x), rel=1e-10, abs=1e-14)


def test_closed_form_means():
    assert quality_value("lomax", 3.0) == pytest.approx(0.5)
    assert quality_value("inverse-rayleigh") == pytest.approx(math.sqrt(math.pi))
    assert quality_value("mo-exponential", 2.0) == pytest.approx(2 * math.log(2))
    beta = lambda a, b: math.gamma(a) * math.gamma(b) / math.gamma(a + b)  # noqa: E731
    assert quality_value("burr-xii", (2.0, 3.0)) == pytest.approx(3 * beta(3 - 0.5, 1.5))
    assert quality_value("exponentiated-loglogistic", (3.0, 2.0)) == pytest.approx(2 * beta(2 + 1 / 3, 1 - 1 / 3))


def test_mo_lomax_mean_by_direct_integration():
    from scipy import integrate
    sf = lambda x: 0.5 * (1 + x) ** -3 / (1 - 0.5 * (1 + x) ** -3)  # noqa: E731
    assert quality_value("mo-lomax", (3.0, 0.5)) == pytest.approx(integrate.quad(sf, 0, math.inf)[0], rel=1e-9)


def test_special_cases_reduce_to_parents():
    for x in (0.3, 1.0, 2.5):
        cdf = lambda d, s: q.lifetests.unit_distribution(d, s).cdf(x)  # noqa: E731
        assert cdf("mo-exponential", 1.0) == pytest.approx(cdf("exponential", None))
        assert cdf("mo-lomax", (3.0, 1.0)) == pytest.approx(cdf("lomax", 3.0))
        assert cdf("exponentiated-weibull", (1.0, 1.7)) == pytest.approx(cdf("weibull", 1.7))
        assert cdf("exponentiated-loglogistic", (2.5, 1.0)) == pytest.approx(cdf("loglogistic", 2.5))
        assert cdf("inverse-weibull", 2.0) == pytest.approx(cdf("inverse-rayleigh", None))
        assert cdf("burr-xii", (1.0, 2.0)) == pytest.approx(cdf("lomax", 2.0))


def test_heavy_tails_refuse_mean_but_allow_median():
    for dist, s in [("lomax", 0.8), ("mo-lomax", (0.9, 2.0)), ("inverse-weibull", 0.9), ("loglogistic", 1.0)]:
        with pytest.raises(ValueError):
            quality_value(dist, s, "mean")
        assert quality_value(dist, s, "median") > 0


def test_wrong_number_of_shapes_is_rejected():
    with pytest.raises(ValueError):
        q.failure_prob(1.0, 1, "burr-xii", 2.0)
    with pytest.raises(ValueError):
        q.failure_prob(1.0, 1, "weibull", -1.0)


@pytest.mark.parametrize("dist", list(DISTRIBUTIONS))
def test_every_mean_equals_integral_of_survival(dist):
    from scipy import integrate
    s = EXAMPLE_SHAPES.get(dist)
    g = q.lifetests.unit_distribution(dist, s)
    direct = integrate.quad(g.sf, 0, math.inf, limit=400)[0]
    assert quality_value(dist, s) == pytest.approx(direct, rel=1e-7)


def test_recent_special_cases():
    for x in (0.4, 1.1, 2.3):
        cdf = lambda d, s: q.lifetests.unit_distribution(d, s).cdf(x)  # noqa: E731
        assert cdf("mo-birnbaum-saunders", (0.5, 1.0)) == pytest.approx(cdf("birnbaum-saunders", 0.5))
        assert cdf("power-lindley", (1.0, 1.5)) == pytest.approx(cdf("lindley", 1.5))
        assert cdf("nadarajah-haghighi", 1.0) == pytest.approx(cdf("exponential", None))
        from scipy import stats
        assert cdf("exponentiated-half-logistic", 1.0) == pytest.approx(stats.halflogistic.cdf(x))
    assert quality_value("lindley", 1.5) == pytest.approx(3.5 / 3.75)
    assert quality_value("x-gamma", 1.5) == pytest.approx((1.5 + 3) / (1.5 * 2.5))


def test_inverse_gaussian_closed_form():
    from scipy import stats
    mu = 0.5   # phi = 2
    cdf = lambda x: stats.norm.cdf(math.sqrt(1 / x) * (x / mu - 1)) + math.exp(2 / mu) * stats.norm.cdf(-math.sqrt(1 / x) * (x / mu + 1))  # noqa: E731
    g = q.lifetests.unit_distribution("inverse-gaussian", 2.0)
    for x in (0.2, 0.5, 1.0, 2.0):
        assert g.cdf(x) == pytest.approx(cdf(x), rel=1e-10)
    assert quality_value("inverse-gaussian", 2.0) == pytest.approx(0.5)


def test_gamma_lindley_gives_the_same_plans_as_lindley():
    """Gamma Lindley (Zeghdoudi & Nedjar) is w·Exp + (1−w)·Gamma(2) after scaling, like Lindley."""
    from scipy import optimize
    theta, b = 1.2, 2.0
    k = b + b * theta - theta
    cdf = lambda x: (theta * (1 - math.exp(-theta * x)) + k * (1 - (1 + theta * x) * math.exp(-theta * x))) / (b * (1 + theta))  # noqa: E731
    mean = (theta + 2 * k) / (theta * b * (1 + theta))
    w = theta / (b * (1 + theta))
    lindley_theta = w / (1 - w)
    for a in (0.628, 1.257, 2.356):
        p_gl = cdf(a * mean)
        assert p_gl == pytest.approx(q.failure_prob(a, 1, "lindley", lindley_theta), rel=1e-12)
        median = optimize.brentq(lambda x: cdf(x) - 0.5, 1e-9, 100)
        assert cdf(a * median) == pytest.approx(q.failure_prob(a, 1, "lindley", lindley_theta, "median"), rel=1e-9)
