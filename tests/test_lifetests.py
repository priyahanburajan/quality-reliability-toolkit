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
