import math

import pytest

import qrtoolkit as q


def test_exponential_reliability_and_hazard():
    assert q.reliability(3.0, "exponential", 2.0) == pytest.approx(math.exp(-1.5))
    assert q.hazard(5.0, "exponential", 2.0) == pytest.approx(0.5)
    assert q.mttf("exponential", 2.0) == pytest.approx(2.0)


def test_weibull_formulas():
    k, eta, t = 1.5, 2.0, 1.0
    assert q.reliability(t, "weibull", eta, k) == pytest.approx(math.exp(-((t / eta) ** k)))
    assert q.hazard(t, "weibull", eta, k) == pytest.approx(k / eta * (t / eta) ** (k - 1))
    assert q.mttf("weibull", eta, k) == pytest.approx(eta * math.gamma(1 + 1 / k))


def test_systems():
    r = [0.9, 0.8, 0.95]
    assert q.series(r) == pytest.approx(0.9 * 0.8 * 0.95)
    assert q.parallel(r) == pytest.approx(1 - 0.1 * 0.2 * 0.05)
    assert q.k_out_of_n(1, 3, 0.9) == pytest.approx(q.parallel([0.9] * 3))
    assert q.k_out_of_n(3, 3, 0.9) == pytest.approx(q.series([0.9] * 3))
    assert q.k_out_of_n(2, 3, 0.9) == pytest.approx(0.972)
    assert q.k_out_of_n_general(2, [0.9] * 3) == pytest.approx(0.972)
    assert q.k_out_of_n_general(1, r) == pytest.approx(q.parallel(r))
