import math

import pytest

import qrtoolkit as q


def brute_pa(n, c, p):
    return sum(math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(c + 1))


@pytest.mark.parametrize("n,c,p", [(50, 1, 0.02), (110, 3, 0.06), (20, 0, 0.1), (200, 7, 0.03)])
def test_binomial_pa_matches_direct_sum(n, c, p):
    assert q.prob_accept(n, c, p) == pytest.approx(brute_pa(n, c, p), rel=1e-12)


def test_design_gives_minimal_feasible_plan():
    plan = q.design_single_plan(0.01, 0.05, 0.06, 0.10)
    assert (plan.n, plan.c) == (110, 3)
    for n in range(1, plan.n):                      # nothing smaller works, for any c
        for c in range(n):
            assert not (1 - brute_pa(n, c, 0.01) <= 0.05 and brute_pa(n, c, 0.06) <= 0.10)


def test_design_poisson_meets_both_risks():
    plan = q.design_single_plan(0.005, 0.05, 0.04, 0.10, model="poisson")
    assert plan.producer_risk <= 0.05 and plan.consumer_risk <= 0.10


def test_aoql_textbook_example():
    # Montgomery, Introduction to Statistical Quality Control: n=89, c=2, N=10000 -> AOQL ≈ 0.0155
    value, at_p = q.aoql(89, 2, 10_000)
    assert value == pytest.approx(0.0155, abs=5e-4)
    assert 0.02 < at_p < 0.03


def test_ati_limits():
    assert q.ati(50, 1, 0.0, 1000) == pytest.approx(50)
    assert q.ati(50, 1, 1.0, 1000) == pytest.approx(1000)


def test_double_plan_matches_enumeration():
    n1, c1, n2, c2, p = 50, 1, 100, 3, 0.05
    b = lambda k, n: math.comb(n, k) * p**k * (1 - p) ** (n - k)  # noqa: E731
    expected = sum(b(k, n1) for k in range(c1 + 1))
    expected += sum(b(d1, n1) * sum(b(d2, n2) for d2 in range(c2 - d1 + 1)) for d1 in range(c1 + 1, c2 + 1))
    assert q.prob_accept_double(n1, c1, n2, c2, p) == pytest.approx(expected, rel=1e-12)


def test_double_plan_reduces_to_single_when_c1_equals_c2():
    assert q.prob_accept_double(80, 2, 40, 2, 0.03) == pytest.approx(q.prob_accept(80, 2, 0.03))
    assert q.asn_double(80, 2, 40, 2, 0.03) == pytest.approx(80)


def test_hypergeometric_needs_lot_size():
    with pytest.raises(ValueError):
        q.prob_accept(10, 1, 0.1, model="hypergeometric")
    assert 0 < q.prob_accept(10, 1, 0.1, model="hypergeometric", N=100) < 1
