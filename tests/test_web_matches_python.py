"""The web calculator (docs/qrcalc.js) must give the same numbers as the Python package.

Skipped automatically when Node.js is not installed.
"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

import qrtoolkit as q

JS = Path(__file__).resolve().parents[1] / "docs" / "qrcalc.js"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")

from qrtoolkit.lifetests import DISTRIBUTIONS  # noqa: E402

SHAPES = {"weibull": 2, "gamma": 2, "lognormal": 0.5, "loglogistic": 3, "birnbaum-saunders": 0.5,
          "generalized-exponential": 2, "inverse-weibull": 3, "lomax": 3, "burr-xii": (2, 3),
          "generalized-rayleigh": 1.5, "exponentiated-weibull": (2, 1.5), "exponentiated-loglogistic": (3, 2),
          "mo-exponential": 2, "mo-lomax": (3, 0.5), "mo-birnbaum-saunders": (0.5, 2), "lindley": 1.5,
          "power-lindley": (1.5, 1.2), "x-gamma": 1.5, "gompertz": 0.5, "nadarajah-haghighi": 0.8,
          "chen": (0.7, 0.5), "exponentiated-half-logistic": 2, "inverse-gaussian": 2}
LIFE_CASES = [(d, SHAPES.get(d), qual) for d in DISTRIBUTIONS for qual in ("mean", "median")]


def run_js(expr: str):
    code = f"const QR = require({json.dumps(str(JS))}); console.log(JSON.stringify({expr}));"
    out = subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def test_plan_design_and_aoql():
    js = run_js("[QR.designSinglePlan(0.01,0.05,0.06,0.10), QR.designSinglePlan(0.005,0.05,0.04,0.10,'poisson'),"
                " QR.aoql(89,2,10000), QR.ati(110,3,0.02,5000,'binomial')]")
    py = q.design_single_plan(0.01, 0.05, 0.06, 0.10)
    assert (js[0]["n"], js[0]["c"]) == (py.n, py.c)
    pp = q.design_single_plan(0.005, 0.05, 0.04, 0.10, model="poisson")
    assert (js[1]["n"], js[1]["c"]) == (pp.n, pp.c)
    assert js[2]["aoql"] == pytest.approx(q.aoql(89, 2, 10_000)[0], rel=1e-6)
    assert js[3] == pytest.approx(q.ati(110, 3, 0.02, 5000), rel=1e-9)


@pytest.mark.parametrize("dist,shape,quality", LIFE_CASES, ids=[f"{d}-{q}" for d, _, q in LIFE_CASES])
def test_life_tests_match(dist, shape, quality):
    s = "null" if shape is None else json.dumps(list(shape) if isinstance(shape, tuple) else shape)
    js = run_js(f"[1.257, 0.628, 2.356].map(a => QR.failureProb(a, 1.5, '{dist}', {s}, '{quality}'))"
                f".concat([0,2,5].map(c => QR.minSampleSize(c, 0.942, 0.95, '{dist}', {s}, '{quality}')))"
                f".concat([QR.minRatio(10, 2, 0.942, 0.05, '{dist}', {s}, '{quality}')])")
    for a, v in zip([1.257, 0.628, 2.356], js[:3]):
        assert v == pytest.approx(q.failure_prob(a, 1.5, dist, shape, quality), rel=1e-7, abs=1e-12)
    for c, n in zip([0, 2, 5], js[3:6]):
        assert n == q.min_sample_size(c, 0.942, 0.95, dist, shape, quality)
    assert js[6] == pytest.approx(q.min_ratio(10, 2, 0.942, 0.05, dist, shape, quality), rel=1e-6)


def test_reliability_matches():
    js = run_js("[QR.reliability(500,'weibull',1000,1.5), QR.mttf('weibull',1000,1.5), QR.hazard(500,'weibull',1000,1.5),"
                " QR.mttf('gamma',10,2), QR.kOutOfN(2,[0.9,0.8,0.95])]")
    assert js[0] == pytest.approx(q.reliability(500, "weibull", 1000, 1.5), rel=1e-9)
    assert js[1] == pytest.approx(q.mttf("weibull", 1000, 1.5), rel=1e-9)
    assert js[2] == pytest.approx(q.hazard(500, "weibull", 1000, 1.5), rel=1e-5)
    assert js[3] == pytest.approx(q.mttf("gamma", 10, 2), rel=1e-9)
    assert js[4] == pytest.approx(q.k_out_of_n_general(2, [0.9, 0.8, 0.95]), rel=1e-12)
