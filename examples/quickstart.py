"""Quick tour of qrtoolkit. Run:  python examples/quickstart.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installing
import qrtoolkit as q  # noqa: E402

OUT = Path(__file__).parent

# 1. Design a single sampling plan
plan = q.design_single_plan(aql=0.01, alpha=0.05, ltpd=0.06, beta=0.10)
print("Single sampling plan:", plan)

# 2. Rectifying inspection: AOQL and ATI for a lot of 5000
limit, at_p = q.aoql(plan.n, plan.c, N=5000)
print(f"AOQL = {limit:.4f} at p = {at_p:.4f};  ATI at p=0.02: {q.ati(plan.n, plan.c, 0.02, 5000):.1f}")

# 3. Double sampling
print(f"Double plan (50,1,100,3) at p=0.05: Pa = {q.prob_accept_double(50, 1, 100, 3, 0.05):.4f}, "
      f"ASN = {q.asn_double(50, 1, 100, 3, 0.05):.1f}")

# 4. Truncated life test (Weibull, shape 2): minimum sample sizes
table = q.life_test_table("weibull", shape=2.0, confidences=(0.95,), cs=range(0, 6))
print("\nMinimum sample sizes, Weibull(shape 2), P* = 0.95\n" + q.format_table(table))
print(f"Plan n=10, c=2, a=0.942 needs θ/θ0 ≥ {q.min_ratio(10, 2, 0.942, 0.05, 'weibull', 2.0):.3f} "
      "for producer's risk 0.05")

# 5. Reliability
print(f"\nWeibull(η=1000 h, β=1.5): R(500 h) = {q.reliability(500, 'weibull', 1000, 1.5):.4f}, "
      f"MTTF = {q.mttf('weibull', 1000, 1.5):.1f} h")
print(f"2-out-of-3 system, R=0.9 each: {q.k_out_of_n(2, 3, 0.9):.4f}")

# 6. Plots (optional)
try:
    from qrtoolkit.plots import plot_life_oc, plot_oc
    ax = plot_oc([(plan.n, plan.c), (50, 1), (200, 5)])
    ax.figure.savefig(OUT / "oc_curves.png", dpi=150, bbox_inches="tight")
    ax = plot_life_oc(10, 2, 0.942, "weibull", 2.0)
    ax.figure.savefig(OUT / "life_test_oc.png", dpi=150, bbox_inches="tight")
    print("\nSaved examples/oc_curves.png and examples/life_test_oc.png")
except ImportError:
    print("\n(install matplotlib to save plots)")
