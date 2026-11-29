# Quality & Reliability Toolkit

[![tests](https://github.com/priyahanburajan/quality-reliability-toolkit/actions/workflows/tests.yml/badge.svg)](https://github.com/priyahanburajan/quality-reliability-toolkit/actions/workflows/tests.yml)
[![Live calculator](https://img.shields.io/badge/try%20it-live%20calculator-1f5fae)](https://priyahanburajan.github.io/quality-reliability-toolkit/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Open-source tools for **acceptance sampling**, **sampling plans based on truncated life
tests**, and **reliability**. It comes as a tested Python package (`qrtoolkit`) and a free
browser calculator.

**Try it in your browser, with nothing to install:** https://priyahanburajan.github.io/quality-reliability-toolkit/

![OC curves](examples/oc_curves.png)

## What it does

| Area | Functions |
|---|---|
| Single sampling | `prob_accept`, `oc_curve`, `aoq`, `aoql`, `ati`, `design_single_plan` (smallest n meeting α at AQL and β at LTPD) |
| Double sampling | `prob_accept_double`, `asn_double` |
| Truncated life tests | `failure_prob`, `min_sample_size`, `life_test_table`, `oc_life`, `min_ratio` for **27 lifetime distributions** (list below), with mean or median life as the quality parameter |
| Reliability | `reliability`, `hazard`, `mttf`, `series`, `parallel`, `k_out_of_n`, `k_out_of_n_general` |
| Plots | `qrtoolkit.plots.plot_oc`, `plot_life_oc` |

Binomial, Poisson and hypergeometric models are supported for attribute sampling.

### Lifetime distributions (27)

| Group | Distributions |
|---|---|
| Classical | exponential, Weibull, Rayleigh, gamma, log-normal, log-logistic, half-normal, Birnbaum–Saunders, inverse Gaussian |
| Inverse and heavy-tailed | inverse Rayleigh, inverse Weibull (Fréchet), Lomax (Pareto II), Burr XII |
| Exponentiated | generalized exponential, generalized Rayleigh (Burr X), exponentiated Weibull, exponentiated log-logistic (Dagum), exponentiated half-logistic |
| Marshall–Olkin extended | exponential, Lomax, Birnbaum–Saunders |
| Lindley family and recent models | Lindley, power Lindley, X-gamma, Gompertz, Nadarajah–Haghighi, Chen (bathtub hazard) |

Several names in the literature are the same family under another parameterisation:

| Name in papers | Same as |
|---|---|
| Power Lomax | Burr XII |
| Topp–Leone Weibull | exponentiated Weibull |
| Tsallis q-exponential (1 < q < 2) | Lomax |
| Dagum (Burr III) | exponentiated log-logistic |
| Fréchet | inverse Weibull |
| Quasi Lindley, gamma Lindley | Lindley (all three are a mix of Exp(1) and Gamma(2) once the scale is free, so they give identical plans; a test proves it) |

Pass one shape as a number, or two as a pair, for example `shape=(2, 1.5)` for the exponentiated Weibull. Use `quality="median"` when a heavy-tailed shape has no finite mean.

## Install and use

```bash
git clone https://github.com/priyahanburajan/quality-reliability-toolkit.git
cd quality-reliability-toolkit
pip install -e ".[plots]"
python examples/quickstart.py
```

```python
import qrtoolkit as q

plan = q.design_single_plan(aql=0.01, alpha=0.05, ltpd=0.06, beta=0.10)
print(plan)             # n = 110, c = 3  (producer's risk 0.0250, consumer's risk 0.0980)

q.aoql(plan.n, plan.c, N=5000)                     # (0.0173, 0.0266)
q.min_sample_size(c=2, a=0.942, confidence=0.95, dist="weibull", shape=2.0)   # 11
q.min_sample_size(2, 0.942, 0.95, dist="mo-birnbaum-saunders", shape=(0.5, 2))  # 10
q.min_ratio(11, 2, 0.942, producer_risk=0.05, dist="weibull", shape=2.0)       # 2.914
q.reliability(500, "weibull", scale=1000, shape=1.5)                           # 0.7022
```

## The mathematics

**Single sampling (n, c).** Take n items and accept the lot if at most c are defective.

- Pa(p) = Σ_{k=0}^{c} C(n,k) p^k (1−p)^{n−k}
- AOQ = Pa·p·(N−n)/N; AOQL = max_p AOQ; ATI = n + (1−Pa)(N−n)

**Plan design.** For each c, the smallest n with Pa(LTPD) ≤ β is found. With c fixed,
the producer's risk 1 − Pa(AQL) grows with n. That smallest n also grows with c, so the
first c that also meets α gives the plan with the smallest sample size.

**Double sampling (n₁, c₁, n₂, c₂).**

- Pa = P(d₁ ≤ c₁) + Σ_{d₁=c₁+1}^{c₂} P(d₁) · P(d₂ ≤ c₂ − d₁)
- ASN = n₁ + n₂ · P(c₁ < d₁ ≤ c₂)

**Truncated life tests** (Gupta & Groll, 1961, and the later extensions to other
lifetime distributions).

- Put n items on test for t = a·θ₀ and accept the lot if at most c fail.
- With p = F(t; θ₀), n is the smallest integer with Σ_{i=0}^{c} C(n,i) p^i (1−p)^{n−i} ≤ 1 − P*.
- θ is a scale parameter, so p depends only on a/(θ/θ₀): F(t; θ) = G((t/θ)·q), where G is the unit-scale CDF and q its mean or median.
- `min_ratio` gives the smallest θ/θ₀ that keeps the producer's risk at its stated level.

**Reliability.**

- R(t) = 1 − F(t); h(t) = f(t)/R(t); MTTF = E[T]
- Series: Π Rᵢ. Parallel: 1 − Π(1 − Rᵢ).
- k-out-of-n: Poisson-binomial tail for components that differ, binomial tail for identical ones.

## How it is checked

There are 180+ automated tests, and they run on every push through GitHub Actions. They include:

- the designed plan is truly the smallest (brute force over every smaller (n, c));
- binomial probabilities against a direct sum, and double-sampling Pa against full enumeration;
- the AOQL against the textbook example (Montgomery: n = 89, c = 2, AOQL ≈ 0.0155);
- the exponential c = 0 life-test sizes against the closed form n = ⌈−ln(1−P*)/a⌉;
- every distribution's CDF against its closed form, its mean against the integral of its survival function, and special cases reducing to their parent families (for example Marshall–Olkin with γ = 1, power Lindley with α = 1);
- Weibull reliability, hazard and MTTF formulas, and system reliability identities;
- **the web calculator against the Python package** for all 27 distributions, with mean and median quality: every number it shows is recomputed in Python and must agree.

Run them with `pip install -e ".[dev]"` and then `pytest`.

## References

- Gupta, S. S. & Groll, P. A. (1961). Gamma distribution in acceptance sampling based on life tests. *JASA*, 56, 942–970.
- Marshall, A. W. & Olkin, I. (1997). A new method for adding a parameter to a family of distributions. *Biometrika*, 84, 641–652.
- Nadarajah, S. & Haghighi, F. (2011). An extension of the exponential distribution. *Statistics*, 45, 543–558.
- Montgomery, D. C. *Introduction to Statistical Quality Control*. Wiley.
- Schilling, E. G. & Neubauer, D. V. *Acceptance Sampling in Quality Control*. CRC Press.

## Author

**Dr. Priyah Anburajan**: Ph.D. in Mathematics (acceptance sampling and reliability),
former Assistant Professor of Mathematics, AI trainer and mathematics SME.
[ORCID 0000-0002-2797-5321](https://orcid.org/0000-0002-2797-5321) ·
[LinkedIn](https://www.linkedin.com/in/priyahanburajan/)

If you use this toolkit in research, please cite it (see `CITATION.cff`).
