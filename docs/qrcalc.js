/* qrcalc.js — the maths behind the web calculator (mirrors the Python package qrtoolkit).
   Works in the browser (window.QR) and in Node (module.exports) so it can be tested. */
(function (root) {
  "use strict";

  // ---------- special functions
  const G = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6,
    1.5056327351493116e-7];
  function lgamma(x) {                       // Lanczos
    if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lgamma(1 - x);
    x -= 1;
    let a = G[0];
    const t = x + 7.5;
    for (let i = 1; i < 9; i++) a += G[i] / (x + i);
    return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
  }
  const gamma = (x) => Math.exp(lgamma(x));

  function digamma(x) {
    let r = 0;
    while (x < 6) { r -= 1 / x; x += 1; }
    const f = 1 / (x * x);
    return r + Math.log(x) - 0.5 / x - f * (1 / 12 - f * (1 / 120 - f * (1 / 252 - f * (1 / 240 - f / 132))));
  }

  function erf(x) {                          // series / continued fraction via incomplete gamma
    const s = Math.sign(x);
    return s * gammaP(0.5, x * x);
  }
  const normCdf = (z) => 0.5 * (1 + erf(z / Math.SQRT2));

  function gammaP(a, x) {                    // regularized lower incomplete gamma
    if (x <= 0) return 0;
    if (x < a + 1) {
      let sum = 1 / a, term = sum;
      for (let n = 1; n < 500; n++) { term *= x / (a + n); sum += term; if (Math.abs(term) < Math.abs(sum) * 1e-15) break; }
      return sum * Math.exp(-x + a * Math.log(x) - lgamma(a));
    }
    let b = x + 1 - a, c = 1e300, d = 1 / b, h = d;      // Lentz continued fraction for Q
    for (let i = 1; i < 500; i++) {
      const an = -i * (i - a);
      b += 2;
      d = an * d + b; if (Math.abs(d) < 1e-300) d = 1e-300;
      c = b + an / c; if (Math.abs(c) < 1e-300) c = 1e-300;
      d = 1 / d;
      const del = d * c;
      h *= del;
      if (Math.abs(del - 1) < 1e-15) break;
    }
    return 1 - Math.exp(-x + a * Math.log(x) - lgamma(a)) * h;
  }

  // ---------- discrete distributions
  function binomPmf(k, n, p) {
    if (k < 0 || k > n) return 0;
    if (p <= 0) return k === 0 ? 1 : 0;
    if (p >= 1) return k === n ? 1 : 0;
    return Math.exp(lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1) + k * Math.log(p) + (n - k) * Math.log1p(-p));
  }
  function binomCdf(c, n, p) {
    if (c < 0) return 0;
    if (c >= n) return 1;
    let s = 0;
    for (let k = 0; k <= c; k++) s += binomPmf(k, n, p);
    return Math.min(1, s);
  }
  function poissonCdf(c, lam) {
    if (c < 0) return 0;
    let term = Math.exp(-lam), s = term;
    for (let k = 1; k <= c; k++) { term *= lam / k; s += term; }
    return Math.min(1, s);
  }

  // ---------- acceptance sampling
  const pa = (n, c, p, model = "binomial") => model === "poisson" ? poissonCdf(c, n * p) : binomCdf(c, n, p);

  function designSinglePlan(aql, alpha, ltpd, beta, model = "binomial", nMax = 100000) {
    if (!(aql > 0 && aql < ltpd && ltpd < 1)) throw new Error("Need 0 < AQL < LTPD < 1");
    for (let c = 0; c < nMax; c++) {
      let lo = c + 1, hi = nMax;
      if (pa(hi, c, ltpd, model) > beta) break;
      while (lo < hi) { const mid = (lo + hi) >> 1; if (pa(mid, c, ltpd, model) <= beta) hi = mid; else lo = mid + 1; }
      const producer = 1 - pa(lo, c, aql, model);
      if (producer <= alpha) return { n: lo, c, producerRisk: producer, consumerRisk: pa(lo, c, ltpd, model) };
    }
    throw new Error("No plan found — check the inputs");
  }

  const aoq = (n, c, p, N, model) => pa(n, c, p, model) * p * (N - n) / N;
  function aoql(n, c, N, model = "binomial") {
    let best = 0, at = 0, hi = Math.min(1, 10 * (c + 1) / n);
    for (let i = 1; i <= 2000; i++) { const p = hi * i / 2000, v = aoq(n, c, p, N, model); if (v > best) { best = v; at = p; } }
    let lo2 = Math.max(1e-9, at - hi / 2000), hi2 = Math.min(1, at + hi / 2000);   // golden-section refine
    const g = (Math.sqrt(5) - 1) / 2;
    for (let i = 0; i < 80; i++) {
      const x1 = hi2 - g * (hi2 - lo2), x2 = lo2 + g * (hi2 - lo2);
      if (aoq(n, c, x1, N, model) > aoq(n, c, x2, N, model)) hi2 = x2; else lo2 = x1;
    }
    at = (lo2 + hi2) / 2;
    return { aoql: aoq(n, c, at, N, model), p: at };
  }
  const ati = (n, c, p, N, model) => n + (1 - pa(n, c, p, model)) * (N - n);

  // ---------- lifetime distributions (unit scale), matching scipy's parameterisation
  const DISTS = {
    "exponential": { label: "Exponential", shape: null, cdf: (x) => 1 - Math.exp(-x), mean: () => 1, median: () => Math.LN2 },
    "weibull": { label: "Weibull", shape: "shape β", cdf: (x, k) => 1 - Math.exp(-Math.pow(x, k)), mean: (k) => gamma(1 + 1 / k), median: (k) => Math.pow(Math.LN2, 1 / k) },
    "rayleigh": { label: "Rayleigh", shape: null, cdf: (x) => 1 - Math.exp(-x * x / 2), mean: () => Math.sqrt(Math.PI / 2), median: () => Math.sqrt(2 * Math.LN2) },
    "gamma": { label: "Gamma", shape: "shape k", cdf: (x, k) => gammaP(k, x), mean: (k) => k, median: (k) => invert((x) => gammaP(k, x), 0.5) },
    "lognormal": { label: "Log-normal", shape: "σ", cdf: (x, s) => normCdf(Math.log(x) / s), mean: (s) => Math.exp(s * s / 2), median: () => 1 },
    "loglogistic": { label: "Log-logistic", shape: "shape β", cdf: (x, b) => 1 / (1 + Math.pow(x, -b)), mean: (b) => b > 1 ? (Math.PI / b) / Math.sin(Math.PI / b) : Infinity, median: () => 1 },
    "birnbaum-saunders": { label: "Birnbaum–Saunders", shape: "shape γ", cdf: (x, g) => normCdf((Math.sqrt(x) - 1 / Math.sqrt(x)) / g), mean: (g) => 1 + g * g / 2, median: () => 1 },
    "generalized-exponential": { label: "Generalized exponential", shape: "shape α", cdf: (x, a) => Math.pow(1 - Math.exp(-x), a), mean: (a) => digamma(a + 1) - digamma(1), median: (a) => -Math.log(1 - Math.pow(0.5, 1 / a)) },
  };

  function invert(f, target) {
    let lo = 0, hi = 1;
    while (f(hi) < target) hi *= 2;
    for (let i = 0; i < 200; i++) { const m = (lo + hi) / 2; if (f(m) < target) lo = m; else hi = m; }
    return (lo + hi) / 2;
  }

  function failureProb(a, ratio, dist, shape, quality = "mean") {
    const d = DISTS[dist];
    const q = d[quality](shape);
    if (!isFinite(q)) throw new Error(`The ${quality} is not finite for this distribution — use the median`);
    const x = a / ratio * q;
    return x <= 0 ? 0 : d.cdf(x, shape);
  }

  function minSampleSize(c, a, conf, dist, shape, quality, nMax = 100000) {
    const p = failureProb(a, 1, dist, shape, quality);
    let lo = c + 1, hi = nMax;
    if (binomCdf(c, hi, p) > 1 - conf) throw new Error("Sample size would exceed " + nMax);
    while (lo < hi) { const mid = (lo + hi) >> 1; if (binomCdf(c, mid, p) <= 1 - conf) hi = mid; else lo = mid + 1; }
    return lo;
  }
  const ocLife = (n, c, a, r, dist, shape, quality) => binomCdf(c, n, failureProb(a, r, dist, shape, quality));
  function minRatio(n, c, a, risk, dist, shape, quality) {
    const f = (r) => ocLife(n, c, a, r, dist, shape, quality) - (1 - risk);
    let lo = 1e-9, hi = 2;
    while (f(hi) < 0) { hi *= 2; if (hi > 1e7) throw new Error("No finite ratio meets this producer's risk"); }
    for (let i = 0; i < 200; i++) { const m = (lo + hi) / 2; if (f(m) < 0) lo = m; else hi = m; }
    return (lo + hi) / 2;
  }

  // ---------- reliability
  const reliability = (t, dist, scale, shape) => 1 - DISTS[dist].cdf(t / scale, shape);
  function hazard(t, dist, scale, shape) {
    const h = 1e-6 * Math.max(t, scale);
    const R = reliability(t, dist, scale, shape);
    const f = (reliability(Math.max(t - h, 0), dist, scale, shape) - reliability(t + h, dist, scale, shape)) / (t - Math.max(t - h, 0) + h);
    return f / R;
  }
  const mttf = (dist, scale, shape) => scale * DISTS[dist].mean(shape);
  function kOutOfN(k, rs) {
    let d = [1];
    for (const r of rs) { const nd = new Array(d.length + 1).fill(0); d.forEach((v, j) => { nd[j] += v * (1 - r); nd[j + 1] += v * r; }); d = nd; }
    return d.slice(k).reduce((s, v) => s + v, 0);
  }

  const QR = { lgamma, gammaP, normCdf, digamma, binomCdf, poissonCdf, pa, designSinglePlan, aoq, aoql, ati,
    DISTS, failureProb, minSampleSize, ocLife, minRatio, reliability, hazard, mttf, kOutOfN };
  if (typeof module !== "undefined" && module.exports) module.exports = QR; else root.QR = QR;
})(typeof window !== "undefined" ? window : globalThis);
