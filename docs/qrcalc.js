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
  const logNormSfPos = (t) => Math.log(0.5) + logGammaQ(0.5, t * t / 2);   // log Φ(−t) for t ≥ 0, no cancellation

  function logGammaQ(a, x) {                 // log of the regularized upper incomplete gamma
    if (x < a + 1) return Math.log1p(-gammaP(a, x));
    let b = x + 1 - a, c = 1e300, d = 1 / b, h = d;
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
    return -x + a * Math.log(x) - lgamma(a) + Math.log(h);
  }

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

  // ---------- lifetime distributions (unit scale), matching the Python package
  function normQuantile(p) {                 // Acklam's algorithm + one Halley refinement
    if (p <= 0) return -Infinity;
    if (p >= 1) return Infinity;
    const a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239];
    const b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572];
    const c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
    const d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416];
    let x;
    if (p < 0.02425) { const q = Math.sqrt(-2 * Math.log(p)); x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    else if (p > 1 - 0.02425) { const q = Math.sqrt(-2 * Math.log(1 - p)); x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    else { const q = p - 0.5, r = q * q; x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1); }
    const e = normCdf(x) - p, u = e * Math.sqrt(2 * Math.PI) * Math.exp(x * x / 2);
    return x - u / (1 + x * u / 2);
  }
  const beta = (x, y) => Math.exp(lgamma(x) + lgamma(y) - lgamma(x + y));

  // ∫0^1 f(u, 1-u) du by tanh-sinh quadrature (handles endpoint singularities of quantile functions)
  function tanhSinh(f) {
    let prev = NaN;
    for (let level = 1; level <= 8; level++) {
      const h = 1 / (1 << level);
      let sum = 0;
      for (let t = -4.5; t <= 4.5 + 1e-12; t += h) {
        const z = (Math.PI / 2) * Math.sinh(t);
        const u = 1 / (1 + Math.exp(-2 * z)), w = 1 / (1 + Math.exp(2 * z));
        const ez = Math.exp(-2 * Math.abs(z));
        const sech2 = 4 * ez / ((1 + ez) * (1 + ez));
        const wt = 0.5 * sech2 * (Math.PI / 2) * Math.cosh(t);
        if (wt < 1e-300 || u <= 0 || w <= 0) continue;
        const v = f(u, w);
        if (isFinite(v)) sum += v * wt;
      }
      const res = sum * h;
      if (Math.abs(res - prev) <= 1e-13 * Math.abs(res)) return res;
      prev = res;
    }
    return prev;
  }
  const oneMinusPow = (w, inv) => -Math.expm1(Math.log1p(-w) * inv);   // 1 - u^inv with u = 1 - w, accurate near u = 1
  const ewQuantile = (u, w, a, c) => Math.pow(-Math.log(oneMinusPow(w, 1 / a)), 1 / c);
  const moS = (w, g) => w / (g + w * (1 - g));                            // base survival at the MO quantile
  const bsQuantileFromSurvival = (S, g) => { const z = -normQuantile(S), y = g * z / 2; return Math.pow(y + Math.sqrt(y * y + 1), 2); };
  const bsSf = (x, g) => normCdf(-(Math.sqrt(x) - 1 / Math.sqrt(x)) / g);
  const mo = (g, S0) => g * S0 / (1 - (1 - g) * S0);
  const INF = Infinity;

  const DISTS = {
    "exponential": { label: "Exponential", shapes: [], cdf: (x) => -Math.expm1(-x), mean: () => 1 },
    "weibull": { label: "Weibull", shapes: ["β"], cdf: (x, [b]) => -Math.expm1(-Math.pow(x, b)), mean: ([b]) => gamma(1 + 1 / b) },
    "rayleigh": { label: "Rayleigh", shapes: [], cdf: (x) => -Math.expm1(-x * x / 2), mean: () => Math.sqrt(Math.PI / 2) },
    "gamma": { label: "Gamma", shapes: ["k"], cdf: (x, [k]) => gammaP(k, x), mean: ([k]) => k },
    "lognormal": { label: "Log-normal", shapes: ["σ"], cdf: (x, [s]) => normCdf(Math.log(x) / s), mean: ([s]) => Math.exp(s * s / 2), median: () => 1 },
    "loglogistic": { label: "Log-logistic", shapes: ["β"], cdf: (x, [b]) => 1 / (1 + Math.pow(x, -b)), mean: ([b]) => b > 1 ? (Math.PI / b) / Math.sin(Math.PI / b) : INF, median: () => 1 },
    "birnbaum-saunders": { label: "Birnbaum–Saunders", shapes: ["γ"], cdf: (x, [g]) => 1 - bsSf(x, g), mean: ([g]) => 1 + g * g / 2, median: () => 1 },
    "generalized-exponential": { label: "Generalized exponential", shapes: ["α"], cdf: (x, [a]) => Math.pow(-Math.expm1(-x), a), mean: ([a]) => digamma(a + 1) - digamma(1) },
    "half-normal": { label: "Half-normal", shapes: [], cdf: (x) => 2 * normCdf(x) - 1, mean: () => Math.sqrt(2 / Math.PI) },
    "inverse-rayleigh": { label: "Inverse Rayleigh", shapes: [], cdf: (x) => Math.exp(-1 / (x * x)), mean: () => Math.sqrt(Math.PI) },
    "inverse-weibull": { label: "Inverse Weibull (Fréchet)", shapes: ["β"], cdf: (x, [b]) => Math.exp(-Math.pow(x, -b)), mean: ([b]) => b > 1 ? gamma(1 - 1 / b) : INF },
    "lomax": { label: "Lomax (Pareto II)", shapes: ["α"], cdf: (x, [a]) => -Math.expm1(-a * Math.log1p(x)), mean: ([a]) => a > 1 ? 1 / (a - 1) : INF },
    "burr-xii": { label: "Burr XII (power Lomax)", shapes: ["c", "k"], cdf: (x, [c, k]) => -Math.expm1(-k * Math.log1p(Math.pow(x, c))), mean: ([c, k]) => c * k > 1 ? k * beta(k - 1 / c, 1 + 1 / c) : INF },
    "generalized-rayleigh": { label: "Generalized Rayleigh (Burr X)", shapes: ["α"], cdf: (x, [a]) => Math.pow(-Math.expm1(-x * x), a), quantile: (u, w, [a]) => ewQuantile(u, w, a, 2) },
    "exponentiated-weibull": { label: "Exponentiated Weibull", shapes: ["α", "β"], cdf: (x, [a, b]) => Math.pow(-Math.expm1(-Math.pow(x, b)), a), quantile: (u, w, [a, b]) => ewQuantile(u, w, a, b) },
    "exponentiated-loglogistic": { label: "Exponentiated log-logistic (Dagum)", shapes: ["β", "θ"], cdf: (x, [b, t]) => Math.pow(1 / (1 + Math.pow(x, -b)), t), mean: ([b, t]) => b > 1 ? t * beta(t + 1 / b, 1 - 1 / b) : INF },
    "mo-exponential": { label: "Marshall–Olkin extended exponential", shapes: ["γ"], cdf: (x, [g]) => 1 - mo(g, Math.exp(-x)), mean: ([g]) => Math.abs(g - 1) < 1e-12 ? 1 : -g * Math.log(g) / (1 - g) },
    "mo-lomax": { label: "Marshall–Olkin extended Lomax", shapes: ["α", "γ"], cdf: (x, [a, g]) => 1 - mo(g, Math.exp(-a * Math.log1p(x))), quantile: (u, w, [a, g]) => Math.pow(moS(w, g), -1 / a) - 1, finiteMean: ([a]) => a > 1 },
    "mo-birnbaum-saunders": { label: "Marshall–Olkin Birnbaum–Saunders", shapes: ["γ (BS)", "δ (MO)"], cdf: (x, [b, g]) => 1 - mo(g, bsSf(x, b)), quantile: (u, w, [b, g]) => bsQuantileFromSurvival(moS(w, g), b) },
    "lindley": { label: "Lindley", shapes: ["θ"], cdf: (x, [t]) => 1 - (1 + t + t * x) / (1 + t) * Math.exp(-t * x), mean: ([t]) => (t + 2) / (t * (t + 1)) },
    "power-lindley": { label: "Power Lindley", shapes: ["α", "β"], cdf: (x, [a, b]) => { const xa = Math.pow(x, a); return 1 - (1 + b / (b + 1) * xa) * Math.exp(-b * xa); }, mean: ([a, b]) => gamma(1 + 1 / a) * Math.pow(b, -1 / a) * (1 + 1 / (a * (b + 1))) },
    "x-gamma": { label: "X-gamma", shapes: ["θ"], cdf: (x, [t]) => 1 - (1 + t + t * x + t * t * x * x / 2) / (1 + t) * Math.exp(-t * x), mean: ([t]) => (t + 3) / (t * (1 + t)) },
    "gompertz": { label: "Gompertz", shapes: ["c"], cdf: (x, [c]) => -Math.expm1(-c * Math.expm1(x)), quantile: (u, w, [c]) => Math.log1p(-Math.log(w) / c) },
    "nadarajah-haghighi": { label: "Nadarajah–Haghighi", shapes: ["α"], cdf: (x, [a]) => -Math.expm1(1 - Math.pow(1 + x, a)), quantile: (u, w, [a]) => Math.pow(1 - Math.log(w), 1 / a) - 1 },
    "chen": { label: "Chen (bathtub hazard)", shapes: ["β", "λ"], cdf: (x, [b, l]) => -Math.expm1(l * (1 - Math.exp(Math.pow(x, b)))), quantile: (u, w, [b, l]) => Math.pow(Math.log1p(-Math.log(w) / l), 1 / b) },
    "inverse-gaussian": { label: "Inverse Gaussian", shapes: ["φ = λ/μ"], cdf: (x, [f]) => { const mu = 1 / f, r = Math.sqrt(1 / x); return normCdf(r * (x / mu - 1)) + Math.exp(2 / mu + logNormSfPos(r * (x / mu + 1))); }, mean: ([f]) => 1 / f },
    "exponentiated-half-logistic": { label: "Exponentiated half-logistic", shapes: ["α"], cdf: (x, [a]) => Math.pow(-Math.expm1(-x) / (1 + Math.exp(-x)), a), quantile: (u, w, [a]) => { const om = oneMinusPow(w, 1 / a); return Math.log((2 - om) / om); } },
  };

  function invert(f, target) {
    let lo = 0, hi = 1;
    while (f(hi) < target) hi *= 2;
    for (let i = 0; i < 200; i++) { const m = (lo + hi) / 2; if (f(m) < target) lo = m; else hi = m; }
    return (lo + hi) / 2;
  }

  function shapeArray(dist, shape) {
    const d = DISTS[dist];
    if (!d) throw new Error("Unknown distribution " + dist);
    const s = shape == null ? [] : (Array.isArray(shape) ? shape.map(Number) : [Number(shape)]);
    if (s.length !== d.shapes.length) throw new Error(`${d.label} needs ${d.shapes.length} shape parameter(s)`);
    if (s.some((v) => !(v > 0) || !isFinite(v))) throw new Error("Shape parameters must be positive numbers");
    return s;
  }

  const qualityCache = new Map();
  function qualityValue(dist, shape, quality = "mean") {
    const s = shapeArray(dist, shape), key = dist + "|" + s.join(",") + "|" + quality;
    if (qualityCache.has(key)) return qualityCache.get(key);
    const d = DISTS[dist];
    let q;
    if (quality === "median") q = d.median ? d.median(s) : invert((x) => d.cdf(x, s), 0.5);
    else if (d.mean) q = d.mean(s);
    else if (d.finiteMean && !d.finiteMean(s)) q = INF;
    else q = tanhSinh((u, w) => d.quantile(u, w, s));
    if (!isFinite(q) || !(q > 0)) throw new Error(`The ${quality} is not finite for this distribution — use the median`);
    qualityCache.set(key, q);
    return q;
  }

  function failureProb(a, ratio, dist, shape, quality = "mean") {
    const s = shapeArray(dist, shape), x = a / ratio * qualityValue(dist, s, quality);
    return x <= 0 ? 0 : DISTS[dist].cdf(x, s);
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
  const reliability = (t, dist, scale, shape) => t <= 0 ? 1 : 1 - DISTS[dist].cdf(t / scale, shapeArray(dist, shape));
  function hazard(t, dist, scale, shape) {
    const h = 1e-6 * Math.max(t, scale);
    const R = reliability(t, dist, scale, shape);
    const f = (reliability(Math.max(t - h, 0), dist, scale, shape) - reliability(t + h, dist, scale, shape)) / (t - Math.max(t - h, 0) + h);
    return f / R;
  }
  function mttf(dist, scale, shape) { try { return scale * qualityValue(dist, shape, "mean"); } catch (e) { return Infinity; } }
  function kOutOfN(k, rs) {
    let d = [1];
    for (const r of rs) { const nd = new Array(d.length + 1).fill(0); d.forEach((v, j) => { nd[j] += v * (1 - r); nd[j + 1] += v * r; }); d = nd; }
    return d.slice(k).reduce((s, v) => s + v, 0);
  }

  const QR = { lgamma, gammaP, normCdf, digamma, binomCdf, poissonCdf, pa, designSinglePlan, aoq, aoql, ati,
    DISTS, failureProb, qualityValue, normQuantile, tanhSinh, minSampleSize, ocLife, minRatio, reliability, hazard, mttf, kOutOfN };
  if (typeof module !== "undefined" && module.exports) module.exports = QR; else root.QR = QR;
})(typeof window !== "undefined" ? window : globalThis);
