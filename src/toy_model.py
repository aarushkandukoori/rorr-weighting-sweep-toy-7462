"""Toy model on synthetic data: what a residuals-on-residuals regression
(RORR) averages when a continuous treatment has one nonlinear
dose-response curve shared by every unit.

Inspired by Lal et al., Estimating Representative Causal Effects with
Double Machine Learning (arXiv:2506.07462). This is a toy illustration
only. Every design choice here (the curve, the covariate, the noise
shapes, the grids, the sample sizes) is the toy's own. It uses only the
Python standard library, so numpy is not needed.
"""

import math
import random
from statistics import NormalDist

S0 = 0.4          # sd of the treatment noise at x = 0.5
OUTCOME_SD = 0.3  # sd of the outcome noise


def f(t):
    """Dose-response curve shared by every unit (saturating)."""
    return 2.0 * math.tanh(t)


def f_prime(t):
    """Slope of the shared dose-response curve."""
    th = math.tanh(t)
    return 2.0 * (1.0 - th * th)


def h(x):
    """E[T given X = x]. Units with larger x sit on the flatter part of f."""
    return 2.0 * x - 0.5


def g(x):
    """Direct effect of the covariate on the outcome (confounding)."""
    return math.sin(3.0 * x)


def sigma(x, c):
    """sd of T given X = x. c above 0 puts more treatment noise on high x."""
    return S0 * math.exp(c * (x - 0.5))


def noise_grid(kind, k):
    """Equal-weight quantile grid of k standardized noise values.

    kind "gauss" is the standard normal. kind "skew" is a centered
    exponential (right skewed). The grid is re-standardized so that it
    has mean 0 and variance 1 exactly.
    """
    us = [(i + 0.5) / k for i in range(k)]
    if kind == "gauss":
        nd = NormalDist()
        z = [nd.inv_cdf(u) for u in us]
    else:
        z = [-math.log(1.0 - u) - 1.0 for u in us]
    m = sum(z) / k
    sd = math.sqrt(sum((a - m) ** 2 for a in z) / k)
    return [(a - m) / sd for a in z]


def population(c, z, nx=150):
    """Population values by numerical integration over x and the noise.

    X is uniform on (0, 1). T = h(X) + sigma(X, c) * noise.
    Returns a dict with
      acd  : average causal derivative, E[f'(T)]
      rorr : RORR limit with oracle nuisances,
             E[Cov(f(T), T given X)] / E[Var(T given X)]
      vw   : conditional variance weighted average of E[f'(T) given X]
    The gap rorr - acd splits into a weighting part (vw - acd) and an
    evaluation point part (rorr - vw).
    """
    k = len(z)
    s_cov = s_var = s_vw = s_acd = 0.0
    for i in range(nx):
        x = (i + 0.5) / nx
        mu, s = h(x), sigma(x, c)
        # Cov(f(T), T given x) = E[f(mu + s Z) * s Z], since mean(Z) = 0
        cov = sum(f(mu + s * a) * a for a in z) * s / k
        slope = sum(f_prime(mu + s * a) for a in z) / k
        var = s * s
        s_cov += cov
        s_var += var
        s_vw += var * slope
        s_acd += slope
    return {"acd": s_acd / nx, "rorr": s_cov / s_var, "vw": s_vw / s_var}


def draw_sample(c, kind, n, seed):
    """Draw n synthetic units (x, t, y).

    The same seed gives the same base draws for every c, so the sweep
    uses common random numbers and the curve is smooth.
    """
    rng = random.Random(seed)
    xs, ts, ys = [], [], []
    for _ in range(n):
        x = rng.random()
        if kind == "gauss":
            e = rng.gauss(0.0, 1.0)
        else:
            e = rng.expovariate(1.0) - 1.0
        out_noise = rng.gauss(0.0, OUTCOME_SD)
        t = h(x) + sigma(x, c) * e
        xs.append(x)
        ts.append(t)
        ys.append(f(t) + g(x) + out_noise)
    return xs, ts, ys


def fit_binned_linear(xs, vs, nbins):
    """Least-squares line inside each of nbins equal-width bins of x."""
    acc = [[0.0] * 5 for _ in range(nbins)]
    for x, v in zip(xs, vs):
        a = acc[min(int(x * nbins), nbins - 1)]
        a[0] += 1.0
        a[1] += x
        a[2] += v
        a[3] += x * x
        a[4] += x * v
    coefs = []
    for n, sx, sv, sxx, sxv in acc:
        den = n * sxx - sx * sx
        b = (n * sxv - sx * sv) / den if den > 1e-12 else 0.0
        a0 = (sv - b * sx) / n if n > 0 else 0.0
        coefs.append((a0, b))
    return coefs


def predict_binned(coefs, x):
    """Evaluate the binned linear fit at x."""
    a0, b = coefs[min(int(x * len(coefs)), len(coefs) - 1)]
    return a0 + b * x


def cross_fit_rorr(xs, ts, ys, nbins=20):
    """Two-fold cross-fitted residuals-on-residuals slope.

    Nuisances E[T given X] and E[Y given X] are binned linear fits
    learned on the other fold.
    """
    n = len(xs)
    folds = [[i for i in range(n) if i % 2 == r] for r in (0, 1)]
    num = den = 0.0
    for r in (0, 1):
        train, test = folds[1 - r], folds[r]
        tx = [xs[i] for i in train]
        coef_t = fit_binned_linear(tx, [ts[i] for i in train], nbins)
        coef_y = fit_binned_linear(tx, [ys[i] for i in train], nbins)
        for i in test:
            t_res = ts[i] - predict_binned(coef_t, xs[i])
            y_res = ys[i] - predict_binned(coef_y, xs[i])
            num += t_res * y_res
            den += t_res * t_res
    return num / den


def simulate_gap(c, kind, n, seed, nbins=20):
    """Cross-fitted RORR slope minus the in-sample ACD, mean of f'(t_i)."""
    xs, ts, ys = draw_sample(c, kind, n, seed)
    acd_in_sample = sum(f_prime(t) for t in ts) / n
    return cross_fit_rorr(xs, ts, ys, nbins) - acd_in_sample
