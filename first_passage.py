"""Finite-threshold crossing of renewal shot noise with Erlang-2 marks.

The signal starts empty at a renewal epoch. Use x = mark_rate * threshold
and a Laplace exponent u for the dimensionless overshoot. The physical
decay rate gamma and time discount s use the same time unit as the gaps.
The input log_wait_laplace(t) must accept a nonnegative NumPy array t.
"""

import math

import numpy as np
from scipy.special import gammaln, logsumexp


def _cutoff(x, tol):
    if not np.isfinite(x) or x <= 0 or not 0 < tol < 1:
        raise ValueError("Use a finite positive threshold and 0 < tol < 1")
    # Bound the omitted positive minors by 2 exp(5x/2) P(Pois(2x)>=M).
    log_twice = math.log(2) + math.log(x)
    count = max(2, math.ceil(2 * x))
    while math.log(2) + x/2 + count * (1 + log_twice-math.log(count)) > math.log(tol):
        count = math.ceil(1.2 * count) + 1
    return count


def _sample_clock(log_wait_laplace, gamma, s, z, count):
    if not np.isfinite(gamma) or not np.isfinite(s) or gamma < 0 or s < 0 or not 0 < z <= 1:
        raise ValueError("Use gamma,s >= 0 and 0 < z <= 1")
    indices = np.arange(count + 1)
    logs = np.asarray(log_wait_laplace(s + gamma * indices), dtype=float)
    if logs.shape != indices.shape or np.any(np.isnan(logs)) or np.any(logs > 0):
        raise ValueError("log_wait_laplace must return the log transform at every argument")
    return logs + math.log(z)


def _basis_logs(c):
    """Log B_n and log(B_(n+1)-B_n) for the solution B_0=0, B_1=1."""
    log_b = np.empty(len(c))
    log_delta = np.empty(len(c))
    log_b[0], log_delta[0] = -np.inf, 0.
    level, ratio = 0., 1.
    for n in range(1, len(c)):
        log_b[n] = level
        log_delta[n] = level + math.log(ratio)
        level += math.log1p(ratio)
        ratio = (ratio + c[n]) / (1 + ratio)
    return log_b, log_delta


def _minor_sum(x, log_c, powers):
    """Log G(x), evaluated using only nonnegative determinants of coefficient rows."""
    c = np.exp(log_c)
    count = len(c) - 1
    indices = np.arange(count + 1)
    products = np.zeros(count + 1)
    with np.errstate(divide="ignore"):
        products[2:] = np.cumsum(np.log(-np.expm1(log_c[1:-1])))
    lower_weight = products + powers
    # For each lower index n, start its solution at B_[n,n+1]=1, ratio=1.
    bridge = np.zeros(count + 1)
    ratio = np.ones(count + 1)
    columns = []
    for j in range(2, count + 1):
        active = slice(1, j)
        terms = lower_weight[active] + bridge[active] + np.log(j - indices[active])
        columns.append(powers[j] - math.log(x) + logsumexp(terms))
        bridge[active] += np.log1p(ratio[active])
        ratio[active] = (ratio[active] + c[j]) / (1 + ratio[active])
    return float(logsumexp(columns))


def _series(x, gamma, log_wait_laplace, s, z, tol):
    count = _cutoff(x, tol)
    logs = _sample_clock(log_wait_laplace, gamma, s, z, count)
    indices = np.arange(count+1)
    powers = indices * math.log(x) - gammaln(indices+1.)
    b, delta = _basis_logs(np.exp(logs))
    log_b = float(logsumexp(b + powers))
    log_delta = float(logsumexp(delta + powers))
    log_derivative = float(np.logaddexp(log_b, log_delta))
    log_ratio = _minor_sum(x, logs, powers) - log_derivative
    return logs[0], log_b-log_derivative, log_delta-log_derivative, log_ratio


def joint_transform(x, gamma, log_wait_laplace, s=0., z=1., u=0.,
                    *, tol=1e-13, logarithm=False):
    """Return E[exp(-s T) z^K exp(-u O)] or its natural logarithm.

    T is physical passage time, K is arrival count, and O is overshoot
    in units of one exponential component's mean. The finite sums cost
    O(M^2) operations and O(M) memory for the documented series cutoff M.
    """
    if not np.isfinite(u) or u < 0 or not 0 <= z <= 1:
        raise ValueError("Use finite u >= 0 and 0 <= z <= 1")
    if z == 0:
        return -np.inf if logarithm else 0.
    lc, log_one, log_two, ratio = _series(x, gamma, log_wait_laplace, s, z, tol)
    with np.errstate(divide="ignore"):
        log_deficit = np.log(-np.expm1(lc))
    log_mass = lc - np.logaddexp(0., log_deficit + ratio)
    result = log_mass
    if u > 0:
        log_alpha = -math.log1p(u)
        result += np.logaddexp(log_one+log_alpha, log_two+2*log_alpha)
    return float(result if logarithm else np.exp(result))


def mean_count(x, gamma, log_wait_laplace, *, tol=1e-13, logarithm=False):
    """Return E[K]. Multiply by the mean gap to obtain E[T] when finite."""
    _, _, _, ratio = _series(x, gamma, log_wait_laplace, 0., 1., tol)
    result = np.logaddexp(0., ratio)
    return float(result if logarithm else np.exp(result))


def overshoot_weights(thresholds, gamma, log_wait_laplace, *, tol=1e-13):
    """Return the two-phase overshoot weight at each positive threshold.

    One coefficient sweep suffices for all thresholds, without computing
    passage times that may be exponentially large.
    """
    levels = np.asarray(thresholds, dtype=float)
    if levels.ndim != 1 or levels.size == 0 or np.any(levels <= 0):
        raise ValueError("Supply a nonempty vector of positive thresholds")
    count = _cutoff(np.max(levels), tol)
    logs = _sample_clock(log_wait_laplace, gamma, 0., 1., count)
    b, delta = _basis_logs(np.exp(logs))
    indices = np.arange(count+1)
    factorial = gammaln(indices+1.)
    results = []
    for x in levels:
        powers = indices * math.log(x) - factorial
        log_b = logsumexp(b + powers)
        log_d = logsumexp(delta + powers)
        results.append(np.exp(log_d - np.logaddexp(log_b, log_d)))
    return np.array(results)
