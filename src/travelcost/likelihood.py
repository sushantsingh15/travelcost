"""Log-likelihoods of the count models, with their first derivatives.

mu = exp(x'b) is the expected number of trips in the whole population.

Families
--------
poisson : variance mu.
negbin  : one alpha for everyone (NB2). Variance mu + alpha * mu**2.
negbin1 : alpha_i = alpha / mu_i (NB1). Variance mu * (1 + alpha). This is the
          restriction that Englin and Shonkwiler (1995) used.

Sampling plans
--------------
household : everyone can be sampled, zeros included.
truncated : only people with one trip or more are in the data.
onsite    : people are met at the site, so frequent visitors are met more
            often. The density is f(y) * y / mu (Shaw 1988; Englin and
            Shonkwiler 1995).
"""

from __future__ import annotations

import numpy as np
from scipy.special import digamma, gammaln

SAMPLING = ("household", "truncated", "onsite")
FAMILIES = ("poisson", "negbin", "negbin1")


def loglike_terms(y, eta, log_alpha, sampling, family="negbin"):
    """Return log-likelihood, d/d eta and d/d log(alpha) for each row.

    ``log_alpha`` is None for the Poisson model, whatever ``family`` says.
    """
    mu = np.exp(eta)
    if log_alpha is None:
        ll = y * eta - mu - gammaln(y + 1)
        d_eta = y - mu
        d_a = None
        log_p0 = -mu
        dp0_eta = -mu
        dp0_a = None
    elif family == "negbin1":
        a = np.exp(log_alpha)
        r = mu / a
        log1 = np.log1p(a)
        tilt = r * (digamma(y + r) - digamma(r) - log1)
        ll = gammaln(y + r) - gammaln(r) - gammaln(y + 1) + y * (log_alpha - log1) - r * log1
        d_eta = tilt
        d_a = -tilt + (y - mu) / (1 + a)
        log_p0 = -r * log1
        dp0_eta = log_p0
        dp0_a = r * log1 - mu / (1 + a)
    else:
        a = np.exp(log_alpha)
        r = 1.0 / a
        am = a * mu
        log1 = np.log1p(am)
        ll = gammaln(y + r) - gammaln(r) - gammaln(y + 1) + y * (log_alpha + eta - log1) - r * log1
        d_eta = (y - mu) / (1 + am)
        d_a = r * (log1 - digamma(y + r) + digamma(r)) + (y - mu) / (1 + am)
        log_p0 = -r * log1
        dp0_eta = -mu / (1 + am)
        dp0_a = r * log1 - mu / (1 + am)

    if sampling == "truncated":
        ll = ll - np.log(-np.expm1(log_p0))
        odds = 1.0 / np.expm1(-log_p0)  # P0 / (1 - P0)
        d_eta = d_eta + odds * dp0_eta
        if d_a is not None:
            d_a = d_a + odds * dp0_a
    elif sampling == "onsite":
        ll = ll + np.log(y) - eta
        d_eta = d_eta - 1.0
    return ll, d_eta, d_a


def sample_mean(eta, log_alpha, sampling, family="negbin"):
    """Expected trips of a person *in the sample* under each sampling plan."""
    mu = np.exp(eta)
    a = 0.0 if log_alpha is None else np.exp(log_alpha)
    if family == "negbin1":
        a = a / mu
    if sampling == "household":
        return mu
    if sampling == "truncated":
        log_p0 = -mu if log_alpha is None else -np.log1p(a * mu) / a
        return mu / -np.expm1(log_p0)
    return 1.0 + mu * (1.0 + a)
