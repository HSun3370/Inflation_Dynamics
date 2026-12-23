"""High-precision reference BEGE log density, independent of every evaluator under test.

The BEGE innovation is

    u = sigma_p (Gamma(p,1) - p) - sigma_n (Gamma(n,1) - n).

Write A = sigma_p Gamma(p,1) and B = sigma_n Gamma(n,1), so that
d = u + p sigma_p - n sigma_n = A - B. For d >= 0,

    f(d) = int_0^inf f_A(d + b) f_B(b) db,

and for d < 0 the roles of A and B swap. ``reference_logpdf`` evaluates
this convolution integral with mpmath tanh-sinh quadrature in 40-digit
arithmetic, splitting the half line at the integrand's mode and at multiples
of its curvature width. It uses no confluent hypergeometric function, so it
does not share code or numerical method with any evaluator under test.

``hyperu_logpdf`` is a second, algorithmically different check: the closed
form with mpmath.hyperu at high precision and a very large term budget.
"""

from __future__ import annotations

import math

import mpmath as mp
import numpy as np

REFERENCE_DPS = 40


def _breakpoints(dd, k1, s1, k2, s2):
    """Subinterval breakpoints for int_0^inf g(b) db.

    log g(b) = (k1-1) log(dd+b) - (dd+b)/s1 + (k2-1) log b - b/s2.
    """
    lam = 1 / s1 + 1 / s2
    pts = {mp.mpf(0)}
    # Stationary points: lam b^2 + (lam dd - k1 - k2 + 2) b - (k2-1) dd = 0.
    bq = lam * dd - k1 - k2 + 2
    cq = -(k2 - 1) * dd
    disc = bq * bq - 4 * lam * cq
    roots = []
    if disc >= 0:
        sq = mp.sqrt(disc)
        for r in ((-bq + sq) / (2 * lam), (-bq - sq) / (2 * lam)):
            if r > 0:
                roots.append(r)
    for r in roots:
        # curvature width at the stationary point
        second = -(k1 - 1) / (dd + r) ** 2 - (k2 - 1) / r**2
        w = 1 / mp.sqrt(abs(second)) if second != 0 else r
        w = min(w, r) if w > 0 else r
        pts.add(r)
        for k in (0.5, 1, 2, 4, 8, 16, 32, 64):
            if r - k * w > 0:
                pts.add(r - k * w)
            pts.add(r + k * w)
    # Generic scale breakpoints so that the far tail and the region near zero
    # are always resolved, whatever the shape of the integrand.
    scales = [s2, s2 * k2, s1 * k1, s1, dd if dd > 0 else s2]
    for sc in scales:
        if sc > 0:
            for m in (1e-6, 1e-3, 1e-1, 1, 10, 100):
                pts.add(sc * m)
    pts = sorted(pts)
    return pts + [mp.inf]


def mp_logpdf(x, p, n, sp, sn):
    """Reference log density for mpmath arguments, at the working precision.

    Returns ``(log_density, relative_quadrature_error)`` as mpf values.
    """
    d = x + p * sp - n * sn
    if d >= 0:
        k1, s1, k2, s2, dd = p, sp, n, sn, d
    else:
        k1, s1, k2, s2, dd = n, sn, p, sp, -d
    const = -mp.loggamma(k1) - k1 * mp.log(s1) - mp.loggamma(k2) - k2 * mp.log(s2)

    def logg(b):
        return (k1 - 1) * mp.log(dd + b) - (dd + b) / s1 + (k2 - 1) * mp.log(b) - b / s2

    pts = _breakpoints(dd, k1, s1, k2, s2)
    # normalize by the largest log integrand value on interior breakpoints
    interior = [b for b in pts[1:-1]]
    peak = max(logg(b) for b in interior)

    def g(b):
        if b == 0:
            return mp.mpf(0) if k2 >= 1 else mp.inf
        return mp.exp(logg(b) - peak)

    if k2 < 1:
        # The factor b**(k2-1) is singular at zero. On the first
        # subinterval substitute y = b**k2, so that
        # int_0^b1 b**(k2-1) h(b) db = (1/k2) int_0^(b1**k2) h(y**(1/k2)) dy
        # with a bounded integrand (exact change of variables).
        b1 = pts[1]

        def logh(b):
            return (k1 - 1) * mp.log(dd + b) - (dd + b) / s1 - b / s2

        def g_first(y):
            return mp.exp(logh(y ** (1 / k2)) - peak) / k2

        first, err_first = mp.quad(g_first, [0, b1**k2], error=True, maxdegree=10)
        rest, err_rest = mp.quad(g, pts[1:], error=True, maxdegree=10)
        val, err = first + rest, err_first + err_rest
    else:
        val, err = mp.quad(g, pts, error=True, maxdegree=10)
    return const + peak + mp.log(val), err / val


def reference_logpdf_scalar(x, p, n, sigma_p, sigma_n, dps=REFERENCE_DPS, return_error=False):
    with mp.workdps(dps):
        out, rel = mp_logpdf(*(mp.mpf(float(v)) for v in (x, p, n, sigma_p, sigma_n)))
        if return_error:
            return float(out), float(rel)
        return float(out)


def reference_logpdf(x, p, n, sigma_p, sigma_n, dps=REFERENCE_DPS, return_error=False):
    x, p, n = np.broadcast_arrays(
        np.atleast_1d(np.asarray(x, float)), np.asarray(p, float), np.asarray(n, float)
    )
    out = np.empty(x.shape)
    rel = np.empty(x.shape)
    for idx in np.ndindex(x.shape):
        out[idx], rel[idx] = reference_logpdf_scalar(
            x[idx], p[idx], n[idx], sigma_p, sigma_n, dps=dps, return_error=True
        )
    if return_error:
        return out, rel
    return out


def hyperu_logpdf_scalar(x, p, n, sigma_p, sigma_n, dps=50, maxterms=10**6):
    """Closed form with mpmath.hyperu at high precision (algorithmic cross-check)."""
    with mp.workdps(dps):
        x = mp.mpf(float(x))
        p = mp.mpf(float(p))
        n = mp.mpf(float(n))
        sp = mp.mpf(float(sigma_p))
        sn = mp.mpf(float(sigma_n))
        lam = 1 / sp + 1 / sn
        d = x + p * sp - n * sn
        if d > 0:
            u = mp.hyperu(n, p + n, lam * d, maxterms=maxterms)
            out = -d / sp + (p + n - 1) * mp.log(d) + mp.log(u) - mp.loggamma(p) - p * mp.log(sp) - n * mp.log(sn)
        else:
            q = -d
            u = mp.hyperu(p, p + n, lam * q, maxterms=maxterms)
            out = -q / sn + (p + n - 1) * mp.log(q) + mp.log(u) - mp.loggamma(n) - p * mp.log(sp) - n * mp.log(sn)
        return float(out)


def hyperu_logpdf(x, p, n, sigma_p, sigma_n, **kw):
    x, p, n = np.broadcast_arrays(
        np.atleast_1d(np.asarray(x, float)), np.asarray(p, float), np.asarray(n, float)
    )
    out = np.empty(x.shape)
    for idx in np.ndindex(x.shape):
        try:
            out[idx] = hyperu_logpdf_scalar(x[idx], p[idx], n[idx], sigma_p, sigma_n, **kw)
        except Exception:  # noqa: BLE001 - a failed cross-check is recorded as NaN
            out[idx] = math.nan
    return out
