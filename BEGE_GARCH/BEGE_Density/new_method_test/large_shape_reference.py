"""Independent high-precision BEGE reference (used by test_large_shapes.py): direct gamma convolution in mpmath.

X = sigma_p (G_p - p) - sigma_n (G_n - n), G_p ~ Gamma(p, 1), G_n ~ Gamma(n, 1).
f(x) = int g_n(y) (1/sigma_p) g_p(G(y)) dy,  G(y) = p + (x - n sigma_n + sigma_n y) / sigma_p.

The integration variable is s = y - lower, where lower is the end of the
support (y = 0 or G = 0), and both gamma arguments are formed from s without
subtracting nearly equal numbers, so mass arbitrarily close to the singular
endpoint is resolved.  On the first piece the endpoint factor s^(alpha-1)
(alpha < 1 possible) is removed by v = s^alpha.  All arithmetic uses `dps`
digits.
"""
import mpmath as mp


def ref_logpdf(x, p, n, sp, sn, dps=60):
    with mp.workdps(dps):
        x, p, n, sp, sn = (mp.mpf(v) for v in (x, p, n, sp, sn))
        lg_n, lg_p = mp.loggamma(n), mp.loggamma(p)
        log_sp = mp.log(sp)
        ratio = sn / sp
        shift = x - n * sn
        g_zero_y = -(shift + p * sp) / sn  # y where G = 0
        if g_zero_y > 0:
            lower, alpha, g_at_lower = g_zero_y, p, mp.mpf(0)
        else:
            lower, alpha, g_at_lower = mp.mpf(0), n, p + shift / sp

        def log_integrand(s):
            if s <= 0:
                return mp.ninf
            y = lower + s if lower > 0 else s
            g = g_at_lower + ratio * s if g_at_lower > 0 else ratio * s
            if y <= 0 or g <= 0:
                return mp.ninf
            return ((n - 1) * mp.log(y) - y - lg_n
                    + (p - 1) * mp.log(g) - g - lg_p - log_sp)

        pts = set()
        for c, w in ((n, mp.sqrt(n) + 1), (-shift / sn, sp * mp.sqrt(p) / sn + sp / sn)):
            for k in (-60, -30, -15, -8, -4, -2, -1, 0, 1, 2, 4, 8, 15, 30, 60):
                v = c + k * w - lower
                if v > 0:
                    pts.add(v)
        pts = sorted(pts) or [mp.mpf(1)]
        first = pts[0]

        def head_log(v):  # s = v^(1/alpha); integrand times ds/dv
            s = v ** (1 / alpha)
            return log_integrand(s) - (alpha - 1) * mp.log(s) - mp.log(alpha)

        anchor = max([log_integrand(v) for v in pts]
                     + [head_log(first ** alpha * mp.mpf(10) ** -k) for k in (0, 1, 3, 10)])
        if anchor == mp.ninf:
            return float("-inf")

        def head(v):
            if v <= 0:
                return mp.e ** (head_log(mp.mpf(10) ** (-dps)) - anchor)
            val = head_log(v)
            return mp.e ** (val - anchor) if val != mp.ninf else mp.mpf(0)

        def body(s):
            val = log_integrand(s)
            return mp.e ** (val - anchor) if val != mp.ninf else mp.mpf(0)

        total = mp.quad(head, [0, first ** alpha], maxdegree=12)
        total += mp.quad(body, pts + [mp.inf], maxdegree=12)
        return float(anchor + mp.log(total))
