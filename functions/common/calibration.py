"""Maximum-likelihood fits of the calibration intercept and slope: Newton-Raphson iterations with step halving,
predicted risks bounded to 1e-6 to 1 - 1e-6 before the logit transformation."""
import numpy as np

def _ll(eta, y):
    return (y * eta - np.logaddexp(0, eta)).sum(1)

def fit_intercept(z, y, iters=200):
    """a in logit P(y) = a + z (z as offset), maximum likelihood by Newton with backtracking; returns a, converged."""
    R, n = z.shape
    a = np.zeros(R)
    L = _ll(a[:, None] + z, y)
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-(a[:, None] + z)))
        g, h = (y - mu).sum(1), np.maximum((mu * (1 - mu)).sum(1), 1e-12)
        d = g / h
        t = np.ones(R)
        for _ in range(50):
            Ln = _ll((a + t * d)[:, None] + z, y)
            bad = ~(Ln >= L - 1e-9 * np.abs(L))
            if not bad.any():
                break
            t[bad] *= 0.5
        a, L = a + t * d, Ln
        if np.max(np.abs(t * d)) < 1e-10:
            break
    mu = 1 / (1 + np.exp(-(a[:, None] + z)))
    return a, np.abs((y - mu).sum(1)) < 1e-6 * n

def fit_slope(z, y, iters=200):
    """a, b in logit P(y) = a + b z, maximum likelihood by Newton with backtracking; returns a, b, converged."""
    R, n = z.shape
    a, b = np.zeros(R), np.ones(R)
    L = _ll(a[:, None] + b[:, None] * z, y)
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-(a[:, None] + b[:, None] * z)))
        r, w = y - mu, mu * (1 - mu)
        g0, g1 = r.sum(1), (r * z).sum(1)
        h00, h01, h11 = w.sum(1), (w * z).sum(1), (w * z * z).sum(1)
        det = h00 * h11 - h01 ** 2
        det = np.where(np.abs(det) < 1e-300, 1e-300, det)
        da, db = (h11 * g0 - h01 * g1) / det, (-h01 * g0 + h00 * g1) / det
        t = np.ones(R)
        for _ in range(60):
            Ln = _ll((a + t * da)[:, None] + (b + t * db)[:, None] * z, y)
            bad = ~(Ln >= L - 1e-9 * np.abs(L))
            if not bad.any():
                break
            t[bad] *= 0.5
        a, b, L = a + t * da, b + t * db, Ln
        if np.max(np.maximum(np.abs(t * da), np.abs(t * db))) < 1e-10:
            break
    mu = 1 / (1 + np.exp(-(a[:, None] + b[:, None] * z)))
    r = y - mu
    ok = (np.abs(r.sum(1)) < 1e-6 * n) & (np.abs((r * z).sum(1)) < 1e-6 * n * np.maximum(1, np.abs(z).max(1))) & (np.abs(b) < 50)
    return a, b, ok
