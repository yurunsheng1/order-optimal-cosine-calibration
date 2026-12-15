"""Global correlation projection via a unit-row factorization."""

import numpy as np


def rowsq(a):
    return np.einsum("ij,ij->i", a, a)


def init(u, extra=8):
    # Relax diag(H)=1 to trace(H)=n for a spectral initialization.
    w, v = np.linalg.eigh(u.T @ u)
    w = w[::-1].copy()
    shift = np.max((np.cumsum(w, dtype=float) - len(u)) / np.arange(1, len(w) + 1))
    r = int((w > shift).sum())
    a = min(r + extra, int((w > 0).sum()), len(u))
    val = np.maximum(w[:a] - shift, shift * 0.01)
    f = u @ (v[:, -a:][:, ::-1] * np.sqrt(val / w[:a])).astype(u.dtype)
    f /= np.sqrt(rowsq(f))[:, None]
    return f


def update(u, f, alpha=0.7, prox=0.0):
    # Diagonalize F'F, then solve (F'F + lambda_i I)y_i = (UU'F)_i
    # with a separate scalar multiplier enforcing each row norm.
    c = f.T @ f
    w, v = np.linalg.eigh(c)
    x = f @ v
    p = u.T @ x
    g = u @ p
    obj = (0.5 * np.sum(w * w, dtype=float) - np.sum(p * p, dtype=float)) / len(f) ** 2
    if prox:
        # Add beta*||Y-X||^2/2 to stabilize the preconditioned update.
        # The fixed-point equation is unchanged.
        beta = prox * len(f)
        g += beta * x
        w += beta
    lam = np.maximum(
        np.einsum("ij,ij->i", g, x) - np.einsum("ij,j,ij->i", x, w, x), 0.0
    )
    # Newton on reciprocal norm; positive clipping stabilizes early iterates.
    for _ in range(6):
        d = 1 / (w + lam[:, None] + 1e-6)
        y = g * d
        norm = np.sqrt(rowsq(y))
        div = np.einsum("ij,ij,ij->i", y, y, d)
        lam = np.maximum(lam + (norm - 1) * norm**2 / np.maximum(div, 1e-24), 1e-5)
    y = g / (w + lam[:, None])
    z = x * (1 - alpha) + alpha * y
    z /= np.sqrt(rowsq(z))[:, None]
    return z, obj


def unit(x):
    norms = np.sqrt(rowsq(x))
    if np.any(norms == 0) or not np.isfinite(norms).all():
        raise ValueError("Each observed feature vector needs a finite positive norm.")
    return x / norms[:, None]


def projection(x, m, steps=10):
    """Return the unit-row factor for centered features x and observation mask m."""
    x, m = np.asarray(x), np.asarray(m, dtype=bool)
    if x.ndim != 2 or x.shape != m.shape or not x.size:
        raise ValueError("Expected nonempty feature and mask arrays of shape (n, d).")
    u = unit(np.multiply(x, m, dtype="f")) / np.sqrt(np.float32(m.mean()))
    f = init(u, extra=24)
    for _ in range(steps):
        f, _ = update(u, f)
    return f
