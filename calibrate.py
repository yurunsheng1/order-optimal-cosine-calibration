"""Algorithm 1. Objects index rows here, so the mask has shape (n,d)."""

import numpy as np


def project(a, tol=1e-7):
    """Nearest correlation matrix via the smooth dual, solved by BFGS.

    For X = (A + diag(y))_+, minimize 0.5*||X||_F^2 - sum(y).
    Its gradient is diag(X)-1. Normalize the final PSD factor to unit rows.
    """
    n = len(a)
    eye = np.eye(n)

    def evaluate(y):
        w, v = np.linalg.eigh(a + np.diag(y))
        pos = w > 0
        z = v[:, pos] * np.sqrt(w[pos])
        return 0.5 * (w[pos] @ w[pos]) - y.sum(), (z * z).sum(1) - 1, z

    y = np.zeros(n)
    f, g, z = evaluate(y)
    inv = eye.copy()
    for it in range(301):
        err = np.max(np.abs(g))
        if err < tol:
            z /= np.sqrt(1 + g[:, None])
            return z @ z.T, it, err
        step = -inv @ g
        for _ in range(40):
            fn, gn, zn = evaluate(y + step)
            if fn <= f + 1e-4 * (g @ step) + 1e-13 * max(1, abs(f)):
                break
            step *= 0.5
        else:
            raise RuntimeError("dual line search failed")
        dg = gn - g
        curv = step @ dg
        if curv > 1e-20:
            if it == 0:
                inv *= curv / (dg @ dg)
            u = inv @ dg
            inv += (
                (1 + (dg @ u) / curv) * np.outer(step, step)
                - np.outer(step, u)
                - np.outer(u, step)
            ) / curv
        y += step
        f, g, z = fn, gn, zn
    raise RuntimeError(f"dual residual {err}")


def calibrate(s0, mask):
    a = s0 / mask.mean()
    np.fill_diagonal(a, 1.0)
    h, steps, err = project(a)
    return h, a, steps, err
