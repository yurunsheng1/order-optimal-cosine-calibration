"""NOCAL, Li (ACML 2020), and Ma et al. (TKDE 2026) for the centered experiments."""

import ctypes as ct
import os
from functools import lru_cache

import numpy as np
from scipy.linalg import eigh, qr


def pair(x, m):
    mf = m.astype("f")
    z = x * mf
    e = (z * z) @ mf.T
    np.multiply(e, e.T, out=e)
    np.sqrt(e, out=e)
    h = z @ z.T
    np.divide(h, e, out=h, where=e > 0)
    np.fill_diagonal(h, 1.0)
    np.clip(h, -1.0, 1.0, out=h)
    return h


def s0(x, m):
    # On raw images, replacing observed zeros by tiny positive epsilon also
    # handles pairs whose common restriction vanishes. Otherwise the effect
    # is below float32 precision. Empty overlap is handled separately.
    mf = m.astype("f")
    z = x * mf
    if x.dtype == np.uint8:
        z += mf * 1e-8
    else:
        assert not np.any(x == 0)
    e = (z * z) @ mf.T
    np.multiply(e, e.T, out=e)
    np.sqrt(e, out=e)
    a = z @ z.T
    empty = e == 0
    e[empty] = 1
    a /= e
    np.fill_diagonal(a, 1.0)
    return a, empty


def krylov(a, seed, depth=8, width=112):
    # Orthogonalize with two projections. Rayleigh-Ritz on the full span.
    n = len(a)
    rng = np.random.default_rng(seed + 423)
    y = rng.standard_normal((n, width), dtype="f")
    b = np.empty((n, depth * width), dtype="f", order="F")
    ab = np.empty_like(b)
    for j in range(0, b.shape[1], width):
        if j:
            old = b[:, :j]
            for _ in range(2):
                y -= old @ (old.T @ y)
        block = b[:, j : j + width]
        block[:] = qr(y, mode="economic", check_finite=False)[0]
        y = a @ block
        ab[:, j : j + width] = y
    h = b.T @ ab
    d, u = eigh(h, subset_by_index=[len(h) - 100, len(h) - 1], check_finite=False)
    v = b @ u
    residue = ab @ u - v * d
    return d[::-1].copy(), v[:, ::-1].copy(), np.sum(residue**2, axis=0)[::-1]


@lru_cache(maxsize=1)
def get_cycle():
    cycle = ct.CDLL(os.environ.get("LI_BLOCKS", "./li_blocks.dylib")).cycle
    ip = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    fp = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    cycle.argtypes = [fp, ct.c_int, ct.c_int, ct.c_int, ip, fp, ip]
    cycle.restype = None

    return cycle


def step(a, idx, b):
    n = len(a)
    assert n % b == 0 and a.shape == (n, n) and idx.shape == (n,)
    err = np.zeros(n // b, "f")
    it = np.zeros(n // b, "i")
    get_cycle()(a, n, b, 60, idx, err, it)
    assert err.min() >= 0 and np.isfinite(err).all()
    return err, it
