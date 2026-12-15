"""Reproduce the centered data experiment with a fixed ten-step projection."""

import argparse
import csv
from pathlib import Path
from time import perf_counter as clock

import numpy as np

from baselines import krylov, pair, s0, step
from factor import projection, unit
from prepare import load, mask

NAMES = {"kmnist": "KMNIST", "har": "UCI HAR", "news": "20 Newsgroups"}
METHODS = ("nocal", "cyclic40", "ma50", "proj10")
B = 512


def mse(h, g):
    total = 0.0
    for i in range(0, len(g), B):
        sl = slice(i, i + B)
        e = h[sl] - g[sl]
        np.fill_diagonal(e[:, i:], 0.0)
        total += np.sum(e * e, dtype=float)
    return total / (len(g) * (len(g) - 1))


def truth(x):
    w = unit(x.astype("f"))
    return w @ w.T


def timed(raw, mu, m, name, seed, method):
    t0 = clock()
    x = raw - mu
    t1 = clock()
    width = 0
    if method == "proj10":
        f = projection(x, m, steps=10)
        width = f.shape[1]
        t2 = clock()
        h = f @ f.T
    elif method == "ma50":
        if name == "kmnist":
            a, empty = s0(x, m)
            del empty
        else:
            a = pair(x, m)
        t2 = clock()
        d, u, _ = krylov(a, seed, depth=8)
        h = (u[:, :50] * (d[:50] - 0.0005)) @ u[:, :50].T
    else:
        h = pair(x, m)
        t2 = clock()
        if method == "cyclic40":
            rng = np.random.default_rng(seed + 873)
            for _ in range(40):
                step(h, rng.permutation(len(h)).astype("i"), 100)
        else:
            assert method == "nocal"
    t3 = clock()
    return h, {
        "wall_s": t3 - t0,
        "center_s": t1 - t0,
        "first_s": t2 - t1,
        "last_s": t3 - t2,
        "width": width,
    }


def run(args):
    methods = args.methods
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    cols = [
        "data",
        "missing",
        "seed",
        "method",
        "mse",
        "wall_s",
        "center_s",
        "first_s",
        "last_s",
        "width",
    ]
    rng = np.random.default_rng(1927)
    raw, mu = load(args.datasets[0])
    m = mask(raw[:1200], 0.1, 881)
    for method in methods:
        timed(raw[:1200], mu, m, args.datasets[0], 881, method)
    with (out / "runs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for seed in args.seeds:
            for name in rng.permutation(args.datasets).tolist():
                raw, mu = load(name)
                g = truth(raw - mu)
                for rate in rng.permutation(args.missing).tolist():
                    m = mask(raw, (100 - rate) / 100, seed)
                    for method in rng.permutation(methods).tolist():
                        h, times = timed(raw, mu, m, name, seed, method)
                        val = mse(h, g)
                        del h
                        if not np.isfinite(val):
                            raise ArithmeticError("Nonfinite MSE")
                        writer.writerow(
                            dict(
                                data=name,
                                missing=rate,
                                seed=seed,
                                method=method,
                                mse=val,
                                **times,
                            )
                        )
                        f.flush()
                        print(
                            name,
                            rate,
                            seed,
                            method,
                            f"MSE {val:.7f}, {times['wall_s']:.3f}s",
                            flush=True,
                        )
                del g


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=NAMES, default=list(NAMES))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["proj10"])
    parser.add_argument(
        "--missing",
        type=int,
        nargs="+",
        choices=[80, 85, 90, 95],
        default=[80, 85, 90, 95],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[958, 959, 960])
    parser.add_argument("--output", type=Path, default=Path("reproduced"))
    run(parser.parse_args())
