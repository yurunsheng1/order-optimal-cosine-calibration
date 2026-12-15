"""Prepare the three centered benchmark datasets."""

import hashlib
import io
import os
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np

from factor import unit

ROOT = Path(os.environ.get("SCIKIT_LEARN_DATA", "data"))
N = 10000


def kmnist():
    path = ROOT / "kmnist-train-imgs.npz"
    if hashlib.md5(path.read_bytes()).hexdigest() != "a183fbc01ed9a345513b145673d3d0bb":
        raise ValueError("Unexpected KMNIST archive")
    with np.load(path, allow_pickle=False) as f:
        x = f["arr_0"].reshape(60000, 784).copy()
    np.random.default_rng(781).shuffle(x)
    return x[:N], x[55000:].mean(axis=0).astype("f")


def mask(x, q, seed):
    rng = np.random.default_rng(seed)
    m = rng.random(x.shape, dtype=np.float32) < q
    while True:
        bad = ~np.any(x * m, axis=1)
        if not bad.any():
            return m
        m[bad] = rng.random((bad.sum(), x.shape[1]), dtype=np.float32) < q


def news():
    from sklearn.datasets._twenty_newsgroups import (
        strip_newsgroup_footer,
        strip_newsgroup_header,
        strip_newsgroup_quoting,
    )
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    path = ROOT / "20news.tar.gz"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "8f1b2514ca22a5ade8fbb9cfa5727df95fa587f4c87b786e15c759fa66d95610"
    )
    with tarfile.open(path, "r|gz") as tf:
        docs = []
        for f in tf:
            if f.isfile():
                s = tf.extractfile(f).read().decode("latin1")
                docs.append(
                    strip_newsgroup_quoting(
                        strip_newsgroup_footer(strip_newsgroup_header(s))
                    )
                )
    assert len(docs) == 18846
    np.random.default_rng(781).shuffle(docs)
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=20000,
        min_df=2,
        sublinear_tf=True,
        dtype=np.float32,
    )
    train = vectorizer.fit_transform(docs[-5000:])
    svd = TruncatedSVD(n_components=512, random_state=781, n_iter=5)
    svd.fit(train)

    def embed(x):
        y = svd.transform(x)
        return unit(y[np.linalg.norm(y, axis=1) > 1e-8])

    x = embed(vectorizer.transform(docs[:-5000]))
    ref = embed(train)
    print(
        "news vocabulary, usable pool and reference",
        train.shape,
        x.shape,
        ref.shape,
        flush=True,
    )
    return x[:N], ref.mean(axis=0, dtype=float).astype("f")


def har():
    path = ROOT / "har.zip"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
    )
    with (
        zipfile.ZipFile(path) as bundle,
        zipfile.ZipFile(io.BytesIO(bundle.read("UCI HAR Dataset.zip"))) as archive,
    ):
        arrays = []
        for part in ("train", "test"):
            with archive.open(f"UCI HAR Dataset/{part}/X_{part}.txt") as fh:
                arrays.append(np.loadtxt(fh, dtype=np.float32))
    x = np.concatenate(arrays)
    assert x.shape == (10299, 561)
    np.random.default_rng(781).shuffle(x)
    return x[:N], x[N:].mean(axis=0, dtype=float).astype("f")


def load(name):
    if name == "kmnist":
        return kmnist()
    with np.load(ROOT / f"mse3_{name}.npz", allow_pickle=False) as f:
        return f["raw"], f["mu"]


if __name__ == "__main__":
    for name in sys.argv[1:] or ["har", "news"]:
        x, mu = {"news": news, "har": har}[name]()
        assert len(x) == N and np.isfinite(x).all() and np.isfinite(mu).all()
        print(
            name, x.shape, "zeros", np.mean(x == 0), np.mean((x - mu) == 0), flush=True
        )
        np.savez(ROOT / f"mse3_{name}.npz", raw=x, mu=mu)
