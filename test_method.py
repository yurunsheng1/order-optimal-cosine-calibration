"""Small numerical checks and validation of the archived experiment results."""

import csv
import unittest
from pathlib import Path
from statistics import mean, median

import numpy as np
from numpy.testing import assert_allclose

from calibrate import calibrate
from factor import projection

ROOT = Path(__file__).resolve().parent / "results"


def rows(file):
    with (ROOT / file).open() as f:
        return list(csv.DictReader(f))


class TestCalibration(unittest.TestCase):
    def test_two_objects(self):
        mask = np.array([[1, 1, 0, 0], [0, 1, 1, 0]], bool)
        for rho in [-0.7, 0.2, 0.95]:
            h, a, _, _ = calibrate(np.array([[1.0, rho], [rho, 1.0]]), mask)
            self.assertAlmostEqual(a[0, 1], 2 * rho)
            self.assertAlmostEqual(h[0, 1], np.clip(2 * rho, -1, 1), places=6)

    def test_factor(self):
        rng = np.random.default_rng(18)
        x = rng.normal(size=(100, 20)).astype("f")
        m = rng.random(x.shape) < 0.4
        m[:, 0] = True
        f = projection(x, m)
        g = f @ f.T
        assert_allclose(g.diagonal(), 1, atol=1e-6)
        self.assertGreaterEqual(np.linalg.eigvalsh(g.astype(float))[0], -1e-5)
        assert_allclose(projection(np.where(m, x, 0), m) @ f.T, g, atol=1e-5)
        with self.assertRaises(ValueError):
            projection(x, np.zeros_like(m))

    def test_results(self):
        data = rows("runs.csv")
        summary = rows("centered_10steps.csv")
        self.assertEqual(len(data), 144)
        self.assertEqual(len(summary), 48)
        for row in summary:
            trial = [
                r
                for r in data
                if all(r[k] == row[k] for k in ("data", "missing", "method"))
            ]
            self.assertEqual(sorted(int(r["seed"]) for r in trial), [958, 959, 960])
            self.assertAlmostEqual(
                mean(float(r["mse"]) for r in trial), float(row["mse"])
            )
            self.assertAlmostEqual(
                median(float(r["wall_s"]) for r in trial), float(row["wall_s"])
            )


if __name__ == "__main__":
    unittest.main()
