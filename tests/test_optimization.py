"""Check reproducibility and separation of quantization experiment inputs."""

from __future__ import annotations

import unittest

import numpy as np

from inferencebench.optimization import sample_tensor


class OptimizationInputTests(unittest.TestCase):
    def test_samples_are_deterministic_and_disjoint(self) -> None:
        calibration = sample_tensor(0, "calibration")
        repeated = sample_tensor(0, "calibration")
        evaluation = sample_tensor(0, "evaluation")
        self.assertEqual(calibration.shape, (1, 3, 224, 224))
        self.assertEqual(calibration.dtype, np.float32)
        self.assertTrue(np.array_equal(calibration, repeated))
        self.assertFalse(np.array_equal(calibration, evaluation))


if __name__ == "__main__":
    unittest.main()
