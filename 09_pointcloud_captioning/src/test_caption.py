"""形状名の決定、計測単位、入力検証を確認する。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from caption_pipeline import generate_caption
from common.cloud_analysis import CloudAnalysis
from common.cloud_data import DEMO_NAMES, demo_points, read_xyz


class CaptionTests(unittest.TestCase):
    def test_translated_scaled_shapes(self):
        for label, name in enumerate(DEMO_NAMES):
            with self.subTest(name=name):
                points = 3 * demo_points(label, seed=91) + [2, 1, -10]
                cloud = CloudAnalysis(points, "demo", torch.device("cpu"))
                result = generate_caption(cloud, top_k=8)
                self.assertIn(name, result["caption"])
                self.assertEqual(len(result["evidence"]["neighbors"]), 3)
                self.assertEqual(result["evidence"]["neighbors"][0]["name"], name)
                np.testing.assert_allclose(cloud.geometry["extent"], np.ptp(points, axis=0))

    def test_invalid_npy(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.npy"
            for invalid in (np.empty((0, 3)), np.zeros((3, 2)), np.array([[1, np.nan, 3]])):
                np.save(path, invalid)
                with self.assertRaises(ValueError):
                    read_xyz(path)


if __name__ == "__main__":
    unittest.main()
