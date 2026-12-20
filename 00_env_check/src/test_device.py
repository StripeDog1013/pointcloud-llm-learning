"""実機のGPUに依存せずデバイス選択と乱数の初期化を確認する。"""

import random
import unittest
from unittest.mock import patch

import numpy as np
import torch

import config  # src から common を読み込む
from common.device import get_device, get_torch_device, seed_everything


class DeviceTests(unittest.TestCase):
    def test_cuda_priority_and_index(self):
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.device_count", return_value=2),
            patch("torch.backends.mps.is_available", return_value=True),
        ):
            self.assertEqual(get_device(1), "cuda:1")
            self.assertEqual(get_torch_device(1), torch.device("cuda:1"))
            for invalid in (-1, 2):
                with self.assertRaises(ValueError):
                    get_device(invalid)

    def test_mps_and_cpu(self):
        with patch("torch.cuda.is_available", return_value=False):
            for available, expected in ((True, "mps"), (False, "cpu")):
                with patch("torch.backends.mps.is_available", return_value=available):
                    self.assertEqual(get_device(), expected)
                    self.assertEqual(get_torch_device(), torch.device(expected))

    def test_reproducible_random_numbers(self):
        def sample():
            seed_everything(42)
            return random.random(), np.random.rand(), torch.rand(()).item()

        self.assertEqual(sample(), sample())


if __name__ == "__main__":
    unittest.main()
