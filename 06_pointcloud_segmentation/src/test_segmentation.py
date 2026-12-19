"""部品マスクの順序とIoUの回帰テスト。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch_geometric.datasets import ShapeNet

import dataset
from segmentation_metrics import calculate_instance_iou, predict_valid_parts, predict_with_confidence
from shapenet_dataset import ShapeNetPartDataset


class SegmentationTests(unittest.TestCase):
    def test_selected_categories(self):
        with patch("shapenet_dataset.ShapeNet") as factory:
            source = factory.return_value
            source.categories = ["Table", "Chair"]
            source.num_classes = 50
            source.seg_classes = ShapeNet.seg_classes
            data = ShapeNetPartDataset(".", "train", source.categories, 32)
        self.assertEqual(data.part_label_mask[0].nonzero().flatten().tolist(), [47, 48, 49])
        self.assertEqual(data.part_label_mask[1].nonzero().flatten().tolist(), [12, 13, 14, 15])

    def test_custom_mask_uses_all_training_points(self):
        with TemporaryDirectory() as root:
            for split, ids in (("train", [2, 4]), ("val", [2, 2]), ("test", [4, 4])):
                folder = Path(root) / "custom" / split / "chair"
                folder.mkdir(parents=True)
                np.savez(folder / "sample.npz", points=np.zeros((2, 3)), labels=ids)
            with patch.multiple(dataset, DATA_ROOT=root, NUM_POINTS=1):
                train, val, test = dataset.get_datasets("folder")
            for split in (train, val, test):
                self.assertEqual(split.part_label_mask[0].nonzero().flatten().tolist(), [2, 4])
                self.assertEqual(split[0][0].shape, (1, 3))

    def test_masked_prediction_and_confidence(self):
        mask = torch.tensor([[True, False, True], [False, True, False]])
        logits = torch.tensor([[[1., 10., 2.]], [[8., 1., 9.]]])
        labels = predict_valid_parts(logits, torch.tensor([0, 1]), mask)
        self.assertEqual(labels.tolist(), [[2], [1]])
        predicted, confidence = predict_with_confidence(logits[:1], 0, mask)
        torch.testing.assert_close(predicted, labels[0])
        torch.testing.assert_close(confidence, torch.sigmoid(torch.ones(1)))

    def test_absent_part_counts_as_one(self):
        score = calculate_instance_iou(
            torch.tensor([0, 0]), torch.tensor([0, 1]), torch.tensor([0, 1, 2])
        )
        self.assertAlmostEqual(score, (0.5 + 0 + 1) / 3)


if __name__ == "__main__":
    unittest.main()
