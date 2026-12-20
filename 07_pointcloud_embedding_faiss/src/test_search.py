"""少数の点群を検索する場合の件数とデータ番号を検証する。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import faiss
import numpy as np
import torch

from embedding_utils import validate_data
from search import search
from common.embedding_model import load_embedding_model
from common.modelnet import combined_modelnet
from common.pointnet2 import PointNet2Classifier


class EmbeddingTests(unittest.TestCase):
    def test_train_before_test(self):
        config = SimpleNamespace(
            DATASET_TYPE="modelnet10", NUM_POINTS=1024,
            TRAIN_DIR=Path("train_data"), TEST_DIR=Path("test_data"),
        )

        def split(root, dataset_type, split, num_points):
            self.assertEqual(root, config.TRAIN_DIR if split == "train" else config.TEST_DIR)
            return [split] * (2 if split == "train" else 1)

        with patch("common.modelnet.ModelNetSplit", side_effect=split):
            dataset = combined_modelnet(config)
        self.assertEqual(list(dataset), ["train", "train", "test"])

    @torch.no_grad()
    def test_classifier_checkpoint_as_embedding_model(self):
        with TemporaryDirectory() as folder:
            config = SimpleNamespace(
                NUM_CLASSES=3, CHECKPOINT_PATH=Path(folder) / "weights.pth", NORMALIZE_EMBEDDING=True,
            )
            classifier = PointNet2Classifier(num_classes=3).eval()
            self.assertIn("sa1.convs.0.bias", classifier.state_dict())
            torch.save({"model_state_dict": classifier.state_dict()}, config.CHECKPOINT_PATH)
            model = load_embedding_model(config, torch.device("cpu"))
            self.assertFalse(model.training)
            self.assertFalse(any(p.requires_grad for p in model.parameters()))

            # FPSの初期点を揃え、分類と特徴抽出が同じ重みを使うことを確認する。
            points = torch.randn(1, 32, 3)
            torch.manual_seed(42)
            features = classifier.forward_features(points)
            self.assertEqual(features.shape, (1, 1024))
            torch.manual_seed(42)
            torch.testing.assert_close(model(points), torch.nn.functional.normalize(features))
            torch.manual_seed(42)
            torch.testing.assert_close(classifier(points), classifier.classify_features(features))


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.data = np.eye(2, dtype=np.float32)
        self.index = faiss.IndexFlatL2(2)
        self.index.add(self.data)

    def test_too_many_neighbors(self):
        distances, rows = search(self.index, self.data[0], top_k=5)
        self.assertEqual(rows.tolist(), [0, 1])
        self.assertEqual(distances.tolist(), [0., 2.])

    def test_invalid_query(self):
        for query in (np.array([np.nan, 1.]), self.data, np.ones(3)):
            with self.assertRaises(ValueError):
                search(self.index, query, top_k=1)

    def test_invalid_mapping(self):
        with self.assertRaises(IndexError):
            validate_data(self.data, np.arange(2), np.array([-1, 0]), self.index)
        with self.assertRaises(ValueError):
            validate_data(self.data, np.arange(2), np.array([0.9, 1.0]), self.index)
        with self.assertRaises(ValueError):
            validate_data(self.data, np.arange(2), np.arange(2), faiss.IndexFlatL2(3))


if __name__ == "__main__":
    unittest.main()
