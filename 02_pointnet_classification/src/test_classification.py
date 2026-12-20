"""02〜05共通の分類処理を小さなテストデータで検証する。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from dataset import get_class_names
from model import regularization
from common.classification import (
    checkpoint_for_read, checkpoint_name, evaluate_classifier, inference_args, train_one_epoch,
)
from common.classification_data import ClassificationData, PointCloudFolderDataset
from common.point_io import load_off_points
from common.train_utils import load_checkpoint


class ClassificationTests(unittest.TestCase):
    def test_class_names_need_no_download(self):
        self.assertEqual(get_class_names("modelnet10")[2], "chair")
        self.assertEqual(get_class_names("modelnet40")[8], "chair")

    def test_missing_test_class_keeps_training_label(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            for relative in ("train/bed", "train/chair", "test/chair"):
                path = root / relative
                path.mkdir(parents=True)
                (path / "sample.ply").touch()
            train = PointCloudFolderDataset(root / "train")
            test = PointCloudFolderDataset(root / "test", class_names=train.class_names)
            self.assertEqual(test.samples[0][1], 1)
            (root / "test/unknown").mkdir()
            with self.assertRaises(ValueError):
                PointCloudFolderDataset(root / "test", class_names=train.class_names)

    def test_folder_inference_defaults_to_first_test_file(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            config = SimpleNamespace(
                MODEL_NAME="pointnet", DATASET_TYPE="folder",
                TRAIN_DIR=root / "train", TEST_DIR=root / "test",
                CHECKPOINT_DIR=root, CHECKPOINT_NAME="pointnet_best_folder.pth",
            )
            (config.TRAIN_DIR / "chair").mkdir(parents=True)
            sample = config.TEST_DIR / "chair/sample.off"
            sample.parent.mkdir(parents=True)
            sample.write_text("OFF\n2 0 0\n0 0 0\n1 2 3\n")
            points, label = PointCloudFolderDataset(config.TEST_DIR, num_points=2)[0]
            self.assertEqual(points.shape, (2, 3))
            self.assertEqual(label.item(), 0)
            with patch("sys.argv", ["inference.py"]):
                args = inference_args(config)
            self.assertEqual(Path(args.input), sample)
            self.assertEqual(Path(args.checkpoint), root / config.CHECKPOINT_NAME)

    def test_folder_sampler_applies_to_both_splits(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ("train", "test"):
                path = root / split / "chair" / "sample.off"
                path.parent.mkdir(parents=True)
                path.write_text("OFF\n3 0 0\n0 0 0\n1 0 0\n0 1 0\n")
            config = SimpleNamespace(
                DATASET_TYPE="folder", TRAIN_DIR=root / "train", TEST_DIR=root / "test",
                NUM_POINTS=2, BATCH_SIZE=2, NUM_WORKERS=0,
            )
            data = ClassificationData(config, sample_points=lambda points, n: points[:n])
            train, test, _, _ = data.get_dataloaders()
            for loader in (train, test):
                xyz, labels = next(iter(loader))
                torch.testing.assert_close(xyz, torch.tensor([[[-1., 0., 0.], [1., 0., 0.]]]))
                self.assertEqual(labels.tolist(), [0])

    def test_pointnet_regularization_in_training_and_evaluation(self):
        class ToyPointNet(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.transform = torch.nn.Parameter(2 * torch.eye(2))

            def forward(self, x):
                return x, None, self.transform.expand(len(x), -1, -1)

        model = ToyPointNet()
        x = torch.tensor([[2., 1.], [1., 2.]])
        labels = torch.tensor([0, 1])
        loader = [(x, labels)]
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        expected = criterion(x, labels).item() + regularization(model(x)).item()
        loss, accuracy = evaluate_classifier(model, loader, criterion, "cpu", regularization)
        self.assertAlmostEqual(loss, expected)
        self.assertEqual(accuracy, 1)
        self.assertFalse(model.training)
        loss, accuracy = train_one_epoch(
            1, model, loader, criterion, optimizer, "cpu", epochs=1, regularization=regularization,
        )
        self.assertTrue(model.training)
        self.assertAlmostEqual(loss, expected)
        self.assertEqual(accuracy, 1)
        self.assertLess(model.transform[0, 0].item(), 2)

    def test_off_header_and_truncation(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "sample.off"
            path.write_text("OFF2 0 0\n1 2 3\n# comment\n4 5 6\n")
            self.assertEqual(load_off_points(path).tolist(), [[1, 2, 3], [4, 5, 6]])
            for content in ("OFF\n", "OFF\n1 0 0\n"):
                path.write_text(content)
                with self.assertRaises(ValueError):
                    load_off_points(path)

    def test_partial_last_batch(self):
        scores = torch.tensor([[2., 1.], [2., 1.], [1., 2.]])
        labels = torch.zeros(3, dtype=torch.long)
        criterion = torch.nn.CrossEntropyLoss()
        loader = DataLoader(TensorDataset(scores, labels), batch_size=2)
        loss, accuracy = evaluate_classifier(torch.nn.Identity(), loader, criterion, "cpu")
        self.assertAlmostEqual(loss, criterion(scores, labels).item(), places=6)
        self.assertAlmostEqual(accuracy, 2 / 3)

    def test_transformer_checkpoint_priority(self):
        with TemporaryDirectory() as root:
            name = checkpoint_name("point_transformer", "modelnet10")
            legacy = Path(root) / "dgcnn_best_10.pth"
            legacy.touch()
            self.assertEqual(checkpoint_for_read(root, name), legacy)
            (Path(root) / name).touch()
            self.assertEqual(checkpoint_for_read(root, name), Path(root) / name)

    def test_checkpoint_formats(self):
        model = torch.nn.Linear(3, 2)
        expected = model.state_dict()
        prefixed = {"module." + name: value for name, value in expected.items()}
        with TemporaryDirectory() as root:
            path = Path(root) / "model.pth"
            for state in (expected, {"model_state_dict": expected}, {"state_dict": prefixed}):
                torch.save(state, path)
                restored = torch.nn.Linear(3, 2)
                load_checkpoint(restored, None, path)
                torch.testing.assert_close(restored.state_dict(), expected)


if __name__ == "__main__":
    unittest.main()
