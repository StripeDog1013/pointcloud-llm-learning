"""点群の順序、因果マスク、勾配、保存と復元をCPUで確認する。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from config import QUESTIONS
from dataset import PointTextDataset, create_split
from inference import load_model
from model import PointLanguageModel


class PointLanguageTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.device = torch.device("cpu")
        self.model = PointLanguageModel("demo", None, self.device)
        self.data = PointTextDataset("demo", self.model.codec, limit=3)

    def test_point_order(self):
        points = self.data.inputs
        tokens = self.model.point_tokens(points)
        torch.testing.assert_close(tokens, self.model.point_tokens(points.flip(1)))
        self.assertFalse(torch.allclose(tokens[0], tokens[1]))

    def test_causal_mask(self):
        points, ids, labels = self.data.collate([self.data[0]])
        prompt_size = len(self.model.codec.prompt(QUESTIONS[0]))
        self.assertTrue((labels[:, :prompt_size] == -100).all())
        prefix = self.model.point_tokens(points)
        before = self.model.logits(prefix, ids)
        ids[:, -1] = self.model.codec.pad
        after = self.model.logits(prefix, ids)
        torch.testing.assert_close(before[:, :-1], after[:, :-1])

    def test_gradient_to_points(self):
        batch = self.data.collate([self.data[i] for i in range(len(self.data))])
        loss = self.model(*batch)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for module in (self.model.encoder, self.model.projector):
            self.assertGreater(next(module.parameters()).grad.abs().sum().item(), 0)

    def test_checkpoint(self):
        points, labels = create_split("demo", train=False, limit=3)
        self.assertEqual(labels.tolist(), [0, 1, 2])
        self.assertFalse(torch.equal(points, self.data.inputs))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save({
                "dataset": "demo", "llm": None, "seed": 42,
                "model_state_dict": self.model.trainable_state(),
            }, path)
            restored, _ = load_model(path, self.device)
        before = self.model.eval().generate(points, QUESTIONS[1])
        self.assertEqual(before, restored.generate(points, QUESTIONS[1]))


if __name__ == "__main__":
    unittest.main()
