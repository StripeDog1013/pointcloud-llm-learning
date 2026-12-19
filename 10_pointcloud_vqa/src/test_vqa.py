"""質問に必要な情報だけが使われることを検証する。"""

import unittest

import torch

from config import DEFAULT_QUESTION
from common.cloud_analysis import CloudAnalysis
from common.cloud_data import demo_points
from vqa_pipeline import ask


class VQATests(unittest.TestCase):
    def setUp(self):
        self.cloud = CloudAnalysis(demo_points(0, 42), "demo", torch.device("cpu"))

    def test_measurement_only(self):
        answer = ask(self.cloud, "この点群は何点ですか？")
        self.assertEqual(answer["fields"], ["count"])
        self.assertNotIn("prediction", answer["evidence"])
        self.assertIn("1024", answer["answer"])
        self.assertIn("X・Y・Z", ask(self.cloud, "最長の軸は？")["answer"])

    def test_multiple_fields(self):
        result = ask(self.cloud, DEFAULT_QUESTION)
        self.assertIn("球", result["answer"])
        self.assertIn("1024", result["answer"])

    def test_unknown_and_search(self):
        self.assertIn("回答できません", ask(self.cloud, "この点群は何色ですか？")["answer"])
        results = ask(self.cloud, "似た点群は？", top_k=2)
        self.assertEqual(len(results["evidence"]["neighbors"]), 2)


if __name__ == "__main__":
    unittest.main()
