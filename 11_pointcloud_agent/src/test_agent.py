"""エージェントの実行制限と観測に応じた選択を確認する。"""

import unittest
from unittest.mock import Mock

import torch

from agent import run_agent
from cloud_tools import build_tools
from common.cloud_analysis import CloudAnalysis
from common.cloud_data import demo_points


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.cloud = CloudAnalysis(demo_points(1, 42), "demo", torch.device("cpu"))
        self.tools = build_tools(self.cloud, top_k=2, voxel_size=0.25)

    def test_stop_at_limit(self):
        result = run_agent("形状と大きさを調べて", self.tools, max_steps=1)
        self.assertEqual(result["stop"], "max_steps")
        self.assertEqual(len(result["trace"]), 1)

    def test_followup_after_unknown(self):
        self.tools["classify"] = lambda: {"name": "不明"}
        result = run_agent("形状は？", self.tools)
        self.assertEqual([s["tool"] for s in result["trace"]], ["classify", "search"])

    def test_invalid_or_repeated_action(self):
        llm = Mock()
        llm.generate.side_effect = [
            '{"tool":"missing"}', '{"tool":"measure"}', '{"tool":"finish"}', "回答",
        ]
        result = run_agent("点数と形状は？", self.tools, llm)
        self.assertEqual([step["tool"] for step in result["trace"]], ["measure", "classify"])
        self.assertTrue(all(step["planner"] == "fallback" for step in result["trace"]))
        self.assertEqual(result["stop"], "finish")

    def test_downsample_preserves_input(self):
        result = self.tools["downsample"]()
        self.assertLess(result["after"], result["before"])
        self.assertEqual(self.tools["measure"]()["count"], result["before"])


if __name__ == "__main__":
    unittest.main()
