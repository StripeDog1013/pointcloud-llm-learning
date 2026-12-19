"""実データやLLMを使わずに、検索結果からプロンプトまでを確認する。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import faiss
import numpy as np

from config import EMBEDDING_DIM, SECTION
from knowledge_base import KnowledgeBase
from prompt_builder import build_context, build_retrieved_knowledge
from retriever import PointCloudRetriever


class RagTests(unittest.TestCase):
    def test_label_mapping(self):
        for name, label in (("modelnet10", 2), ("modelnet40", 8)):
            kb = KnowledgeBase(SECTION / "knowledge/modelnet.json", name)
            self.assertEqual(kb.get_by_label(label).name, "chair")
            self.assertIn("椅子", kb.get_by_name("chair").description)

    def test_invalid_ids(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "ids.npy"
            for invalid in ([0, -1], [0.2, 1.0], [[1, 2]]):
                np.save(path, invalid)
                with self.assertRaises(ValueError):
                    PointCloudRetriever._load_ids(path)

    def test_search_metric_in_prompt(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            kb = KnowledgeBase(SECTION / "knowledge/modelnet.json", "modelnet10")
            np.save(path / "labels.npy", np.array([2]))
            np.save(path / "indices.npy", np.array([12]))
            query = np.ones((1, EMBEDDING_DIM), dtype=np.float32)
            for flat, marker in ((faiss.IndexFlatL2, "lower"), (faiss.IndexFlatIP, "higher")):
                index = flat(EMBEDDING_DIM)
                index.add(query)
                faiss.write_index(index, str(path / "test.index"))
                retriever = PointCloudRetriever(
                    path / "test.index", path / "labels.npy", path / "indices.npy"
                )
                rows = retriever.search(query, top_k=3)
                self.assertEqual([r.dataset_index for r in rows], [12])
                context = build_context(build_retrieved_knowledge(rows, kb), include_score=True)
                self.assertIn(marker, context)
                self.assertIn("chair", context)


if __name__ == "__main__":
    unittest.main()
