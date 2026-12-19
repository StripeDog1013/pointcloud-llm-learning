"""少数の点群を検索する場合の件数とデータ番号を検証する。"""

import unittest

import faiss
import numpy as np

from embedding_utils import validate_data
from search import search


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
