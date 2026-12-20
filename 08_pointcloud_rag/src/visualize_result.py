"""
visualize_result.py

Point Cloud RAGの検索結果をOpen3Dで可視化する。

表示:
- Query点群
- FAISSで検索された類似点群

コンソール:
- Ground Truth
- Retrieval結果
- LLM回答
"""

import torch

from query import run_queries
from rag_pipeline import RAGResult
from common.visualize_utils import visualize_search_results


def visualize_rag_result(query_points: torch.Tensor, result: RAGResult, dataset) -> None:
    """検索順位に沿ってデータセットから点群を取得する。"""
    neighbors = (dataset[row.dataset_index][0] for row in result.retrieval_results)
    visualize_search_results(query_points, neighbors, "Point Cloud RAG Result")


def main() -> None:
    run_queries(visualize=visualize_rag_result)


if __name__ == "__main__":
    main()
