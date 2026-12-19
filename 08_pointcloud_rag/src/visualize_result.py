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

import numpy as np
import open3d as o3d
import torch

from query import run_queries
from rag_pipeline import RAGResult


POINT_CLOUD_SPACING = 3.0

QUERY_COLOR = [
    1.0,
    0.3,
    0.3,
]

RESULT_COLOR = [
    0.3,
    0.7,
    1.0,
]


def create_point_cloud(
    points: torch.Tensor,
    color: list[float],
    offset_x: float = 0.0,
) -> o3d.geometry.PointCloud:
    """
    TensorからOpen3D PointCloudを生成する。

    Parameters
    ----------
    points:
        shape = (N, 3)
    """
    points_np = (
        points.detach()
        .cpu()
        .numpy()
        .astype(np.float64)
        .copy()
    )
    # (N, 3)

    points_np[:, 0] += (
        offset_x
    )

    point_cloud = (
        o3d.geometry.PointCloud()
    )

    point_cloud.points = (
        o3d.utility.Vector3dVector(
            points_np
        )
    )

    point_cloud.paint_uniform_color(
        color
    )

    return point_cloud


def visualize_rag_result(
    query_points: torch.Tensor,
    result: RAGResult,
    dataset,
) -> None:
    """
    Queryと検索結果を横並び表示する。
    """
    geometries = []

    query_cloud = create_point_cloud(
        points=query_points,
        color=QUERY_COLOR,
        offset_x=0.0,
    )

    geometries.append(
        query_cloud
    )

    for rank, retrieval in enumerate(
        result.retrieval_results,
        start=1,
    ):
        dataset_index = (
            retrieval.dataset_index
        )

        points, _ = dataset[
            dataset_index
        ]
        # points : (N, 3)

        cloud = create_point_cloud(
            points=points,
            color=RESULT_COLOR,
            offset_x=(
                rank
                * POINT_CLOUD_SPACING
            ),
        )

        geometries.append(
            cloud
        )

    o3d.visualization.draw_geometries(
        geometries,
        window_name="Point Cloud RAG Result",
        width=1400,
        height=800,
    )


def main() -> None:
    run_queries(visualize=visualize_rag_result)


if __name__ == "__main__":
    main()
