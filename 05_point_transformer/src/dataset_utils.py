"""点群のサンプリングと正規化。"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
import numpy as np
from common.point_utils import normalize_points_numpy, normalize_points_tensor


def sample_points_numpy(
    points: np.ndarray,
    num_points: int,
) -> np.ndarray:
    """
    NumPy点群をFarthest Point Samplingでサンプリングする。
    """

    return farthest_point_sample_numpy(
        points,
        num_points,
    )


def farthest_point_sample_numpy(
    points: np.ndarray,
    num_points: int,
) -> np.ndarray:
    """
    NumPy版 Farthest Point Sampling

    Parameters
    ----------
    points : (N, 3)

    num_points : int

    Returns
    -------
    (num_points, 3)
    """

    if len(points) == 0:
        raise ValueError("Point cloud has no points.")

    if num_points <= 0:
        raise ValueError("num_points must be positive.")
    if num_points > len(points):
        # 全点を残し、不足分のみ復元抽出してバッチ内の点数を揃える。
        extra = np.random.choice(len(points), num_points - len(points), replace=True)
        return np.concatenate([points, points[extra]], axis=0)
    if num_points == len(points):
        return points.copy()

    sampled_indices = np.zeros(
        num_points,
        dtype=np.int64,
    )

    distances = np.full(
        len(points),
        np.inf,
    )

    farthest = np.random.randint(
        len(points),
    )

    for i in range(num_points):
        sampled_indices[i] = farthest

        centroid = points[farthest]

        dist = np.sum(
            (points - centroid) ** 2,
            axis=1,
        )

        distances = np.minimum(
            distances,
            dist,
        )

        farthest = np.argmax(
            distances,
        )

    return points[sampled_indices]
