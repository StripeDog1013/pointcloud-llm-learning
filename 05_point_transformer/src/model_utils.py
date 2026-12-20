"""
model_utils.py

Point Transformer用の点群操作ユーティリティ
"""

import torch

import config  # src から common を読み込む
from common.point_utils import index_points, square_distance


def knn(
    xyz: torch.Tensor,
    k: int,
    exclude_self: bool = True,
) -> torch.Tensor:
    """
    同一点群内でk近傍探索を行う。

    xyz:
        (B, N, 3)

    return:
        (B, N, K)
    """
    num_points = xyz.shape[1]

    required_k = min(
        k + 1,
        num_points,
    )

    if required_k > num_points:
        raise ValueError(
            f"k is too large: required={required_k}, "
            f"num_points={num_points}"
        )

    distances = square_distance(
        xyz,
        xyz,
    )

    indices = distances.topk(
        k=required_k,
        largest=False,
    )[1]

    if exclude_self:
        indices = indices[:, :, 1:]

    return indices


def knn_query(
    query_xyz: torch.Tensor,
    support_xyz: torch.Tensor,
    k: int,
) -> torch.Tensor:
    """
    query点ごとにsupport点群からk近傍を探す。

    query_xyz:
        (B, S, 3)

    support_xyz:
        (B, N, 3)

    return:
        (B, S, K)
    """
    num_support_points = support_xyz.shape[1]

    if k > num_support_points:
        raise ValueError(
            f"k ({k}) must not exceed support points "
            f"({num_support_points})."
        )

    distances = square_distance(
        query_xyz,
        support_xyz,
    )

    indices = distances.topk(
        k=k,
        dim=-1,
        largest=False,
    )[1]

    return indices


def group_points(
    xyz: torch.Tensor,
    features: torch.Tensor,
    k: int,
):
    """
    Point Transformer Layer用に近傍を取得する。

    xyz:
        (B, N, 3)

    features:
        (B, N, C)

    return:
        grouped_xyz:
            (B, N, K, 3)

        grouped_features:
            (B, N, K, C)
    """
    indices = knn(
        xyz=xyz,
        k=k,
        exclude_self=True,
    )

    grouped_xyz = index_points(
        xyz,
        indices,
    )

    grouped_features = index_points(
        features,
        indices,
    )

    return grouped_xyz, grouped_features