"""PointNet++の部品分割で使う3近傍の探索と特徴量の補間。"""

import torch

import config  # src から common を読み込む
from common.point_utils import index_points, square_distance


def three_nn(
    target_xyz: torch.Tensor,
    source_xyz: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    各target点について、source点群から近い3点を探す。

    Feature Propagationで使用する。

    Parameters
    ----------
    target_xyz : torch.Tensor
        高解像度側の点。
        shape = (B, N, 3)

    source_xyz : torch.Tensor
        低解像度側の点。
        shape = (B, S, 3)

    Returns
    -------
    distances : torch.Tensor
        shape = (B, N, K)

    indices : torch.Tensor
        shape = (B, N, K)

    Notes
    -----
    source点数が3未満の場合は、利用可能な点数へ自動調整する。
    """
    num_source_points = source_xyz.shape[1]
    interpolation_k = min(
        3,
        num_source_points,
    )

    squared_distances = square_distance(
        target_xyz,
        source_xyz,
    )
    # (B, N, 3), (B, S, 3) -> (B, N, S)

    squared_distances, indices = torch.topk(
        squared_distances,
        k=interpolation_k,
        dim=-1,
        largest=False,
        sorted=True,
    )
    # squared_distances : (B, N, K)
    # indices           : (B, N, K)

    distances = torch.sqrt(
        torch.clamp(
            squared_distances,
            min=1e-10,
        )
    )
    # distances : (B, N, K)

    return distances, indices


def three_interpolate(
    source_points: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """
    近傍特徴を重み付き補間する。

    Parameters
    ----------
    source_points : torch.Tensor
        低解像度側の特徴。
        shape = (B, S, C)

    indices : torch.Tensor
        shape = (B, N, K)

    weights : torch.Tensor
        shape = (B, N, K)

    Returns
    -------
    torch.Tensor
        補間後の特徴。
        shape = (B, N, C)
    """
    grouped_points = index_points(
        source_points,
        indices,
    )
    # (B, S, C), (B, N, K) -> (B, N, K, C)

    interpolated_points = torch.sum(
        grouped_points
        * weights.unsqueeze(-1),
        dim=2,
    )
    # weights.unsqueeze(-1) : (B, N, K, 1)
    # (B, N, K, C) * (B, N, K, 1)
    # -> sum over K -> (B, N, C)

    return interpolated_points


def interpolate_features(
    target_xyz: torch.Tensor,
    source_xyz: torch.Tensor,
    source_points: torch.Tensor,
) -> torch.Tensor:
    """
    3-NNと逆距離重みを使って特徴を補間する。

    Parameters
    ----------
    target_xyz : torch.Tensor
        高解像度側の座標。
        shape = (B, N, 3)

    source_xyz : torch.Tensor
        低解像度側の座標。
        shape = (B, S, 3)

    source_points : torch.Tensor
        低解像度側の特徴。
        shape = (B, S, C)

    Returns
    -------
    torch.Tensor
        高解像度側へ補間した特徴。
        shape = (B, N, C)
    """
    if source_xyz.shape[1] == 1:
        interpolated_points = source_points.repeat(
            1,
            target_xyz.shape[1],
            1,
        )
        # (B, 1, C) -> (B, N, C)

        return interpolated_points

    distances, indices = three_nn(
        target_xyz=target_xyz,
        source_xyz=source_xyz,
    )
    # distances : (B, N, K)
    # indices   : (B, N, K)

    inverse_distances = 1.0 / (
        distances + 1e-8
    )
    # inverse_distances : (B, N, K)

    weights = inverse_distances / torch.sum(
        inverse_distances,
        dim=-1,
        keepdim=True,
    )
    # weights : (B, N, K)

    interpolated_points = three_interpolate(
        source_points=source_points,
        indices=indices,
        weights=weights,
    )
    # interpolated_points : (B, N, C)

    return interpolated_points