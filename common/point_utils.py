"""
point_utils.py

点群処理関連の共通ユーティリティ
"""

import numpy as np
import torch


def normalize_points_numpy(points: np.ndarray) -> np.ndarray:
    """
    NumPy点群を中心化し、単位球に正規化する。
    """
    if len(points) == 0:
        raise ValueError("Point cloud has no points.")

    centroid = np.mean(points, axis=0)
    points = points - centroid

    scale = np.max(np.linalg.norm(points, axis=1))

    if scale > 0:
        points = points / scale

    return points


def normalize_points_tensor(points: torch.Tensor) -> torch.Tensor:
    """
    Tensor点群を中心化し、単位球に正規化する。
    """
    if points.size(0) == 0:
        raise ValueError("Point cloud has no points.")

    centroid = points.mean(dim=0)
    points = points - centroid

    scale = points.norm(dim=1).max()

    if scale > 0:
        points = points / scale

    return points


def sample_indices_numpy(count: int, num_points: int) -> np.ndarray:
    """元の点数が足りない場合のみ復元抽出する。"""
    if count == 0:
        raise ValueError("Point cloud has no points.")
    return np.random.choice(count, num_points, replace=count < num_points)


def sample_points_numpy(points: np.ndarray, num_points: int) -> np.ndarray:
    """NumPy点群の点数をnum_pointsに揃える。"""
    return points[sample_indices_numpy(len(points), num_points)]


def square_distance(
    src: torch.Tensor,
    dst: torch.Tensor,
) -> torch.Tensor:
    """
    2つの点群間の二乗距離を計算する。

    src: (B, N, C)
    dst: (B, M, C)
    return: (B, N, M)
    """
    dist = -2 * torch.matmul(src, dst.transpose(1, 2))
    dist += torch.sum(src ** 2, dim=-1).unsqueeze(-1)
    dist += torch.sum(dst ** 2, dim=-1).unsqueeze(1)

    return dist


def index_points(
    points: torch.Tensor,
    idx: torch.Tensor,
) -> torch.Tensor:
    """
    バッチ対応で点群から指定indexの点を取り出す。

    points: (B, N, C)
    idx: (B, S) or (B, S, K)
    """
    # idx のバッチ以外の次元にはブロードキャストして対応する。
    batch_shape = [points.shape[0]] + [1] * (idx.ndim - 1)
    batch = torch.arange(points.shape[0], device=points.device).view(batch_shape)
    return points[batch, idx, :]


def farthest_point_sample(
    xyz: torch.Tensor, num_samples: int, *, allow_repeat: bool = False,
) -> torch.Tensor:
    """最遠点サンプリングで (B, N, 3) から代表点の番号 (B, S) を選ぶ。"""
    batch_size, num_points, _ = xyz.shape
    if num_samples > num_points and not allow_repeat:
        raise ValueError(
            f"num_samples ({num_samples}) must not exceed num_points ({num_points})."
        )

    centroids = torch.empty(batch_size, num_samples, dtype=torch.long, device=xyz.device)
    distances = torch.full((batch_size, num_points), float("inf"), device=xyz.device)
    farthest = torch.randint(num_points, (batch_size,), device=xyz.device)
    batch = torch.arange(batch_size, device=xyz.device)

    for i in range(num_samples):
        centroids[:, i] = farthest
        centroid = xyz[batch, farthest, :].unsqueeze(1)
        # 選択済みの代表点のうち最も近い点までの距離を更新する。
        squared = ((xyz - centroid) ** 2).sum(dim=-1)
        distances = torch.minimum(distances, squared)
        farthest = distances.max(dim=-1).indices

    return centroids


def preprocess_points(points, num_points: int) -> torch.Tensor:
    """モデル入力を (1, N, 3) に揃える。"""
    sampled = sample_points_numpy(points, num_points)
    return torch.as_tensor(normalize_points_numpy(sampled), dtype=torch.float32).unsqueeze(0)
