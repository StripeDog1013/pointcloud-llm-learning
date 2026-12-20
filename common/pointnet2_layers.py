"""PointNet++の近傍探索とSet Abstraction。分類と部品分割で共有する。"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.point_utils import farthest_point_sample, index_points, square_distance


def query_ball_point(
    radius: float, num_samples: int, xyz: torch.Tensor, new_xyz: torch.Tensor,
) -> torch.Tensor:
    """代表点ごとに半径内の点を元のインデックス順に最大K個取得する。"""
    num_points = xyz.shape[1]
    distances = square_distance(new_xyz, xyz)
    indices = torch.arange(num_points, device=xyz.device).expand_as(distances)
    indices = indices.masked_fill(distances > radius ** 2, num_points)
    indices = indices.sort(dim=-1).values[:, :, :num_samples]

    # 近傍が足りない場合は先頭の点、半径内に点がない場合は最近点で埋める。
    first = indices[:, :, :1]
    first = torch.where(first == num_points, distances.argmin(dim=-1, keepdim=True), first)
    return torch.where(indices == num_points, first, indices)


def sample_and_group(
    num_centroids: int,
    radius: float,
    num_samples: int,
    xyz: torch.Tensor,
    points: torch.Tensor | None,
    *,
    allow_repeat: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FPSでS個の中心点を選び、K近傍の相対座標と特徴をまとめる。"""
    fps_idx = farthest_point_sample(xyz, num_centroids, allow_repeat=allow_repeat)
    new_xyz = index_points(xyz, fps_idx)  # (B, S, 3)
    idx = query_ball_point(radius, num_samples, xyz, new_xyz)  # (B, S, K)
    grouped = index_points(xyz, idx) - new_xyz.unsqueeze(2)
    if points is not None:
        grouped = torch.cat([grouped, index_points(points, idx)], dim=-1)
    return new_xyz, grouped  # (B, S, 3), (B, S, K, 3 + D)


def sample_and_group_all(
    xyz: torch.Tensor, points: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """原点を中心として全点を1グループにまとめる。"""
    center = xyz.new_zeros(xyz.shape[0], 1, 3)
    grouped = xyz if points is None else torch.cat([xyz, points], dim=-1)
    return center, grouped.unsqueeze(1)


class PointNetSetAbstraction(nn.Module):
    """FPSとBall Queryで集めた近傍ごとにShared MLPとMax Poolingを適用する。"""

    def __init__(
        self,
        num_centroids: int | None,
        radius: float | None,
        num_samples: int | None,
        in_channels: int,
        mlp_channels: list[int],
        group_all: bool = False,
        *,
        bias: bool = True,
        allow_repeat: bool = False,
    ):
        super().__init__()
        self.num_centroids = num_centroids
        self.radius = radius
        self.num_samples = num_samples
        self.group_all = group_all
        self.allow_repeat = allow_repeat

        # 既存の重みと互換にするため、分類ではbiasあり、部品分割ではなし。
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for out_channels in mlp_channels:
            self.convs.append(nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias))
            self.bns.append(nn.BatchNorm2d(out_channels))
            in_channels = out_channels

    def forward(
        self, xyz: torch.Tensor, points: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """座標 (B, N, 3) と特徴 (B, N, D) から代表点の座標と特徴を返す。"""
        if self.group_all:
            new_xyz, grouped = sample_and_group_all(xyz, points)
        else:
            if self.num_centroids is None or self.radius is None or self.num_samples is None:
                raise ValueError("num_centroids, radius and num_samples are required when group_all=False.")
            new_xyz, grouped = sample_and_group(
                self.num_centroids, self.radius, self.num_samples, xyz, points,
                allow_repeat=self.allow_repeat,
            )

        features = grouped.permute(0, 3, 2, 1)  # (B, S, K, C) -> (B, C, K, S)
        for conv, bn in zip(self.convs, self.bns):
            features = F.relu(bn(conv(features)))
        features = features.max(dim=2).values  # 近傍K点で最大値を取る
        return new_xyz, features.transpose(1, 2).contiguous()  # (B, S, C)
