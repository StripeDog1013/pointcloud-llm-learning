"""PointNet++の部品分割で点ごとの特徴を復元する層。"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_utils import interpolate_features


class PointNetFeaturePropagation(nn.Module):
    """
    PointNet++ Feature Propagation Layer。

    低解像度側の特徴を高解像度側へ補間し、
    Encoder側の特徴とSkip Connectionで結合する。

    処理:
        1. 3-NN補間
        2. Skip Connection
        3. Shared MLP

    入力:
        target_xyz    : (B, N, 3)
        source_xyz    : (B, S, 3)
        target_points : (B, N, D1) または None
        source_points : (B, S, D2)

    出力:
        new_points : (B, N, C_out)
    """

    def __init__(
        self,
        in_channels: int,
        mlp_channels: list[int],
    ):
        super().__init__()

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        last_channels = in_channels

        for out_channels in mlp_channels:
            self.convs.append(
                nn.Conv1d(
                    in_channels=last_channels,
                    out_channels=out_channels,
                    kernel_size=1,
                    bias=False,
                )
            )

            self.bns.append(
                nn.BatchNorm1d(out_channels)
            )

            last_channels = out_channels

    def forward(
        self,
        target_xyz: torch.Tensor,
        source_xyz: torch.Tensor,
        target_points: torch.Tensor | None,
        source_points: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        target_xyz : torch.Tensor
            特徴を復元する高解像度側の座標。
            shape = (B, N, 3)

        source_xyz : torch.Tensor
            補間元となる低解像度側の座標。
            shape = (B, S, 3)

        target_points : torch.Tensor | None
            Encoder側のSkip Connection特徴。
            shape = (B, N, D1)

        source_points : torch.Tensor
            低解像度側の特徴。
            shape = (B, S, D2)

        Returns
        -------
        torch.Tensor
            高解像度側へ伝播した特徴。
            shape = (B, N, C_out)
        """
        interpolated_points = interpolate_features(
            target_xyz=target_xyz,
            source_xyz=source_xyz,
            source_points=source_points,
        )

        # source_points      : (B, S, D2)
        # interpolated_points: (B, N, D2)

        if target_points is not None:
            new_points = torch.cat(
                [
                    target_points,
                    interpolated_points,
                ],
                dim=-1,
            )

            # target_points      : (B, N, D1)
            # interpolated_points: (B, N, D2)
            # new_points         : (B, N, D1 + D2)
        else:
            new_points = interpolated_points

            # new_points : (B, N, D2)

        new_points = new_points.transpose(
            1,
            2,
        ).contiguous()

        # (B, N, C_in)
        # -> (B, C_in, N)

        for conv, bn in zip(
            self.convs,
            self.bns,
        ):
            new_points = F.relu(
                bn(conv(new_points)),
                inplace=True,
            )

            # (B, C_in, N)
            # -> (B, C_out, N)

        new_points = new_points.transpose(
            1,
            2,
        ).contiguous()

        # (B, C_out, N)
        # -> (B, N, C_out)

        return new_points