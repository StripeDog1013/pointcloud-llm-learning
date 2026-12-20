"""03で学習し、07以降で特徴抽出にも使うPointNet++分類モデル。"""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.defaults import (
    EMBEDDING_DIM,
    SA1_NUM_POINTS, SA1_NUM_SAMPLES, SA1_RADIUS,
    SA2_NUM_POINTS, SA2_NUM_SAMPLES, SA2_RADIUS,
)
from common.pointnet2_layers import PointNetSetAbstraction
from common.train_utils import load_trained_model


class PointNet2Classifier(nn.Module):
    """点群 (B, N, 3) から分類スコア (B, num_classes) を計算する。"""

    def __init__(self, num_classes: int = 10):
        super().__init__()

        # 分類では点数の少ない入力も扱えるように代表点の重複を許す。
        self.sa1 = PointNetSetAbstraction(
            num_centroids=SA1_NUM_POINTS,
            radius=SA1_RADIUS,
            num_samples=SA1_NUM_SAMPLES,
            in_channels=3,
            mlp_channels=[64, 64, 128],
            allow_repeat=True,
        )
        self.sa2 = PointNetSetAbstraction(
            num_centroids=SA2_NUM_POINTS,
            radius=SA2_RADIUS,
            num_samples=SA2_NUM_SAMPLES,
            in_channels=128 + 3,
            mlp_channels=[128, 128, 256],
            allow_repeat=True,
        )
        self.sa3 = PointNetSetAbstraction(
            num_centroids=None,
            radius=None,
            num_samples=None,
            in_channels=256 + 3,
            mlp_channels=[256, 512, EMBEDDING_DIM],
            group_all=True,
        )

        self.fc1 = nn.Linear(EMBEDDING_DIM, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.dropout = nn.Dropout(p=0.4)
        self.fc3 = nn.Linear(256, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """分類層の手前で点群全体の特徴 (B, 1024) を取り出す。"""
        xyz1, features1 = self.sa1(x, None)  # (B, 512, 128)
        xyz2, features2 = self.sa2(xyz1, features1)  # (B, 128, 256)
        _, features3 = self.sa3(xyz2, features2)  # (B, 1, 1024)
        return features3.squeeze(1)

    def classify_features(self, x: torch.Tensor) -> torch.Tensor:
        """検索と分類で同じサンプリング結果を使うための分類ヘッド。"""
        x = F.relu(self.bn1(self.fc1(x)))
        x = F.relu(self.bn2(self.dropout(self.fc2(x))))
        return self.fc3(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classify_features(self.forward_features(x))


def load_pointnet2(
    checkpoint: str | Path, num_classes: int, device: torch.device,
) -> PointNet2Classifier:
    """03の学習済み重みを読み込み、評価モードにする。"""
    model = PointNet2Classifier(num_classes=num_classes)
    return load_trained_model(model, checkpoint, device, verbose=False)
