"""PointNet++分類モデルの入出力とパラメータ数を確認する。"""

import torch

from config import NUM_CLASSES, NUM_POINTS
from common.pointnet2 import PointNet2Classifier
from common.train_utils import count_parameters


def main():
    model = PointNet2Classifier(
        num_classes=NUM_CLASSES,
    )

    dummy_points = torch.randn(4, NUM_POINTS, 3)

    logits = model(dummy_points)

    print(model)
    print(f"Input shape  : {dummy_points.shape}")
    print(f"Output shape : {logits.shape}")
    print(f"Parameters   : {count_parameters(model):,}")


if __name__ == "__main__":
    main()
