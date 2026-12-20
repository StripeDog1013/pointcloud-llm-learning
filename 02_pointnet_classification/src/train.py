"""PointNet分類モデルを学習する。"""

import config
from dataset import data
from model import PointNetClassifier, regularization
from common.classification_cli import train


def main():
    train(
        data, PointNetClassifier, regularization=regularization,
        extra_params={
            "dataset": config.DATASET_TYPE,
            "regularization_weight": config.REGULARIZATION_WEIGHT,
        },
    )


if __name__ == "__main__":
    main()
