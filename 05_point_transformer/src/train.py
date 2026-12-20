"""Point Transformer分類モデルを学習する。"""

import config
from dataset import data
from model import PointTransformerClassifier
from common.classification_cli import train


def main():
    train(
        data, PointTransformerClassifier,
        extra_params={
            "stage_num_points": config.STAGE_NUM_POINTS,
            "stage_dims": config.STAGE_DIMS,
            "stage_depths": config.STAGE_DEPTHS,
            "k": config.K,
            "transition_k": config.TRANSITION_K,
            "attention_dropout": config.ATTENTION_DROPOUT,
            "dropout": config.DROPOUT,
        },
    )


if __name__ == "__main__":
    main()
