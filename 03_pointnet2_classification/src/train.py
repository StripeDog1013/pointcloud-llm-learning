"""PointNet++分類モデルを学習する。"""

from dataset import data
from model import PointNet2Classifier
from common.classification_cli import train


def main():
    train(data, PointNet2Classifier)


if __name__ == "__main__":
    main()
