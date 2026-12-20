"""DGCNN分類モデルを学習する。"""

from dataset import data
from model import DGCNNClassifier
from common.classification_cli import train


def main():
    train(data, DGCNNClassifier)


if __name__ == "__main__":
    main()
