"""学習済みPointNet分類モデルを評価する。"""

from dataset import data
from model import PointNetClassifier, regularization
from common.classification_cli import evaluate


def main():
    evaluate(data, PointNetClassifier, regularization=regularization)


if __name__ == "__main__":
    main()
