"""学習済みPointNet++分類モデルを評価する。"""

from dataset import data
from model import PointNet2Classifier
from common.classification_cli import evaluate


def main():
    evaluate(data, PointNet2Classifier)


if __name__ == "__main__":
    main()
