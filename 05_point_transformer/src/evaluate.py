"""学習済みPoint Transformer分類モデルを評価する。"""

from dataset import data
from model import PointTransformerClassifier
from common.classification_cli import evaluate


def main():
    evaluate(data, PointTransformerClassifier)


if __name__ == "__main__":
    main()
