"""学習済みDGCNN分類モデルを評価する。"""

from dataset import data
from model import DGCNNClassifier
from common.classification_cli import evaluate


def main():
    evaluate(data, DGCNNClassifier)


if __name__ == "__main__":
    main()
