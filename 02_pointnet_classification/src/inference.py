"""学習済みPointNetで1つの点群ファイルを分類する。"""

from dataset import data
from model import PointNetClassifier
from common.classification_cli import inference


def main():
    inference(data, PointNetClassifier)


if __name__ == "__main__":
    main()
