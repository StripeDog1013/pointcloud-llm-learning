"""学習済みDGCNNで1つの点群ファイルを分類する。"""

from dataset import data
from model import DGCNNClassifier
from common.classification_cli import inference


def main():
    inference(data, DGCNNClassifier)


if __name__ == "__main__":
    main()
