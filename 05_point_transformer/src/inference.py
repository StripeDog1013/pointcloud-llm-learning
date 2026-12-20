"""学習済みPoint Transformerで1つの点群ファイルを分類する。"""

from dataset import data
from model import PointTransformerClassifier
from common.classification_cli import inference


def main():
    inference(data, PointTransformerClassifier)


if __name__ == "__main__":
    main()
