"""学習済みPointNet++で1つの点群ファイルを分類する。"""

from dataset import data
from model import PointNet2Classifier
from common.classification_cli import inference


def main():
    inference(data, PointNet2Classifier)


if __name__ == "__main__":
    main()
