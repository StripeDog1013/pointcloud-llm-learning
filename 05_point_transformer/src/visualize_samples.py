"""Point Transformerのデータセットから1件を可視化する。"""

from dataset import data
from common.classification_cli import visualize_samples


def main():
    visualize_samples(data)


if __name__ == "__main__":
    main()
