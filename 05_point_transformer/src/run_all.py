"""Point Transformerのデータ確認から推論までを順に実行する。"""

import config
import dataset
import evaluate
import inference
import model
import train
import visualize_samples
from common.classification_cli import run_all


def main():
    run_all(
        config.MODEL_TITLE, dataset.main, model.main, visualize_samples.main,
        train.main, evaluate.main, inference.main,
    )


if __name__ == "__main__":
    main()
