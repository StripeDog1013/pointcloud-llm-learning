"""Point Transformerのデータセットとミニバッチを確認する。"""

import config
from dataset_utils import farthest_point_sample_numpy
from common.classification_data import ClassificationData

data = ClassificationData(config, sample_points=farthest_point_sample_numpy)
get_class_names = data.get_class_names
get_datasets = data.get_datasets
get_dataloaders = data.get_dataloaders
main = data.check


if __name__ == "__main__":
    main()
