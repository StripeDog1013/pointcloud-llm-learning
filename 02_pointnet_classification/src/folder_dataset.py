"""自前データ用の分類Dataset。ここで章ごとのサンプリングを選ぶ。"""

from config import NUM_POINTS
from dataset_utils import sample_points_numpy
from common.classification_data import PointCloudFolderDataset as BaseFolderDataset


class PointCloudFolderDataset(BaseFolderDataset):
    sample_points = staticmethod(sample_points_numpy)

    def __init__(self, root_dir, num_points=NUM_POINTS, class_names=None):
        super().__init__(root_dir, num_points, class_names)
