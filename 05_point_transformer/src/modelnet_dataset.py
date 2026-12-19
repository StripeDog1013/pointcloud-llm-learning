"""分類用のModelNetデータセット。クラス順と前処理は全章で共通。"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from common.modelnet import (
    MODELNET10_CLASS_NAMES,
    MODELNET40_CLASS_NAMES,
    ModelNetDataset as BaseModelNetDataset,
)
from config import NUM_POINTS


class ModelNetDataset(BaseModelNetDataset):
    def __init__(self, root_dir="../data", train=True, num_points=NUM_POINTS, name="10"):
        super().__init__(root_dir, train, num_points, name)
