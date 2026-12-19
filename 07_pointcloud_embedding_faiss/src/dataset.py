"""ModelNetを07のEmbeddingと同じtrain、testの順で結合する。"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from torch.utils.data import ConcatDataset

from common.modelnet import (
    MODELNET10_CLASS_NAMES,
    MODELNET40_CLASS_NAMES,
    ModelNetSplit as ModelNetDataset,
    modelnet_names,
)

if __package__:
    from .config import DATASET_TYPE, NUM_POINTS, TEST_DIR, TRAIN_DIR
else:
    from config import DATASET_TYPE, NUM_POINTS, TEST_DIR, TRAIN_DIR


def create_dataset(split: str) -> ModelNetDataset:
    data_dir = TRAIN_DIR if split.lower() == "train" else TEST_DIR
    return ModelNetDataset(data_dir, DATASET_TYPE, split, NUM_POINTS)


def get_datasets() -> tuple[ModelNetDataset, ModelNetDataset]:
    return create_dataset("train"), create_dataset("test")


def get_all_dataset() -> ConcatDataset:
    return ConcatDataset(get_datasets())


def get_class_names() -> list[str]:
    return modelnet_names(DATASET_TYPE)
