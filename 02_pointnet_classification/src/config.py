"""PointNetによる点群分類の設定。"""

import sys
from pathlib import Path

SECTION = Path(__file__).resolve().parents[1]
sys.path.append(str(SECTION.parent))
from common.classification_data import class_names
from common.defaults import (
    BATCH_SIZE, CUDA_ID, LEARNING_RATE, NUM_POINTS, NUM_WORKERS, RANDOM_SEED, WEIGHT_DECAY,
)
from common.path_utils import checkpoint_name

DATASET_TYPE = "modelnet10"  # modelnet10 / modelnet40 / folder
TRAIN_DIR = SECTION / "data/train"
TEST_DIR = SECTION / "data/test"
NUM_CLASSES = len(class_names(DATASET_TYPE, TRAIN_DIR))

MODEL_TITLE = "PointNet"
MODEL_NAME = "pointnet"
REGULARIZATION_WEIGHT = 0.001

EPOCHS = 50
CHECKPOINT_DIR = SECTION / "checkpoints"
CHECKPOINT_NAME = checkpoint_name(MODEL_NAME, DATASET_TYPE)
LOG_DIR = SECTION / "logs"
OUTPUT_DIR = SECTION / "outputs"
