"""Point Transformerによる点群分類の設定。"""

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

MODEL_TITLE = "Point Transformer"
MODEL_NAME = "point_transformer"

# 各ステージの点数
STAGE_NUM_POINTS = [
    1024,
    256,
    64,
    16,
    4,
]

# 各ステージの特徴次元
STAGE_DIMS = [
    64,
    128,
    256,
    512,
    1024,
]

# Point Transformer Block数
STAGE_DEPTHS = [
    1,
    1,
    1,
    1,
    1,
]

# ------------------------------------------------------------------------------
# Neighborhood
# ------------------------------------------------------------------------------

# k近傍探索
K = 16

# Transition Downの近傍数
TRANSITION_K = 16

# ------------------------------------------------------------------------------
# Feature Embedding
# ------------------------------------------------------------------------------

INPUT_DIM = 3

# ------------------------------------------------------------------------------
# Point Transformer
# ------------------------------------------------------------------------------


ATTENTION_DROPOUT = 0.1

DROPOUT = 0.1

EPOCHS = 100
CHECKPOINT_DIR = SECTION / "checkpoints"
CHECKPOINT_NAME = checkpoint_name(MODEL_NAME, DATASET_TYPE)
LOG_DIR = SECTION / "logs"
OUTPUT_DIR = SECTION / "outputs"
