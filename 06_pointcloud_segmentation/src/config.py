"""
config.py

PointNet++ Segmentation設定
"""

import sys
from pathlib import Path

SECTION = Path(__file__).resolve().parents[1]
sys.path.append(str(SECTION.parent))
from common.defaults import (
    CUDA_ID, LEARNING_RATE, NUM_WORKERS, RANDOM_SEED, WEIGHT_DECAY,
    SA1_NUM_POINTS, SA1_NUM_SAMPLES, SA1_RADIUS,
    SA2_NUM_POINTS, SA2_NUM_SAMPLES, SA2_RADIUS,
)

# ==============================================================================
# Dataset
# ==============================================================================

# ShapeNet Part
DATASET_TYPE = "shapenet_part"

# 学習対象カテゴリ
#
# None:
#   全16カテゴリ
#
# ["Chair"]:
#   Chairのみ
#
# ["Airplane", "Chair"]:
#   複数カテゴリ
CATEGORIES = None

DATA_ROOT = "../data"

NUM_POINTS = 2048

# ==============================================================================
# Category
# ==============================================================================

# ShapeNet Partの物体カテゴリ数
NUM_CLASSES = 16

# 部品ラベル総数
#
# ShapeNet Partでは全カテゴリ合計50クラス
NUM_PART_CLASSES = 50

# ==============================================================================
# PointNet++
# ==============================================================================

# Set Abstraction

SA_CONFIG = [
    {
        "npoint": SA1_NUM_POINTS,
        "radius": SA1_RADIUS,
        "nsample": SA1_NUM_SAMPLES,
        "mlp": [64, 64, 128],
    },
    {
        "npoint": SA2_NUM_POINTS,
        "radius": SA2_RADIUS,
        "nsample": SA2_NUM_SAMPLES,
        "mlp": [128, 128, 256],
    },
]

# ==============================================================================
# Feature Propagation
# ==============================================================================

GLOBAL_SA_MLP = [256, 512, 1024]

FP_MLP_CHANNELS = [
    [256, 256],        # 1点 → 128点
    [256, 128],        # 128点 → 512点
    [128, 128, 128],   # 512点 → 2048点
]

DROPOUT = 0.5
INTERPOLATION_K = 3

# ==============================================================================
# Training
# ==============================================================================

MODEL_NAME = "pointnet2_segmentation"

BATCH_SIZE = 16

EPOCHS = 200

# ==============================================================================
# Checkpoint
# ==============================================================================

CHECKPOINT_DIR = "../checkpoints"

CHECKPOINT_NAME = "pointnet2_segmentation_best.pth"

# ==============================================================================
# Log
# ==============================================================================

LOG_DIR = "../logs"

# ==============================================================================
# Output
# ==============================================================================

OUTPUT_DIR = "../outputs"