"""
config.py

プロジェクト共通設定
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from common.classification import checkpoint_name
from common.classification_data import class_names

SECTION = Path(__file__).resolve().parents[1]

# ==============================================================================
# GPU設定
# ==============================================================================

# 使用する論理CUDAデバイスID
CUDA_ID = 0

# CUDA_VISIBLE_DEVICESで指定する物理GPU ID
PHYSICAL_CUDA_ID = 0

# Trueの場合、CUDA_VISIBLE_DEVICESを設定してGPUを固定する
USE_CUDA_VISIBLE_DEVICES = True

# ==============================================================================
# Dataset
# ==============================================================================

DATASET_TYPE = "modelnet10"  # modelnet10 / modelnet40 / folder
TRAIN_DIR = SECTION / "data/train"
TEST_DIR = SECTION / "data/test"
NUM_POINTS = 1024
NUM_CLASSES = len(class_names(DATASET_TYPE, TRAIN_DIR))

# ==============================================================================
# Model
# ==============================================================================

MODEL_NAME = "dgcnn"

# ------------------------------------------------------------------------------
# kNN
# ------------------------------------------------------------------------------

# k近傍探索で使用する近傍点数
K = 20

# ------------------------------------------------------------------------------
# EdgeConv
# ------------------------------------------------------------------------------

# EdgeConvブロック数
NUM_EDGE_CONV_BLOCKS = 4

# 各EdgeConvの出力チャネル数
EDGE_CONV_CHANNELS = [
    64,
    64,
    128,
    256,
]

# Global Feature次元
EMBEDDING_DIM = 1024

# Dropout率
DROPOUT = 0.5

# ==============================================================================
# Training
# ==============================================================================

BATCH_SIZE = 32

EPOCHS = 100

LEARNING_RATE = 1e-3

WEIGHT_DECAY = 1e-4

NUM_WORKERS = 4

RANDOM_SEED = 42

# ==============================================================================
# Checkpoint
# ==============================================================================

CHECKPOINT_DIR = SECTION / "checkpoints"
CHECKPOINT_NAME = checkpoint_name(MODEL_NAME, DATASET_TYPE)

# ==============================================================================
# Log
# ==============================================================================

LOG_DIR = "../logs"

# ==============================================================================
# Output
# ==============================================================================

OUTPUT_DIR = "../outputs"
