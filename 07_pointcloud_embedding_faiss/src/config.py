"""PointNet++の特徴抽出とFAISSの設定。"""

import sys
from pathlib import Path

SECTION = Path(__file__).resolve().parents[1]
sys.path.append(str(SECTION.parent))
from common.defaults import BATCH_SIZE, CUDA_ID, EMBEDDING_DIM, NUM_POINTS, NUM_WORKERS, RANDOM_SEED
from common.embedding_paths import (
    EMBEDDING_FILE, INDEX_FILE, LABEL_FILE, faiss_index_path, pointnet2_checkpoint,
)
from common.modelnet import modelnet_names, modelnet_root

DATASET_TYPE = "modelnet40"  # modelnet10 / modelnet40
NUM_CLASSES = len(modelnet_names(DATASET_TYPE))
TRAIN_DIR = TEST_DIR = modelnet_root(DATASET_TYPE)
CHECKPOINT_PATH = pointnet2_checkpoint(DATASET_TYPE)

NORMALIZE_EMBEDDING = True
INDEX_TYPE = "flat_l2"  # 07と08で同じ flat_l2 / flat_ip を指定
FAISS_INDEX_FILE = faiss_index_path(INDEX_TYPE)
TOP_K = 5

# Embeddingの生成時に使用する物理GPUを固定する。
PHYSICAL_CUDA_ID = 0
USE_CUDA_VISIBLE_DEVICES = True
USE_GPU = False  # faiss-gpuを使用する場合のみTrue
