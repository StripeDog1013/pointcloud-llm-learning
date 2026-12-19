"""
config.py

08_pointcloud_rag 共通設定
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from common.modelnet import modelnet_names, modelnet_root

SECTION = Path(__file__).resolve().parents[1]
ROOT = SECTION.parent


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

DATASET_TYPE = "modelnet40"  # modelnet10 / modelnet40
NUM_CLASSES = len(modelnet_names(DATASET_TYPE))
TRAIN_DIR = TEST_DIR = modelnet_root(DATASET_TYPE)

NUM_POINTS = 1024


# ==============================================================================
# PointNet++
# ==============================================================================

MODEL_NAME = "pointnet2"

# ------------------------------------------------------------------------------
# Set Abstraction Layer 1
# ------------------------------------------------------------------------------

SA1_NUM_POINTS = 512

SA1_RADIUS = 0.20

SA1_NUM_SAMPLES = 32

# ------------------------------------------------------------------------------
# Set Abstraction Layer 2
# ------------------------------------------------------------------------------

SA2_NUM_POINTS = 128

SA2_RADIUS = 0.40

SA2_NUM_SAMPLES = 64


# ==============================================================================
# Embedding
# ==============================================================================

EMBEDDING_DIM = 1024

NORMALIZE_EMBEDDING = True

EMBEDDING_DIR = ROOT / "07_pointcloud_embedding_faiss/embeddings"

EMBEDDING_FILE = (
    f"{EMBEDDING_DIR}/embeddings.npy"
)

LABEL_FILE = (
    f"{EMBEDDING_DIR}/labels.npy"
)

INDEX_FILE = (
    f"{EMBEDDING_DIR}/indices.npy"
)


# ==============================================================================
# PointNet++ Checkpoint
# ==============================================================================

CHECKPOINT_DIR = ROOT / "03_pointnet2_classification/checkpoints"

CHECKPOINT_NAME = (
    "pointnet2_best_10.pth"
    if DATASET_TYPE == "modelnet10"
    else "pointnet2_best_40.pth"
)

CHECKPOINT_PATH = (
    f"{CHECKPOINT_DIR}/{CHECKPOINT_NAME}"
)


# ==============================================================================
# FAISS
# ==============================================================================

FAISS_INDEX_DIR = ROOT / "07_pointcloud_embedding_faiss/faiss_index"

INDEX_TYPE = "flat_l2"  # 07と同じ flat_l2 / flat_ip を指定
FAISS_INDEX_FILE = f"{FAISS_INDEX_DIR}/{INDEX_TYPE}.index"

# 取得する類似点群数
TOP_K = 5


# ==============================================================================
# Knowledge Base
# ==============================================================================

KNOWLEDGE_DIR = SECTION / "data/knowledge"

# 既存の利用者が作成したファイルを優先し、なければ同梱の説明を使う。
KNOWLEDGE_FILE = KNOWLEDGE_DIR / f"modelnet_knowledge{NUM_CLASSES}.json"
if not KNOWLEDGE_FILE.is_file():
    KNOWLEDGE_FILE = SECTION / "knowledge/modelnet.json"


# ==============================================================================
# LLM
# ==============================================================================

# Hugging Faceモデル
LLM_MODEL_NAME = (
    "Qwen/Qwen2.5-0.5B-Instruct"
)

# 生成する最大トークン数
LLM_MAX_NEW_TOKENS = 256

# Sampling
LLM_DO_SAMPLE = False

# Samplingを有効にした場合に使用
LLM_TEMPERATURE = 0.7

LLM_TOP_P = 0.9


# ==============================================================================
# RAG
# ==============================================================================

# Promptへ渡す検索結果数
RAG_TOP_K = 3

# 検索結果にスコアを含める
INCLUDE_SEARCH_SCORE = True

# System Prompt
SYSTEM_PROMPT = """
あなたは3次元点群データを解析するアシスタントです。

検索された類似点群とKnowledge Baseの情報を根拠として、
ユーザーの質問に簡潔かつ正確に回答してください。

検索結果だけでは判断できない場合は、
推測で断定せず、その旨を説明してください。
""".strip()


# ==============================================================================
# DataLoader
# ==============================================================================

BATCH_SIZE = 32

NUM_WORKERS = 4

RANDOM_SEED = 42


# ==============================================================================
# Log
# ==============================================================================

LOG_DIR = "../logs"


# ==============================================================================
# Output
# ==============================================================================

OUTPUT_DIR = "../outputs"
