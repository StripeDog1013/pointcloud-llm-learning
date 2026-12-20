"""Point Cloud RAGの設定。"""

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
