"""03の重みと、07で生成するEmbedding・検索索引の保存先。"""

from pathlib import Path

from common.path_utils import checkpoint_name, get_project_root

CHECKPOINT_DIR = get_project_root() / "03_pointnet2_classification/checkpoints"
SECTION07 = get_project_root() / "07_pointcloud_embedding_faiss"
EMBEDDING_DIR = SECTION07 / "embeddings"
EMBEDDING_FILE = EMBEDDING_DIR / "embeddings.npy"
LABEL_FILE = EMBEDDING_DIR / "labels.npy"
INDEX_FILE = EMBEDDING_DIR / "indices.npy"
FAISS_INDEX_DIR = SECTION07 / "faiss_index"


def pointnet2_checkpoint(dataset_type: str) -> Path:
    return CHECKPOINT_DIR / checkpoint_name("pointnet2", dataset_type)


def faiss_index_path(index_type: str) -> Path:
    return FAISS_INDEX_DIR / f"{index_type}.index"
