"""
build_embeddings.py

学習済みPointNet++を使用して、
ModelNetデータセットのEmbeddingを生成する。
"""

import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import (
    BATCH_SIZE,
    CUDA_ID,
    EMBEDDING_FILE,
    INDEX_FILE,
    LABEL_FILE,
    NORMALIZE_EMBEDDING,
    NUM_CLASSES,
    NUM_WORKERS,
    PHYSICAL_CUDA_ID,
    POINTNET2_CHECKPOINT_PATH,
    RANDOM_SEED,
    USE_CUDA_VISIBLE_DEVICES,
)


# ==============================================================================
# GPU設定
# ==============================================================================

if USE_CUDA_VISIBLE_DEVICES:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(
        PHYSICAL_CUDA_ID
    )


from model import PointNet2Classifier  # noqa: E402

from dataset import get_all_dataset  # noqa: E402
from embedding_model import (  # noqa: E402
    create_embedding_model,
    freeze_backbone,
)


from common.device import get_torch_device
from common.train_utils import (
    extract_state_dict,
    load_checkpoint,
    remove_module_prefix,
    seed_everything as set_random_seed,
)


def get_device() -> torch.device:
    return get_torch_device(CUDA_ID)


def load_backbone(device: torch.device) -> PointNet2Classifier:
    """03の学習済み重みを読み込んで評価モードにする。"""
    model = PointNet2Classifier(num_classes=NUM_CLASSES)
    load_checkpoint(model, None, POINTNET2_CHECKPOINT_PATH)
    return model.to(device).eval()


# ==============================================================================
# Embedding抽出
# ==============================================================================

@torch.inference_mode()
def extract_embeddings(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """
    データセット全体からEmbeddingを抽出する。

    Returns
    -------
    embeddings:
        shape = (データ数, 1024)

    labels:
        shape = (データ数,)

    indices:
        shape = (データ数,)
    """
    embedding_batches: list[np.ndarray] = []
    label_batches: list[np.ndarray] = []

    for points, labels in tqdm(
        dataloader,
        desc="Embedding生成",
    ):
        points = points.to(
            device,
            non_blocking=True,
        )
        # (B, N, 3)

        embeddings = model(points)
        # (B, N, 3) -> (B, 1024)

        embedding_batches.append(
            embeddings
            .detach()
            .cpu()
            .numpy()
            .astype(
                np.float32,
                copy=False,
            )
        )

        label_batches.append(
            labels
            .detach()
            .cpu()
            .numpy()
            .astype(
                np.int64,
                copy=False,
            )
        )

    if not embedding_batches:
        raise RuntimeError(
            "Embeddingを1件も生成できませんでした。"
        )

    embeddings = np.concatenate(
        embedding_batches,
        axis=0,
    )
    # [(B, 1024), ...] -> (全データ数, 1024)

    labels = np.concatenate(
        label_batches,
        axis=0,
    )
    # [(B,), ...] -> (全データ数,)

    indices = np.arange(
        len(embeddings),
        dtype=np.int64,
    )
    # (全データ数,)

    embeddings = np.ascontiguousarray(
        embeddings,
        dtype=np.float32,
    )

    return (
        embeddings,
        labels,
        indices,
    )


# ==============================================================================
# 保存
# ==============================================================================

def save_embedding_data(
    embeddings: np.ndarray,
    labels: np.ndarray,
    indices: np.ndarray,
) -> None:
    """
    Embedding・ラベル・Datasetインデックスを保存する。
    """
    embedding_path = Path(
        EMBEDDING_FILE
    )
    label_path = Path(
        LABEL_FILE
    )
    index_path = Path(
        INDEX_FILE
    )

    for path in (
        embedding_path,
        label_path,
        index_path,
    ):
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

    np.save(
        embedding_path,
        embeddings,
    )

    np.save(
        label_path,
        labels,
    )

    np.save(
        index_path,
        indices,
    )


# ==============================================================================
# Main
# ==============================================================================

def main() -> None:
    """
    Embedding生成処理を実行する。
    """
    set_random_seed(
        RANDOM_SEED
    )

    device = get_device()

    print("=" * 70)
    print("PointNet++ Embedding生成")
    print("=" * 70)
    print(f"Device     : {device}")
    print(f"Checkpoint : {POINTNET2_CHECKPOINT_PATH}")

    dataset = get_all_dataset()

    print(f"Dataset数  : {len(dataset)}")

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(
            device.type == "cuda"
        ),
        persistent_workers=(
            NUM_WORKERS > 0
        ),
        drop_last=False,
    )

    backbone = load_backbone(
        device=device,
    )

    embedding_model = create_embedding_model(
        backbone=backbone,
        normalize=NORMALIZE_EMBEDDING,
    )

    freeze_backbone(
        embedding_model
    )

    embedding_model.to(device)
    embedding_model.eval()

    embeddings, labels, indices = (
        extract_embeddings(
            model=embedding_model,
            dataloader=dataloader,
            device=device,
        )
    )

    save_embedding_data(
        embeddings=embeddings,
        labels=labels,
        indices=indices,
    )

    print("-" * 70)
    print(
        f"Embeddings : {embeddings.shape} "
        f"{embeddings.dtype}"
    )
    print(
        f"Labels     : {labels.shape} "
        f"{labels.dtype}"
    )
    print(
        f"Indices    : {indices.shape} "
        f"{indices.dtype}"
    )
    print("-" * 70)
    print(f"保存先: {Path(EMBEDDING_FILE).parent}")
    print("Embedding生成が完了しました。")


if __name__ == "__main__":
    main()
