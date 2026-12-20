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

import config
from config import BATCH_SIZE, EMBEDDING_FILE, INDEX_FILE, LABEL_FILE, NUM_WORKERS
from common.device import get_torch_device
from common.embedding_model import load_embedding_model
from common.modelnet import combined_modelnet
from common.train_utils import seed_everything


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
    if config.USE_CUDA_VISIBLE_DEVICES:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(config.PHYSICAL_CUDA_ID)
    seed_everything(config.RANDOM_SEED)
    device = get_torch_device(config.CUDA_ID)

    print("=" * 70)
    print("PointNet++ Embedding生成")
    print("=" * 70)
    print(f"Device     : {device}")
    print(f"Checkpoint : {config.CHECKPOINT_PATH}")

    dataset = combined_modelnet(config)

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

    embedding_model = load_embedding_model(config, device)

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
