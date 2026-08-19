"""
query.py

Point Cloud RAGの実行エントリーポイント。

既存のModelNet40データ:
../../02_pointnet_classification/data/ModelNet40

を再利用する。
"""

from pathlib import Path

import torch
from torch.utils.data import ConcatDataset

from config import (
    CHECKPOINT_PATH,
    CUDA_ID,
    NORMALIZE_EMBEDDING,
    NUM_CLASSES,
    NUM_POINTS,
    RAG_TOP_K,
)
from dataset import ModelNetDataset
from embedding_model import (
    create_embedding_model,
    freeze_backbone,
)
from knowledge_base import KnowledgeBase
from llm import LocalLLM
from model import PointNet2Classifier
from rag_pipeline import (
    PointCloudRAGPipeline,
    print_rag_result,
)
from retriever import PointCloudRetriever


# ==============================================================================
# ModelNet40共有データ
# ==============================================================================

MODELNET40_ROOT = Path(
    "../../02_pointnet_classification/data/ModelNet40"
).resolve()


# ==============================================================================
# Device
# ==============================================================================

def get_device() -> torch.device:
    """
    使用デバイスを取得する。
    """
    if torch.cuda.is_available():
        return torch.device(
            f"cuda:{CUDA_ID}"
        )

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


# ==============================================================================
# Dataset
# ==============================================================================

def create_dataset() -> ConcatDataset:
    """
    02_pointnet_classificationで取得済みの
    ModelNet40を利用する。

    Returns
    -------
    ConcatDataset

        train + test を結合したDataset。
    """
    if not MODELNET40_ROOT.exists():
        raise FileNotFoundError(
            "ModelNet40が見つかりません。"
            f"\npath: {MODELNET40_ROOT}"
        )

    train_dataset = ModelNetDataset(
        data_dir=MODELNET40_ROOT,
        dataset_type="modelnet40",
        split="train",
        num_points=NUM_POINTS,
    )

    test_dataset = ModelNetDataset(
        data_dir=MODELNET40_ROOT,
        dataset_type="modelnet40",
        split="test",
        num_points=NUM_POINTS,
    )

    dataset = ConcatDataset(
        [
            train_dataset,
            test_dataset,
        ]
    )

    return dataset


# ==============================================================================
# Checkpoint
# ==============================================================================

def extract_state_dict(
    checkpoint,
) -> dict[str, torch.Tensor]:
    """
    Checkpointからstate_dictを取得する。
    """
    if not isinstance(
        checkpoint,
        dict,
    ):
        raise TypeError(
            "Checkpoint must be a dictionary."
        )

    for key in (
        "model_state_dict",
        "state_dict",
        "model",
    ):
        state_dict = checkpoint.get(
            key
        )

        if isinstance(
            state_dict,
            dict,
        ):
            return state_dict

    if all(
        isinstance(
            value,
            torch.Tensor,
        )
        for value in checkpoint.values()
    ):
        return checkpoint

    raise KeyError(
        "state_dict could not be found "
        "in checkpoint."
    )


def remove_module_prefix(
    state_dict: dict[
        str,
        torch.Tensor,
    ],
) -> dict[
    str,
    torch.Tensor,
]:
    """
    DataParallel/DDPで付与されたmodule.を削除する。
    """
    return {
        key.removeprefix(
            "module."
        ): value
        for key, value
        in state_dict.items()
    }


def load_backbone(
    device: torch.device,
) -> PointNet2Classifier:
    """
    学習済みPointNet++を読み込む。
    """
    checkpoint_path = Path(
        CHECKPOINT_PATH
    ).resolve()

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            "Checkpoint not found: "
            f"{checkpoint_path}"
        )

    model = PointNet2Classifier(
        num_classes=NUM_CLASSES,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    state_dict = extract_state_dict(
        checkpoint
    )

    state_dict = remove_module_prefix(
        state_dict
    )

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model.to(
        device
    )

    model.eval()

    return model


# ==============================================================================
# RAG Pipeline
# ==============================================================================

def create_pipeline(
    device: torch.device,
) -> PointCloudRAGPipeline:
    """
    Point Cloud RAG Pipelineを生成する。
    """
    backbone = load_backbone(
        device=device
    )

    embedding_model = create_embedding_model(
        backbone=backbone,
        normalize=NORMALIZE_EMBEDDING,
    )

    freeze_backbone(
        embedding_model
    )

    embedding_model.to(
        device
    )
    embedding_model.eval()

    retriever = PointCloudRetriever()

    knowledge_base = KnowledgeBase()

    llm = LocalLLM(
        device=device
    )

    pipeline = PointCloudRAGPipeline(
        embedding_model=embedding_model,
        retriever=retriever,
        knowledge_base=knowledge_base,
        llm=llm,
        device=device,
    )

    return pipeline


# ==============================================================================
# Main
# ==============================================================================

def main() -> None:
    """
    Dataset内の点群を使ってRAGを実行する。
    """
    device = get_device()

    print("=" * 70)
    print("Point Cloud RAG")
    print("=" * 70)

    print(f"Device          : {device}")
    print(f"ModelNet40 root : {MODELNET40_ROOT}")

    dataset = create_dataset()

    print(
        f"Dataset size    : {len(dataset)}"
    )

    pipeline = create_pipeline(
        device=device
    )

    while True:
        print()

        user_input = input(
            "Dataset Index "
            f"(0-{len(dataset) - 1}, q=終了): "
        ).strip()

        if user_input.lower() == "q":
            break

        try:
            dataset_index = int(
                user_input
            )
        except ValueError:
            print(
                "整数またはqを入力してください。"
            )
            continue

        if not (
            0
            <= dataset_index
            < len(dataset)
        ):
            print(
                "Dataset Indexが範囲外です。"
            )
            continue

        points, label = dataset[
            dataset_index
        ]

        # points : (NUM_POINTS, 3)
        # label  : scalar

        print()
        print(
            f"Ground Truth Label : "
            f"{int(label)}"
        )
        print(
            f"Point shape        : "
            f"{tuple(points.shape)}"
        )

        question = input(
            "質問: "
        ).strip()

        if not question:
            print(
                "質問を入力してください。"
            )
            continue

        result = pipeline.run(
            points=points,
            question=question,
            top_k=RAG_TOP_K,
        )

        print()

        print_rag_result(
            result
        )


if __name__ == "__main__":
    main()