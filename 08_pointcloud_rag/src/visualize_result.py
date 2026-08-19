"""
visualize_result.py

Point Cloud RAGの検索結果をOpen3Dで可視化する。

表示:
- Query点群
- FAISSで検索された類似点群

コンソール:
- Ground Truth
- Retrieval結果
- LLM回答
"""

from pathlib import Path

import numpy as np
import open3d as o3d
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
    RAGResult,
)
from retriever import PointCloudRetriever


# ==============================================================================
# Dataset
# ==============================================================================

MODELNET40_ROOT = Path(
    "../../02_pointnet_classification/data/ModelNet40"
).resolve()


# ==============================================================================
# Visualization
# ==============================================================================

POINT_CLOUD_SPACING = 3.0

QUERY_COLOR = [
    1.0,
    0.3,
    0.3,
]

RESULT_COLOR = [
    0.3,
    0.7,
    1.0,
]


MODELNET40_CLASS_NAMES = [
    "airplane",
    "bathtub",
    "bed",
    "bench",
    "bookshelf",
    "bottle",
    "bowl",
    "car",
    "chair",
    "cone",
    "cup",
    "curtain",
    "desk",
    "door",
    "dresser",
    "flower_pot",
    "glass_box",
    "guitar",
    "keyboard",
    "lamp",
    "laptop",
    "mantel",
    "monitor",
    "night_stand",
    "person",
    "piano",
    "plant",
    "radio",
    "range_hood",
    "sink",
    "sofa",
    "stairs",
    "stool",
    "table",
    "tent",
    "toilet",
    "tv_stand",
    "vase",
    "wardrobe",
    "xbox",
]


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
    02_pointnet_classificationにある
    ModelNet40を再利用する。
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

    return ConcatDataset(
        [
            train_dataset,
            test_dataset,
        ]
    )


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
        isinstance(value, torch.Tensor)
        for value in checkpoint.values()
    ):
        return checkpoint

    raise KeyError(
        "state_dict could not be found."
    )


def remove_module_prefix(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """
    DataParallel/DDPのmodule.を削除する。
    """
    return {
        key.removeprefix("module."): value
        for key, value
        in state_dict.items()
    }


def load_backbone(
    device: torch.device,
) -> PointNet2Classifier:
    """
    PointNet++の学習済みモデルを読み込む。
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

    model.to(device)
    model.eval()

    return model


# ==============================================================================
# Pipeline
# ==============================================================================

def create_pipeline(
    device: torch.device,
) -> PointCloudRAGPipeline:
    """
    RAG Pipelineを生成する。
    """
    backbone = load_backbone(
        device
    )

    embedding_model = (
        create_embedding_model(
            backbone=backbone,
            normalize=NORMALIZE_EMBEDDING,
        )
    )

    freeze_backbone(
        embedding_model
    )

    embedding_model.to(device)
    embedding_model.eval()

    retriever = PointCloudRetriever()

    knowledge_base = KnowledgeBase()

    llm = LocalLLM(
        device=device
    )

    return PointCloudRAGPipeline(
        embedding_model=embedding_model,
        retriever=retriever,
        knowledge_base=knowledge_base,
        llm=llm,
        device=device,
    )


# ==============================================================================
# Open3D
# ==============================================================================

def create_point_cloud(
    points: torch.Tensor,
    color: list[float],
    offset_x: float = 0.0,
) -> o3d.geometry.PointCloud:
    """
    TensorからOpen3D PointCloudを生成する。

    Parameters
    ----------
    points:
        shape = (N, 3)
    """
    points_np = (
        points.detach()
        .cpu()
        .numpy()
        .astype(np.float64)
        .copy()
    )
    # (N, 3)

    points_np[:, 0] += (
        offset_x
    )

    point_cloud = (
        o3d.geometry.PointCloud()
    )

    point_cloud.points = (
        o3d.utility.Vector3dVector(
            points_np
        )
    )

    point_cloud.paint_uniform_color(
        color
    )

    return point_cloud


def visualize_rag_result(
    query_points: torch.Tensor,
    result: RAGResult,
    dataset,
) -> None:
    """
    Queryと検索結果を横並び表示する。
    """
    geometries = []

    query_cloud = create_point_cloud(
        points=query_points,
        color=QUERY_COLOR,
        offset_x=0.0,
    )

    geometries.append(
        query_cloud
    )

    for rank, retrieval in enumerate(
        result.retrieval_results,
        start=1,
    ):
        dataset_index = (
            retrieval.dataset_index
        )

        points, _ = dataset[
            dataset_index
        ]
        # points : (N, 3)

        cloud = create_point_cloud(
            points=points,
            color=RESULT_COLOR,
            offset_x=(
                rank
                * POINT_CLOUD_SPACING
            ),
        )

        geometries.append(
            cloud
        )

    o3d.visualization.draw_geometries(
        geometries,
        window_name="Point Cloud RAG Result",
        width=1400,
        height=800,
    )


# ==============================================================================
# Result表示
# ==============================================================================

def print_result(
    query_label: int,
    result: RAGResult,
) -> None:
    """
    Retrieval結果とLLM回答を表示する。
    """
    print()

    print("=" * 70)
    print("Query")
    print("=" * 70)

    print(
        f"Ground Truth : "
        f"{MODELNET40_CLASS_NAMES[query_label]}"
    )

    print()

    print("=" * 70)
    print("Retrieval Results")
    print("=" * 70)

    for knowledge in (
        result.retrieved_knowledge
    ):
        print(
            f"Rank {knowledge.rank:2d} | "
            f"Class={knowledge.name:15s} | "
            f"Score={knowledge.score:.6f}"
        )

    print()

    print("=" * 70)
    print("LLM Answer")
    print("=" * 70)

    print(
        result.answer
    )


# ==============================================================================
# Main
# ==============================================================================

def main() -> None:
    """
    Point Cloud RAGを実行し、
    検索結果をOpen3Dで可視化する。
    """
    device = get_device()

    print("=" * 70)
    print("Point Cloud RAG Visualization")
    print("=" * 70)

    print(
        f"Device          : {device}"
    )
    print(
        f"ModelNet40 root : "
        f"{MODELNET40_ROOT}"
    )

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
            0 <= dataset_index < len(dataset)
        ):
            print(
                "Dataset Indexが範囲外です。"
            )
            continue

        points, label = dataset[
            dataset_index
        ]
        # points : (N, 3)
        # label  : scalar

        label_index = int(
            label
        )

        print(
            f"Ground Truth : "
            f"{MODELNET40_CLASS_NAMES[label_index]}"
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

        print_result(
            query_label=label_index,
            result=result,
        )

        print()
        print(
            "赤: Query / 青: Retrieval Results"
        )

        visualize_rag_result(
            query_points=points,
            result=result,
            dataset=dataset,
        )


if __name__ == "__main__":
    main()