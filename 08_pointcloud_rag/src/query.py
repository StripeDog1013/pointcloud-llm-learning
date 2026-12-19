"""07の索引と同じ順序のModelNetを使い、点群RAGを対話実行する。"""

import torch
from torch.utils.data import ConcatDataset

from config import (
    CHECKPOINT_PATH, CUDA_ID, DATASET_TYPE, NORMALIZE_EMBEDDING,
    NUM_CLASSES, RAG_TOP_K, TRAIN_DIR,
)
from common.device import get_torch_device
from common.train_utils import extract_state_dict, load_checkpoint, remove_module_prefix
from dataset import get_all_dataset, get_class_names
from embedding_model import create_embedding_model, freeze_backbone
from knowledge_base import KnowledgeBase
from llm import LocalLLM
from model import PointNet2Classifier
from rag_pipeline import PointCloudRAGPipeline, print_rag_result
from retriever import PointCloudRetriever


def get_device() -> torch.device:
    return get_torch_device(CUDA_ID)


def create_dataset() -> ConcatDataset:
    if not (TRAIN_DIR / "processed/test.pt").is_file():
        raise FileNotFoundError(f"02で{DATASET_TYPE}を準備してください。{TRAIN_DIR}")
    return get_all_dataset()


def load_backbone(device: torch.device) -> PointNet2Classifier:
    model = PointNet2Classifier(num_classes=NUM_CLASSES)
    load_checkpoint(model, None, CHECKPOINT_PATH)
    return model.to(device).eval()


def create_pipeline(device: torch.device) -> PointCloudRAGPipeline:
    """CLIとOpen3D表示で同じ分類器、検索器、知識ベースを使う。"""
    embedding_model = create_embedding_model(
        backbone=load_backbone(device), normalize=NORMALIZE_EMBEDDING
    )
    freeze_backbone(embedding_model)
    retriever = PointCloudRetriever()
    if set(retriever.labels.tolist()) != set(range(NUM_CLASSES)):
        raise ValueError("07のラベルと08のDATASET_TYPEが一致しません。")
    return PointCloudRAGPipeline(
        embedding_model=embedding_model,
        retriever=retriever,
        knowledge_base=KnowledgeBase(),
        llm=LocalLLM(device=device),
        device=device,
    )


def run_queries(visualize=None) -> None:
    device = get_device()
    print(f"Point Cloud RAG  {device}")
    print(f"{DATASET_TYPE}  {TRAIN_DIR}")
    dataset = create_dataset()
    names = get_class_names()
    print(f"Dataset size    : {len(dataset)}")
    pipeline = create_pipeline(device)
    if pipeline.retriever.dataset_indices.max() >= len(dataset):
        raise ValueError("07のデータ番号が範囲外です。データセットの設定を確認してください。")

    while True:
        text = input(f"Dataset Index (0-{len(dataset) - 1}, q=終了): ").strip()
        if text.lower() == "q":
            return
        try:
            index = int(text)
        except ValueError:
            print("整数またはqを入力してください。")
            continue
        if not 0 <= index < len(dataset):
            print("Dataset Indexが範囲外です。")
            continue

        points, label = dataset[index]
        print(f"Ground Truth : {names[int(label)]} ({int(label)})")
        print(f"Point shape  : {tuple(points.shape)}")
        question = input("質問: ").strip()
        if not question:
            print("質問を入力してください。")
            continue

        result = pipeline.run(points=points, question=question, top_k=RAG_TOP_K)
        print_rag_result(result)
        if visualize is not None:
            print("赤: Query / 青: Retrieval Results")
            visualize(query_points=points, result=result, dataset=dataset)


def main() -> None:
    run_queries()


if __name__ == "__main__":
    main()
