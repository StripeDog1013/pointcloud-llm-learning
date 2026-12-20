"""07の索引と同じ順序のModelNetを使い、点群RAGを対話実行する。"""

import torch
from torch.utils.data import ConcatDataset

import config
from config import DATASET_TYPE, NUM_CLASSES, RAG_TOP_K
from common.device import get_torch_device
from common.embedding_model import load_embedding_model
from common.modelnet import combined_modelnet, modelnet_names
from knowledge_base import KnowledgeBase
from llm import LocalLLM
from rag_pipeline import PointCloudRAGPipeline, print_rag_result
from retriever import PointCloudRetriever


def create_dataset() -> ConcatDataset:
    if not (config.TEST_DIR / "processed/test.pt").is_file():
        raise FileNotFoundError(f"02で{DATASET_TYPE}を準備してください。{config.TEST_DIR}")
    return combined_modelnet(config)


def create_pipeline(device: torch.device) -> PointCloudRAGPipeline:
    """CLIとOpen3D表示で同じ分類器、検索器、知識ベースを使う。"""
    embedding_model = load_embedding_model(config, device)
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
    device = get_torch_device(config.CUDA_ID)
    print(f"Point Cloud RAG  {device}")
    print(f"{DATASET_TYPE}  {config.TRAIN_DIR}")
    dataset = create_dataset()
    names = modelnet_names(DATASET_TYPE)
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
