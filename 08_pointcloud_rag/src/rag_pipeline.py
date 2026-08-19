"""
rag_pipeline.py

Point Cloud RAG全体のパイプライン。

処理:
1. 点群をEmbeddingへ変換
2. FAISSで類似点群検索
3. Knowledge Baseから関連知識を取得
4. Promptを構築
5. LLMで回答生成
"""

from dataclasses import dataclass

import numpy as np
import torch

from embedding_model import (
    PointCloudEmbeddingModel,
)
from knowledge_base import (
    KnowledgeBase,
)
from llm import LocalLLM
from prompt_builder import (
    RetrievedKnowledge,
    build_messages,
    build_retrieved_knowledge,
)
from retriever import (
    PointCloudRetriever,
    RetrievalResult,
)

from config import (
    RAG_TOP_K,
)


@dataclass
class RAGResult:
    """
    RAG実行結果。
    """

    answer: str

    retrieval_results: list[
        RetrievalResult
    ]

    retrieved_knowledge: list[
        RetrievedKnowledge
    ]

    query_embedding: np.ndarray


class PointCloudRAGPipeline:
    """
    Point Cloud RAGパイプライン。

    Parameters
    ----------
    embedding_model:
        点群からEmbeddingを生成するモデル。

    retriever:
        FAISS Retriever。

    knowledge_base:
        ModelNet Knowledge Base。

    llm:
        回答生成用LLM。

    device:
        PointNet++推論に使用するデバイス。
    """

    def __init__(
        self,
        embedding_model: PointCloudEmbeddingModel,
        retriever: PointCloudRetriever,
        knowledge_base: KnowledgeBase,
        llm: LocalLLM,
        device: torch.device,
    ) -> None:
        self.embedding_model = (
            embedding_model
        )

        self.retriever = retriever

        self.knowledge_base = (
            knowledge_base
        )

        self.llm = llm

        self.device = device

        self.embedding_model.to(
            self.device
        )

        self.embedding_model.eval()

    @torch.inference_mode()
    def create_query_embedding(
        self,
        points: torch.Tensor,
    ) -> np.ndarray:
        """
        点群からQuery Embeddingを生成する。

        Parameters
        ----------
        points:
            shape = (N, 3)
            または
            shape = (1, N, 3)

        Returns
        -------
        np.ndarray
            shape = (1, EMBEDDING_DIM)
        """
        if points.ndim == 2:
            points = points.unsqueeze(0)
            # (N, 3)
            # -> (1, N, 3)

        if (
            points.ndim != 3
            or points.shape[-1] != 3
        ):
            raise ValueError(
                "points must have shape "
                "(N, 3) or (1, N, 3), "
                f"got {tuple(points.shape)}"
            )

        if points.shape[0] != 1:
            raise ValueError(
                "現在のRAG Pipelineは"
                "1点群ずつ処理します。"
            )

        points = points.to(
            self.device,
            dtype=torch.float32,
        )
        # points : (1, N, 3)

        embedding = self.embedding_model(
            points
        )
        # (1, N, 3)
        # -> (1, EMBEDDING_DIM)

        embedding = (
            embedding
            .detach()
            .cpu()
            .numpy()
            .astype(
                np.float32,
                copy=False,
            )
        )
        # (1, EMBEDDING_DIM)

        embedding = np.ascontiguousarray(
            embedding,
            dtype=np.float32,
        )

        return embedding

    def retrieve(
        self,
        query_embedding: np.ndarray,
        top_k: int = RAG_TOP_K,
    ) -> tuple[
        list[RetrievalResult],
        list[RetrievedKnowledge],
    ]:
        """
        Embeddingから類似点群と関連知識を取得する。
        """
        retrieval_results = (
            self.retriever.search(
                query_embedding=query_embedding,
                top_k=top_k,
            )
        )

        retrieved_knowledge = (
            build_retrieved_knowledge(
                results=retrieval_results,
                knowledge_base=(
                    self.knowledge_base
                ),
            )
        )

        return (
            retrieval_results,
            retrieved_knowledge,
        )

    def answer(
        self,
        question: str,
        retrieved_knowledge: list[
            RetrievedKnowledge
        ],
    ) -> str:
        """
        検索結果を元にLLMで回答する。
        """
        messages = build_messages(
            question=question,
            retrieved_knowledge=(
                retrieved_knowledge
            ),
        )

        answer = self.llm.generate(
            messages
        )

        return answer

    def run(
        self,
        points: torch.Tensor,
        question: str,
        top_k: int = RAG_TOP_K,
    ) -> RAGResult:
        """
        Point Cloud RAGを実行する。

        Parameters
        ----------
        points:
            shape = (N, 3)
            または
            shape = (1, N, 3)

        question:
            ユーザーの質問。

        top_k:
            FAISSから取得する件数。

        Returns
        -------
        RAGResult
        """
        question = question.strip()

        if not question:
            raise ValueError(
                "question must not be empty."
            )

        query_embedding = (
            self.create_query_embedding(
                points
            )
        )
        # query_embedding:
        # (1, EMBEDDING_DIM)

        (
            retrieval_results,
            retrieved_knowledge,
        ) = self.retrieve(
            query_embedding=query_embedding,
            top_k=top_k,
        )

        answer = self.answer(
            question=question,
            retrieved_knowledge=(
                retrieved_knowledge
            ),
        )

        return RAGResult(
            answer=answer,
            retrieval_results=(
                retrieval_results
            ),
            retrieved_knowledge=(
                retrieved_knowledge
            ),
            query_embedding=(
                query_embedding
            ),
        )


def print_rag_result(
    result: RAGResult,
) -> None:
    """
    RAG結果を表示する。
    """
    print("=" * 70)
    print("Retrieval")
    print("=" * 70)

    for knowledge in (
        result.retrieved_knowledge
    ):
        print(
            f"Rank {knowledge.rank:2d} | "
            f"Class={knowledge.name:15s} | "
            f"Label={knowledge.label:2d} | "
            f"Score={knowledge.score:.6f}"
        )

    print()

    print("=" * 70)
    print("LLM Answer")
    print("=" * 70)

    print(
        result.answer
    )


def main() -> None:
    """
    Pipelineの接続確認。

    実際のモデル生成はquery.py側で行う。
    """
    print(
        "rag_pipeline.py provides "
        "PointCloudRAGPipeline."
    )


if __name__ == "__main__":
    main()