"""
retriever.py

FAISSを利用した点群Embedding検索。

入力:
    query_embedding
        shape = (1, embedding_dim)

出力:
    類似点群の検索結果
"""

from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from config import (
    EMBEDDING_DIM,
    FAISS_INDEX_FILE,
    INDEX_FILE,
    LABEL_FILE,
    RAG_TOP_K,
)


@dataclass
class RetrievalResult:
    """
    1件分の検索結果。
    """

    rank: int
    faiss_index: int
    dataset_index: int
    label: int
    score: float
    metric: str = "squared_l2"


class PointCloudRetriever:
    """
    FAISSを利用した点群Retriever。

    Embedding検索結果から、

    - Dataset index
    - Label
    - Score

    を返す。
    """

    def __init__(
        self,
        faiss_index_file: str | Path = FAISS_INDEX_FILE,
        label_file: str | Path = LABEL_FILE,
        index_file: str | Path = INDEX_FILE,
    ) -> None:
        self.faiss_index_file = Path(
            faiss_index_file
        )

        self.label_file = Path(
            label_file
        )

        self.index_file = Path(
            index_file
        )

        self.index = self._load_faiss_index()

        self.labels = self._load_ids(self.label_file)
        # labels : (M,)

        self.dataset_indices = self._load_ids(self.index_file)
        # dataset_indices : (M,)

        self._validate()

    def _load_faiss_index(
        self,
    ) -> faiss.Index:
        """
        FAISS Indexを読み込む。
        """
        if not self.faiss_index_file.exists():
            raise FileNotFoundError(
                "FAISS index file not found: "
                f"{self.faiss_index_file}"
            )

        index = faiss.read_index(
            str(self.faiss_index_file)
        )

        return index

    @staticmethod
    def _load_ids(path: Path) -> np.ndarray:
        """小数のラベルや点群番号を切り捨てて別の点群を参照しない。"""
        ids = np.load(path, allow_pickle=False)
        if ids.ndim == 2 and ids.shape[1] == 1:
            ids = ids[:, 0]
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or (ids < 0).any():
            raise ValueError(f"{path} は非負整数の1次元配列にしてください。")
        return ids

    def _validate(
        self,
    ) -> None:
        """
        FAISS・Label・Dataset indexの整合性を確認する。
        """
        num_vectors = self.index.ntotal
        if num_vectors == 0:
            raise ValueError("FAISS索引が空です。")
        metrics = {faiss.METRIC_L2: "squared_l2", faiss.METRIC_INNER_PRODUCT: "inner_product"}
        if self.index.metric_type not in metrics:
            raise ValueError("07のflat_l2またはflat_ip索引を指定してください。")
        self.metric = metrics[self.index.metric_type]

        if len(self.labels) != num_vectors:
            raise ValueError(
                "FAISS indexとlabelsの件数が一致しません。"
                f"\nFAISS : {num_vectors}"
                f"\nlabels: {len(self.labels)}"
            )

        if (
            len(self.dataset_indices)
            != num_vectors
        ):
            raise ValueError(
                "FAISS indexとdataset indicesの件数が"
                "一致しません。"
                f"\nFAISS  : {num_vectors}"
                f"\nindices: {len(self.dataset_indices)}"
            )

        if self.index.d != EMBEDDING_DIM:
            raise ValueError(
                "Embedding次元が一致しません。"
                f"\nFAISS index: {self.index.d}"
                f"\nconfig      : {EMBEDDING_DIM}"
            )

    @staticmethod
    def _prepare_query(
        query_embedding: np.ndarray,
    ) -> np.ndarray:
        """
        FAISSへ渡せる形式にQuery Embeddingを変換する。

        Parameters
        ----------
        query_embedding:
            shape = (D,)
            または
            shape = (1, D)

        Returns
        -------
        np.ndarray
            shape = (1, D)
            dtype = float32
        """
        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32,
        )

        if query_embedding.ndim == 1:
            query_embedding = (
                query_embedding.reshape(
                    1,
                    -1,
                )
            )
            # (D,) -> (1, D)

        if query_embedding.ndim != 2:
            raise ValueError(
                "query_embedding must have shape "
                "(D,) or (1, D), "
                f"got {query_embedding.shape}"
            )

        if query_embedding.shape[0] != 1:
            raise ValueError(
                "現在のRetrieverは1件ずつ検索します。"
                f" got shape={query_embedding.shape}"
            )

        query_embedding = (
            np.ascontiguousarray(
                query_embedding,
                dtype=np.float32,
            )
        )
        # query_embedding : (1, D)

        return query_embedding

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = RAG_TOP_K,
    ) -> list[RetrievalResult]:
        """
        類似点群を検索する。

        Parameters
        ----------
        query_embedding:
            shape = (D,)
            または
            shape = (1, D)

        top_k:
            取得する検索結果数。

        Returns
        -------
        list[RetrievalResult]
        """
        query_embedding = self._prepare_query(
            query_embedding
        )
        # query_embedding : (1, D)

        if (
            query_embedding.shape[1]
            != self.index.d
        ):
            raise ValueError(
                "Query Embeddingの次元が一致しません。"
                f"\nquery: {query_embedding.shape[1]}"
                f"\nindex: {self.index.d}"
            )

        if top_k <= 0 or not np.isfinite(query_embedding).all():
            raise ValueError("正の検索件数と有限のクエリを指定してください。")
        top_k = min(
            top_k,
            self.index.ntotal,
        )

        scores, faiss_indices = (
            self.index.search(
                query_embedding,
                top_k,
            )
        )

        # scores        : (1, top_k)
        # faiss_indices : (1, top_k)

        scores = scores[0]
        # (1, top_k) -> (top_k,)

        faiss_indices = faiss_indices[0]
        # (1, top_k) -> (top_k,)

        results = []

        for rank, (
            score,
            faiss_index,
        ) in enumerate(
            zip(
                scores,
                faiss_indices,
            ),
            start=1,
        ):
            if faiss_index < 0:
                continue

            dataset_index = int(
                self.dataset_indices[
                    faiss_index
                ]
            )

            label = int(
                self.labels[
                    faiss_index
                ]
            )

            result = RetrievalResult(
                rank=rank,
                faiss_index=int(
                    faiss_index
                ),
                dataset_index=dataset_index,
                label=label,
                score=float(score),
                metric=self.metric,
            )

            results.append(
                result
            )

        return results


def print_results(
    results: list[RetrievalResult],
) -> None:
    """
    検索結果を簡易表示する。
    """
    print("=" * 70)
    print("Retrieval Results")
    print("=" * 70)

    for result in results:
        print(
            f"Rank {result.rank:2d} | "
            f"FAISS Index={result.faiss_index:5d} | "
            f"Dataset Index={result.dataset_index:5d} | "
            f"Label={result.label:2d} | "
            f"Score={result.score:.6f}"
        )


def main() -> None:
    """
    Retriever単体の動作確認。

    embeddings.npyの先頭EmbeddingをQueryとして使用する。
    """
    from config import EMBEDDING_FILE

    embedding_file = Path(
        EMBEDDING_FILE
    )

    if not embedding_file.exists():
        raise FileNotFoundError(
            f"Embedding file not found: "
            f"{embedding_file}"
        )

    embeddings = np.load(
        embedding_file,
        allow_pickle=False,
    ).astype(
        np.float32
    )
    # embeddings : (M, D)

    query_embedding = embeddings[
        0:1
    ]
    # (M, D) -> (1, D)

    retriever = PointCloudRetriever()

    results = retriever.search(
        query_embedding=query_embedding,
        top_k=RAG_TOP_K,
    )

    print_results(
        results
    )


if __name__ == "__main__":
    main()
