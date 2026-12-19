"""
search.py

FAISSを用いて類似点群検索を行う。
"""

from pathlib import Path

import faiss
import numpy as np

from embedding_utils import validate_data
from config import (
    EMBEDDING_FILE,
    FAISS_INDEX_FILE,
    INDEX_FILE,
    LABEL_FILE,
    TOP_K,
)


def load_embedding_data():
    """
    Embedding関連データを読み込む。
    """

    embeddings = np.load(EMBEDDING_FILE, allow_pickle=False).astype(np.float32, copy=False)
    labels = np.load(LABEL_FILE, allow_pickle=False)
    indices = np.load(INDEX_FILE, allow_pickle=False)
    return embeddings, labels, indices


def load_faiss_index():
    """
    FAISS Indexを読み込む。
    """

    path = Path(
        FAISS_INDEX_FILE
    )

    if not path.exists():
        raise FileNotFoundError(
            path
        )

    return faiss.read_index(
        str(path)
    )


def search(
    index,
    query_embedding,
    top_k,
):
    """
    類似検索を実行する。
    """

    query = np.asarray(query_embedding, dtype=np.float32)
    if query.ndim == 1:
        query = query[None, :]
    if query.shape != (1, index.d) or not np.isfinite(query).all():
        raise ValueError(f"Query must be a finite vector of length {index.d}.")
    if top_k <= 0 or not index.ntotal:
        raise ValueError("正の検索件数と空でないFAISS索引が必要です。")

    # FAISSは候補が足りない場合に-1を返す。配列の末尾を誤って参照しない。
    distances, neighbors = index.search(query, min(top_k, index.ntotal))
    valid = neighbors[0] >= 0
    return distances[0, valid], neighbors[0, valid]


def print_result(
    distances,
    neighbors,
    labels,
    indices,
):
    """
    検索結果表示
    """

    print()

    print("=" * 70)
    print("Search Result")
    print("=" * 70)

    for rank, (
        distance,
        neighbor,
    ) in enumerate(
        zip(
            distances,
            neighbors,
        ),
        start=1,
    ):
        print(
            f"{rank:2d}"
            f"  index={indices[neighbor]:5d}"
            f"  label={labels[neighbor]:2d}"
            f"  score={distance:.6f}"
        )


def main():

    embeddings, labels, indices = (
        load_embedding_data()
    )

    index = load_faiss_index()
    validate_data(embeddings, labels, indices, index)

    print(
        f"Embedding shape : {embeddings.shape}"
    )
    print(
        f"Index size      : {index.ntotal}"
    )

    while True:

        print()

        sample = input(
            f"Query Index (0-{len(embeddings)-1}, q=quit): "
        )

        if sample.lower() == "q":
            break

        try:
            sample = int(sample)
        except ValueError:
            print("整数またはqを入力してください。")
            continue

        if sample < 0 or sample >= len(
            embeddings
        ):
            print("Out of range")
            continue

        query = embeddings[
            sample : sample + 1
        ]
        # (1, embedding_dim)

        distances, neighbors = search(
            index=index,
            query_embedding=query,
            top_k=TOP_K,
        )

        print()

        print(
            f"Query Label : {labels[sample]}"
        )

        print_result(
            distances,
            neighbors,
            labels,
            indices,
        )


if __name__ == "__main__":
    main()
