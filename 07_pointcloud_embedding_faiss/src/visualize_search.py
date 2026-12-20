"""
visualize_search.py

FAISSによる類似検索結果をOpen3Dで可視化する。
"""

import numpy as np

import config
from config import TOP_K
from common.modelnet import combined_modelnet, modelnet_names
from common.visualize_utils import visualize_search_results
from embedding_utils import validate_data
from search import (
    load_embedding_data,
    load_faiss_index,
    search,
)


def remove_query_from_results(
    distances: np.ndarray,
    neighbors: np.ndarray,
    query_position: int,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    検索結果からクエリ自身を除外する。
    """
    filtered_distances = []
    filtered_neighbors = []

    for distance, neighbor in zip(
        distances,
        neighbors,
    ):
        if neighbor < 0:
            continue

        if int(neighbor) == query_position:
            continue

        filtered_distances.append(
            distance
        )
        filtered_neighbors.append(
            neighbor
        )

        if len(filtered_neighbors) >= top_k:
            break

    return (
        np.asarray(
            filtered_distances,
            dtype=np.float32,
        ),
        np.asarray(
            filtered_neighbors,
            dtype=np.int64,
        ),
    )


def print_search_results(
    query_position: int,
    distances: np.ndarray,
    neighbors: np.ndarray,
    labels: np.ndarray,
    indices: np.ndarray,
    class_names: list[str],
) -> None:
    """
    検索結果を表示する。
    """
    query_label = int(
        labels[query_position]
    )

    query_dataset_index = int(
        indices[query_position]
    )

    print()
    print("=" * 70)
    print("類似点群検索結果")
    print("=" * 70)

    print(
        f"Query embedding index : "
        f"{query_position}"
    )
    print(
        f"Query dataset index   : "
        f"{query_dataset_index}"
    )
    print(
        f"Query label           : "
        f"{query_label}"
    )
    print(
        f"Query class           : "
        f"{class_names[query_label]}"
    )

    print("-" * 70)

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
        neighbor = int(neighbor)
        label = int(labels[neighbor])
        dataset_index = int(
            indices[neighbor]
        )

        print(
            f"{rank:2d}. "
            f"embedding_index={neighbor:5d}  "
            f"dataset_index={dataset_index:5d}  "
            f"label={label:2d}  "
            f"class={class_names[label]:15s}  "
            f"score={distance:.6f}"
        )


def visualize_results(
    dataset,
    query_position: int,
    distances: np.ndarray,
    neighbors: np.ndarray,
    labels: np.ndarray,
    indices: np.ndarray,
    class_names: list[str],
) -> None:
    """
    クエリ点群と検索結果を横並びで表示する。
    """
    query_points, query_label = dataset[int(indices[query_position])]
    print(f"\n[赤] Query: {class_names[int(query_label)]}")
    results = []
    for rank, (distance, neighbor) in enumerate(zip(distances, neighbors), start=1):
        points, label = dataset[int(indices[neighbor])]
        results.append(points)
        print(f"[青] Rank {rank}: {class_names[int(label)]} (score={distance:.6f})")

    visualize_search_results(query_points, results, "Point Cloud Similarity Search")


def main() -> None:
    embeddings, labels, indices = (
        load_embedding_data()
    )
    # embeddings: (num_samples, embedding_dim)
    # labels:     (num_samples,)
    # indices:    (num_samples,)

    faiss_index = load_faiss_index()

    class_names = modelnet_names(config.DATASET_TYPE)
    if not np.array_equal(np.unique(labels), np.arange(len(class_names))):
        raise ValueError("labels.npyとDATASET_TYPEのクラス数が一致しません。")
    dataset = combined_modelnet(config)

    validate_data(
        embeddings=embeddings,
        labels=labels,
        indices=indices,
        index=faiss_index,
        dataset=dataset,
    )

    print("=" * 70)
    print("類似点群検索・可視化")
    print("=" * 70)
    print(
        f"Embedding shape : {embeddings.shape}"
    )
    print(
        f"Dataset size    : {len(dataset)}"
    )
    print(
        f"TOP_K           : {TOP_K}"
    )

    while True:
        print()

        user_input = input(
            "Query Embedding Index "
            f"(0-{len(embeddings) - 1}, q=終了): "
        ).strip()

        if user_input.lower() == "q":
            break

        try:
            query_position = int(
                user_input
            )
        except ValueError:
            print(
                "整数またはqを入力してください。"
            )
            continue

        if not (
            0
            <= query_position
            < len(embeddings)
        ):
            print(
                "インデックスが範囲外です。"
            )
            continue

        query_embedding = embeddings[
            query_position : query_position + 1
        ]
        # (1, embedding_dim)

        search_count = min(
            TOP_K + 1,
            len(embeddings),
        )

        distances, neighbors = search(
            index=faiss_index,
            query_embedding=query_embedding,
            top_k=search_count,
        )
        # distances: (search_count,)
        # neighbors: (search_count,)

        distances, neighbors = (
            remove_query_from_results(
                distances=distances,
                neighbors=neighbors,
                query_position=query_position,
                top_k=TOP_K,
            )
        )

        print_search_results(
            query_position=query_position,
            distances=distances,
            neighbors=neighbors,
            labels=labels,
            indices=indices,
            class_names=class_names,
        )

        visualize_results(
            dataset=dataset,
            query_position=query_position,
            distances=distances,
            neighbors=neighbors,
            labels=labels,
            indices=indices,
            class_names=class_names,
        )


if __name__ == "__main__":
    main()
