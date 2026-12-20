"""
visualize_samples.py

点群セグメンテーションDatasetのサンプルを可視化する。

表示内容:
- 点群カテゴリ
- 点単位の正解部品ラベル
- ラベルごとの点数
"""

import argparse

import torch

from config import DATASET_TYPE
from common.run_utils import timer
from common.utils import (
    print_header,
    print_subheader,
)
from dataset import get_datasets
from segmentation_visualization import create_colored_point_cloud, visualize_point_cloud
from segmentation_metrics import print_label_summary


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Visualize point segmentation dataset samples"
        )
    )

    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=[
            "train",
            "val",
            "test",
        ],
        help="Dataset split",
    )

    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Dataset sample index",
    )

    parser.add_argument(
        "--point_size",
        type=float,
        default=3.0,
        help="Open3D point size",
    )

    return parser.parse_args()


@timer
def main() -> None:
    print_header(
        "Visualize Segmentation Dataset Sample"
    )

    args = parse_args()

    print_subheader("Load Dataset")

    (
        train_dataset,
        val_dataset,
        test_dataset,
    ) = get_datasets(
        dataset_type=DATASET_TYPE,
    )

    datasets = {
        "train": train_dataset,
        "val": val_dataset,
        "test": test_dataset,
    }

    dataset = datasets[
        args.split
    ]

    if not 0 <= args.index < len(dataset):
        raise IndexError(
            f"index must be between 0 and "
            f"{len(dataset) - 1}."
        )

    (
        points,
        category,
        part_labels,
        features,
    ) = dataset[args.index]

    # points      : (N, 3)
    # category    : scalar
    # part_labels : (N,)
    # features    : (N, F) または (N, 0)

    category_index = int(
        category.item()
    )

    class_names = list(
        dataset.class_names
    )

    if not 0 <= category_index < len(
        class_names
    ):
        raise ValueError(
            "Category index is outside class_names: "
            f"{category_index}"
        )

    print(f"Dataset type  : {DATASET_TYPE}")
    print(f"Split         : {args.split}")
    print(f"Dataset size  : {len(dataset)}")
    print(f"Sample index  : {args.index}")
    print(f"Category ID   : {category_index}")
    print(
        f"Category name : "
        f"{class_names[category_index]}"
    )
    print(f"Points shape  : {points.shape}")
    print(f"Labels shape  : {part_labels.shape}")
    print(f"Features shape: {features.shape}")

    print_subheader("Part Label Summary")

    print_label_summary(
        part_labels
    )

    if hasattr(
        dataset,
        "part_label_mask",
    ):
        part_label_mask = (
            dataset.part_label_mask
        )
        # part_label_mask : (NUM_CLASSES, NUM_PART_CLASSES)

        valid_part_indices = torch.nonzero(
            part_label_mask[
                category_index
            ],
            as_tuple=False,
        ).squeeze(1)
        # valid_part_indices : (P,)

        print(
            "Valid part labels: "
            f"{valid_part_indices.tolist()}"
        )

    points_numpy = points.cpu().numpy()
    # points_numpy : (N, 3)

    labels_numpy = (
        part_labels.cpu().numpy()
    )
    # labels_numpy : (N,)

    point_cloud = (
        create_colored_point_cloud(
            points=points_numpy,
            labels=labels_numpy,
        )
    )

    print_subheader("Visualization")

    print(
        "部品ラベルごとに色分けして表示します。"
    )

    visualize_point_cloud(
        point_cloud=point_cloud,
        window_name=(
            f"{args.split} #{args.index} - "
            f"{class_names[category_index]}"
        ),
        point_size=args.point_size,
    )


if __name__ == "__main__":
    main()