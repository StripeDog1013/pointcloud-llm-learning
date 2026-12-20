"""
visualize_prediction.py

PointNet++ Part Segmentationの予測結果をOpen3Dで可視化する。

表示内容:
- Ground Truth
- Prediction
"""

import argparse
from pathlib import Path

import torch

from config import (
    CHECKPOINT_DIR,
    CHECKPOINT_NAME,
    CUDA_ID,
    DATASET_TYPE,
)
from common.device import get_device
from common.run_utils import timer
from common.train_utils import load_trained_model
from common.utils import (
    print_header,
    print_subheader,
)
from dataset import get_datasets
from model import PointNet2PartSegmentation
from segmentation_visualization import create_colored_point_cloud, visualize_point_cloud
from segmentation_metrics import (
    calculate_instance_iou, predict_valid_parts as predict_batch, print_label_summary,
)


def predict_valid_parts(logits, category_index, part_label_mask):
    categories = torch.tensor([category_index], device=logits.device)
    return predict_batch(logits, categories, part_label_mask)[0]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Visualize PointNet++ Part Segmentation prediction"
        )
    )

    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Test dataset sample index",
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(
            Path(CHECKPOINT_DIR)
            / CHECKPOINT_NAME
        ),
        help="Checkpoint path",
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
        "Visualize PointNet++ Part Segmentation"
    )

    args = parse_args()

    checkpoint_path = Path(
        args.checkpoint
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    print_subheader("Load Dataset")

    (
        _,
        _,
        test_dataset,
    ) = get_datasets(
        dataset_type=DATASET_TYPE,
    )

    if not 0 <= args.index < len(test_dataset):
        raise IndexError(
            f"index must be between 0 and "
            f"{len(test_dataset) - 1}."
        )

    if not hasattr(
        test_dataset,
        "part_label_mask",
    ):
        raise AttributeError(
            "Dataset must provide part_label_mask."
        )

    (
        points,
        category,
        target_labels,
        features,
    ) = test_dataset[args.index]

    # points        : (N, 3)
    # category      : scalar
    # target_labels : (N,)
    # features      : (N, F) または (N, 0)

    category_index = int(
        category.item()
    )

    class_names = list(
        test_dataset.class_names
    )

    print(f"Dataset index : {args.index}")
    print(
        f"Category      : "
        f"{class_names[category_index]}"
    )
    print(f"Points shape  : {points.shape}")
    print(f"Labels shape  : {target_labels.shape}")

    device = get_device(CUDA_ID, verbose=True)

    points_batch = points.unsqueeze(0).to(
        device
    )
    # (N, 3) -> (1, N, 3)

    categories_batch = torch.tensor(
        [category_index],
        dtype=torch.long,
        device=device,
    )
    # categories_batch : (1,)

    features_batch = features.unsqueeze(0).to(
        device
    )
    # (N, F) -> (1, N, F)

    part_label_mask = (
        test_dataset.part_label_mask.to(
            device
        )
    )
    # part_label_mask : (NUM_CLASSES, NUM_PART_CLASSES)

    print_subheader("Load Model")

    model = load_trained_model(PointNet2PartSegmentation(), checkpoint_path, device)

    print_subheader("Predict")

    with torch.no_grad():
        logits = model(
            points=points_batch,
            categories=categories_batch,
            features=features_batch,
        )
        # logits : (1, N, NUM_PART_CLASSES)

        predictions = predict_valid_parts(
            logits=logits,
            category_index=category_index,
            part_label_mask=part_label_mask,
        )
        # predictions : (N,)

    target_labels_device = target_labels.to(
        device
    )
    # target_labels_device : (N,)

    valid_part_indices = torch.nonzero(
        part_label_mask[category_index],
        as_tuple=False,
    ).squeeze(1)
    # valid_part_indices : (P,)

    point_accuracy = (
        predictions
        == target_labels_device
    ).float().mean().item()

    instance_miou = calculate_instance_iou(
        prediction=predictions,
        target=target_labels_device,
        valid_part_indices=valid_part_indices,
    )

    print(f"Point Accuracy : {point_accuracy:.4f}")
    print(f"Instance mIoU  : {instance_miou:.4f}")
    print(
        f"Valid labels   : "
        f"{valid_part_indices.tolist()}"
    )

    print_subheader("Ground Truth Summary")
    print_label_summary(target_labels_device)

    print_subheader("Prediction Summary")
    print_label_summary(predictions)

    points_numpy = points.cpu().numpy()
    # points_numpy : (N, 3)

    target_numpy = (
        target_labels.cpu().numpy()
    )
    # target_numpy : (N,)

    prediction_numpy = (
        predictions.cpu().numpy()
    )
    # prediction_numpy : (N,)

    ground_truth_cloud = (
        create_colored_point_cloud(
            points=points_numpy,
            labels=target_numpy,
        )
    )

    prediction_cloud = (
        create_colored_point_cloud(
            points=points_numpy,
            labels=prediction_numpy,
        )
    )

    print_subheader("Visualization")

    print(
        "Ground Truthを閉じると、"
        "Predictionを表示します。"
    )

    visualize_point_cloud(
        point_cloud=ground_truth_cloud,
        window_name=(
            "Ground Truth - "
            f"{class_names[category_index]}"
        ),
        point_size=args.point_size,
    )

    visualize_point_cloud(
        point_cloud=prediction_cloud,
        window_name=(
            "Prediction - "
            f"{class_names[category_index]}"
        ),
        point_size=args.point_size,
    )


if __name__ == "__main__":
    main()
