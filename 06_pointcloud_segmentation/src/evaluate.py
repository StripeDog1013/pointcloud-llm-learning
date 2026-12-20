"""
evaluate.py

学習済みPointNet++ Part Segmentationモデルを評価する。

評価指標:
- Test Loss
- Point Accuracy
- Instance mIoU
- Category mIoU
"""

from pathlib import Path

import torch.nn as nn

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
from dataset import get_dataloaders
from model import PointNet2PartSegmentation
from segmentation_metrics import evaluate


@timer
def main() -> None:
    print_header(
        "Evaluate PointNet++ Part Segmentation"
    )

    device = get_device(CUDA_ID, verbose=True)

    print_subheader("Create DataLoader")

    (
        _,
        _,
        test_loader,
        _,
        _,
        test_dataset,
    ) = get_dataloaders(
        dataset_type=DATASET_TYPE,
    )

    print(f"Dataset type : {DATASET_TYPE}")
    print(f"Test samples : {len(test_dataset)}")
    print(f"Categories   : {test_dataset.class_names}")

    if not hasattr(
        test_dataset,
        "part_label_mask",
    ):
        raise AttributeError(
            "Dataset must provide part_label_mask "
            "to calculate ShapeNet Part mIoU."
        )

    part_label_mask = (
        test_dataset.part_label_mask
    )
    # part_label_mask : (NUM_CLASSES, NUM_PART_CLASSES)

    class_names = list(
        test_dataset.class_names
    )

    print_subheader("Load Model")

    checkpoint_path = Path(CHECKPOINT_DIR) / CHECKPOINT_NAME
    model = load_trained_model(PointNet2PartSegmentation(), checkpoint_path, device)

    criterion = nn.CrossEntropyLoss()

    print_subheader("Start Evaluation")

    metrics = evaluate(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        device=device,
        part_label_mask=part_label_mask,
        class_names=class_names,
    )

    print_subheader("Evaluation Result")

    print(
        f"Test Loss     : "
        f"{metrics['loss']:.4f}"
    )
    print(
        f"Point Accuracy: "
        f"{metrics['point_accuracy']:.4f}"
    )
    print(
        f"Instance mIoU : "
        f"{metrics['instance_miou']:.4f}"
    )
    print(
        f"Category mIoU : "
        f"{metrics['category_miou']:.4f}"
    )

    print_subheader("Category IoU")

    for category_name, category_iou in sorted(
        metrics["category_ious"].items()
    ):
        print(
            f"{category_name:<12}: "
            f"{category_iou:.4f}"
        )


if __name__ == "__main__":
    main()
