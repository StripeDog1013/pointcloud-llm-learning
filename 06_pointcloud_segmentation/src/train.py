"""
train.py

PointNet++ Part Segmentationモデルの学習。

検証指標:
- Validation Loss
- Point Accuracy
- Instance mIoU
- Category mIoU

Validation Instance mIoUが最良のモデルを保存する。
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

# common/ をimportできるようにする
sys.path.append(
    str(Path(__file__).resolve().parents[2])
)

from common.device import (
    get_device,
    print_device_info,
)
from common.log_utils import save_json
from common.path_utils import create_directory
from common.run_utils import timer
from common.train_utils import (
    save_checkpoint,
    seed_everything,
)
from common.utils import (
    print_header,
    print_subheader,
)

from config import (
    BATCH_SIZE,
    CATEGORIES,
    CHECKPOINT_DIR,
    CHECKPOINT_NAME,
    CUDA_ID,
    DATASET_TYPE,
    DROPOUT,
    EPOCHS,
    FP_MLP_CHANNELS,
    GLOBAL_SA_MLP,
    LEARNING_RATE,
    MODEL_NAME,
    NUM_CLASSES,
    NUM_PART_CLASSES,
    NUM_POINTS,
    RANDOM_SEED,
    SA_CONFIG,
    WEIGHT_DECAY,
)
from dataset import get_dataloaders
from model import PointNet2PartSegmentation
from segmentation_metrics import (
    calculate_loss,
    calculate_segmentation_accuracy,
    evaluate,
    predict_valid_parts,
)


def train_one_epoch(
    epoch: int,
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    part_label_mask: torch.Tensor,
) -> tuple[float, float]:
    """
    1エポック分の学習を実行する。
    """
    model.train()

    part_label_mask = part_label_mask.to(device)
    # (NUM_CLASSES, NUM_PART_CLASSES)

    total_loss = 0.0
    total_correct = 0
    total_points = 0
    total_samples = 0

    progress_bar = tqdm(
        dataloader,
        desc=f"Train [{epoch:03d}/{EPOCHS}]",
    )

    for (
        points,
        categories,
        part_labels,
        features,
    ) in progress_bar:
        # points      : (B, N, 3)
        # categories  : (B,)
        # part_labels : (B, N)
        # features    : (B, N, F) または (B, N, 0)

        points = points.to(
            device,
            non_blocking=True,
        )
        # points : (B, N, 3)

        categories = categories.to(
            device,
            non_blocking=True,
        )
        # categories : (B,)

        part_labels = part_labels.to(
            device,
            non_blocking=True,
        )
        # part_labels : (B, N)

        features = features.to(
            device,
            non_blocking=True,
        )
        # features : (B, N, F)

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(
            points=points,
            categories=categories,
            features=features,
        )
        # logits : (B, N, NUM_PART_CLASSES)

        loss = calculate_loss(
            criterion=criterion,
            logits=logits,
            labels=part_labels,
        )

        loss.backward()
        optimizer.step()

        predictions = predict_valid_parts(
            logits=logits.detach(),
            categories=categories,
            part_label_mask=part_label_mask,
        )
        # predictions : (B, N)

        correct, num_points = (
            calculate_segmentation_accuracy(
                predictions=predictions,
                labels=part_labels,
            )
        )

        batch_size = points.shape[0]

        total_loss += loss.item() * batch_size
        total_correct += correct
        total_points += num_points
        total_samples += batch_size

        batch_accuracy = (
            correct / num_points
        )

        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}",
            acc=f"{batch_accuracy:.4f}",
        )

    average_loss = total_loss / total_samples
    average_accuracy = total_correct / total_points

    return average_loss, average_accuracy


def validate_one_epoch(model, dataloader, criterion, device, part_label_mask):
    metrics = evaluate(model, dataloader, criterion, device, part_label_mask)
    return (
        metrics["loss"], metrics["point_accuracy"],
        metrics["instance_miou"], metrics["category_miou"],
    )


@timer
def main() -> None:
    print_header(
        "Train PointNet++ Part Segmentation"
    )

    seed_everything(
        RANDOM_SEED
    )

    device = get_device(
        cuda_id=CUDA_ID,
    )

    print_device_info(
        cuda_id=CUDA_ID,
    )

    checkpoint_dir = create_directory(
        CHECKPOINT_DIR
    )

    checkpoint_path = (
        Path(checkpoint_dir)
        / CHECKPOINT_NAME
    )

    print_subheader("Create DataLoader")

    (
        train_loader,
        val_loader,
        _,
        train_dataset,
        val_dataset,
        test_dataset,
    ) = get_dataloaders(
        dataset_type=DATASET_TYPE,
    )

    print(f"Dataset type  : {DATASET_TYPE}")
    print(f"Categories    : {CATEGORIES}")
    print(f"Train samples : {len(train_dataset)}")
    print(f"Val samples   : {len(val_dataset)}")
    print(f"Test samples  : {len(test_dataset)}")
    print(f"Batch size    : {BATCH_SIZE}")
    print(f"Num points    : {NUM_POINTS}")

    if not hasattr(
        train_dataset,
        "part_label_mask",
    ):
        raise AttributeError(
            "Dataset must provide part_label_mask."
        )

    if not hasattr(
        val_dataset,
        "part_label_mask",
    ):
        raise AttributeError(
            "Validation dataset must provide "
            "part_label_mask."
        )

    train_part_label_mask = (
        train_dataset.part_label_mask
    )
    # (NUM_CLASSES, NUM_PART_CLASSES)

    val_part_label_mask = (
        val_dataset.part_label_mask
    )
    # (NUM_CLASSES, NUM_PART_CLASSES)

    print_subheader("Create Model")

    model = PointNet2PartSegmentation(
        num_categories=NUM_CLASSES,
        num_part_classes=NUM_PART_CLASSES,
        input_feature_dim=0,
        dropout=DROPOUT,
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    train_params = {
        "model_name": MODEL_NAME,
        "dataset_type": DATASET_TYPE,
        "categories": CATEGORIES,
        "num_categories": NUM_CLASSES,
        "num_part_classes": NUM_PART_CLASSES,
        "num_points": NUM_POINTS,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "dropout": DROPOUT,
        "random_seed": RANDOM_SEED,
        "sa_config": SA_CONFIG,
        "global_sa_mlp": GLOBAL_SA_MLP,
        "fp_mlp_channels": FP_MLP_CHANNELS,
        "checkpoint_metric": (
            "validation_instance_miou"
        ),
    }

    log_path = save_json(
        data=train_params,
        prefix="train_params",
    )

    print(
        f"Saved train params : {log_path}"
    )

    best_val_instance_miou = -1.0  # 初回のmIoUが0でも保存する

    print_subheader("Start Training")

    for epoch in range(
        1,
        EPOCHS + 1,
    ):
        train_loss, train_accuracy = (
            train_one_epoch(
                epoch=epoch,
                model=model,
                dataloader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                part_label_mask=(
                    train_part_label_mask
                ),
            )
        )

        (
            val_loss,
            val_accuracy,
            val_instance_miou,
            val_category_miou,
        ) = validate_one_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            part_label_mask=(
                val_part_label_mask
            ),
        )

        print(
            f"Epoch [{epoch:03d}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Acc: {train_accuracy:.4f} "
            f"Val Loss: {val_loss:.4f} "
            f"Val Acc: {val_accuracy:.4f} "
            f"Val Ins mIoU: "
            f"{val_instance_miou:.4f} "
            f"Val Cat mIoU: "
            f"{val_category_miou:.4f}"
        )

        if (
            val_instance_miou
            > best_val_instance_miou
        ):
            best_val_instance_miou = (
                val_instance_miou
            )

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                loss=val_loss,
                file_path=checkpoint_path,
            )

            print(
                "Saved best checkpoint : "
                f"{checkpoint_path}"
            )

    print_subheader("Training Finished")

    print(
        "Best validation Instance mIoU : "
        f"{best_val_instance_miou:.4f}"
    )


if __name__ == "__main__":
    main()
