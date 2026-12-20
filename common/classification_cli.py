"""02〜05の分類スクリプトで共通の入出力と実行手順。"""

import argparse
from pathlib import Path

import torch

from common.classification import (
    checkpoint_for_read, classifier_logits, evaluate_classifier, inference_args, train_one_epoch,
)
from common.classification_data import ClassificationData
from common.device import get_device, seed_everything
from common.log_utils import save_json
from common.point_utils import preprocess_points
from common.run_utils import run_steps, timer
from common.train_utils import load_trained_model, save_checkpoint
from common.utils import print_header, print_subheader


@timer
def train(data: ClassificationData, classifier, *, regularization=None, extra_params=None):
    config = data.config
    print_header(f"Train {config.MODEL_TITLE} Classification")
    seed_everything(config.RANDOM_SEED)
    device = get_device(config.CUDA_ID, verbose=True)

    print_subheader("Create DataLoader")
    train_loader, _, train_dataset, test_dataset = data.get_dataloaders()
    print(f"Dataset type  : {config.DATASET_TYPE}")
    print(f"Train samples : {len(train_dataset)}")
    print(f"Test samples  : {len(test_dataset)}")
    print(f"Batch size    : {config.BATCH_SIZE}")
    print(f"Num points    : {config.NUM_POINTS}")

    print_subheader("Create Model")
    model = classifier(num_classes=config.NUM_CLASSES).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY
    )
    params = {
        "model_name": config.MODEL_NAME,
        "dataset_type": config.DATASET_TYPE,
        "num_classes": config.NUM_CLASSES,
        "num_points": config.NUM_POINTS,
        "batch_size": config.BATCH_SIZE,
        "epochs": config.EPOCHS,
        "learning_rate": config.LEARNING_RATE,
        "weight_decay": config.WEIGHT_DECAY,
        "random_seed": config.RANDOM_SEED,
    }
    if extra_params:
        params.update(extra_params)
    log_path = save_json(params, prefix="train_params", log_dir=config.LOG_DIR)
    print(f"Saved train params : {log_path}")

    print_subheader("Start Training")
    checkpoint_path = Path(config.CHECKPOINT_DIR) / config.CHECKPOINT_NAME
    best_accuracy = -1.0  # 初回の正解率が0でも保存する
    for epoch in range(1, config.EPOCHS + 1):
        loss, accuracy = train_one_epoch(
            epoch, model, train_loader, criterion, optimizer, device,
            epochs=config.EPOCHS, regularization=regularization,
        )
        print(f"Loss: {loss:.4f} Accuracy: {accuracy:.4f}")
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            save_checkpoint(model, optimizer, epoch, loss, checkpoint_path)
            print(f"Saved best checkpoint : {checkpoint_path}")

    print_subheader("Training Finished")
    print(f"Best train accuracy : {best_accuracy:.4f}")


@timer
def evaluate(data: ClassificationData, classifier, *, regularization=None):
    config = data.config
    print_header(f"Evaluate {config.MODEL_TITLE} Classification")
    device = get_device(config.CUDA_ID, verbose=True)

    print_subheader("Create DataLoader")
    _, test_loader, _, test_dataset = data.get_dataloaders()
    print(f"Dataset type : {config.DATASET_TYPE}")
    print(f"Test samples : {len(test_dataset)}")

    print_subheader("Load Model")
    path = checkpoint_for_read(config.CHECKPOINT_DIR, config.CHECKPOINT_NAME)
    model = load_trained_model(classifier(num_classes=config.NUM_CLASSES), path, device)

    print_subheader("Evaluate")
    criterion = torch.nn.CrossEntropyLoss()
    loss, accuracy = evaluate_classifier(model, test_loader, criterion, device, regularization)
    print(f"Test loss     : {loss:.4f}")
    print(f"Test accuracy : {accuracy:.4f}")


@timer
def inference(data: ClassificationData, classifier):
    from common.point_io import load_points

    config = data.config
    print_header(f"{config.MODEL_TITLE} Inference")
    args = inference_args(config)
    device = get_device(config.CUDA_ID, verbose=True)

    names = data.get_class_names(args.dataset_type)
    points = preprocess_points(load_points(args.input), config.NUM_POINTS).to(device)
    print(f"Input : {args.input}")
    print(f"Input tensor shape : {points.shape}")

    model = load_trained_model(classifier(num_classes=len(names)), args.checkpoint, device)
    with torch.no_grad():
        logits = classifier_logits(model(points))
        confidence, predicted = logits.softmax(dim=1).max(dim=1)

    print(f"Predicted class : {names[predicted.item()]}")
    print(f"Class index     : {predicted.item()}")
    print(f"Confidence      : {confidence.item():.4f}")


def visualize_samples(data: ClassificationData):
    from common.point_io import print_point_cloud_info
    from common.visualize_utils import points_to_point_cloud, visualize

    print_header("Visualize Dataset Sample")
    parser = argparse.ArgumentParser(description="Visualize point cloud samples")
    parser.add_argument(
        "--dataset_type", default=data.config.DATASET_TYPE,
        choices=["modelnet10", "modelnet40", "folder"]
    )
    parser.add_argument("--split", default="train", choices=["train", "test"])
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    train, test = data.get_datasets(args.dataset_type)
    dataset = train if args.split == "train" else test

    print_subheader("Dataset")
    print(f"Dataset type : {args.dataset_type}")
    print(f"Split        : {args.split}")
    print(f"Samples      : {len(dataset)}")
    if not 0 <= args.index < len(dataset):
        raise IndexError(f"Index out of range: {args.index} / {len(dataset)}")

    points, label = dataset[args.index]
    label = int(label)
    name = dataset.class_names[label]
    print_subheader("Sample")
    print(f"Index      : {args.index}")
    print(f"Label      : {label}")
    print(f"Class name : {name}")
    print(f"Shape      : {points.shape}")
    cloud = points_to_point_cloud(points)
    print_point_cloud_info(cloud)
    visualize(cloud, window_name=f"{args.split} #{args.index}: {name}")


def run_all(title, check_data, check_model, show_samples, train_model, evaluate_model, predict):
    print_header(f"Run All {title} Classification")
    run_steps([
        ("Dataset Check", check_data),
        ("Model Check", check_model),
        ("Visualize Samples", show_samples),
        ("Train", train_model),
        ("Evaluate", evaluate_model),
        ("Inference", predict),
    ])
    print_header(f"All {title} Classification Finished")
