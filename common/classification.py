"""02〜05の分類器を同じ条件で学習・評価・推論するための処理。"""

import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from common.classification_data import PointCloudFolderDataset, folder_classes
from common.modelnet import modelnet_root
from common.path_utils import checkpoint_name
from common.point_utils import preprocess_points as preprocess_points


def checkpoint_for_read(directory, name: str) -> Path:
    """05で以前使われていた保存名は、新しい重みがない場合のみ読む。"""
    path = Path(directory) / name
    if name.startswith("point_transformer_best_") and not path.exists():
        legacy = path.with_name(name.replace("point_transformer_", "dgcnn_", 1))
        if legacy.is_file():
            return legacy
    return path


def inference_args(config):
    """データセット変更時は既定のサンプルと重みも切り替える。"""
    parser = argparse.ArgumentParser(description=f"{config.MODEL_NAME} inference")
    parser.add_argument("--input", help="Input point cloud file path")
    parser.add_argument("--checkpoint", help="Checkpoint file path")
    parser.add_argument(
        "--dataset_type", choices=["modelnet10", "modelnet40", "folder"],
        default=config.DATASET_TYPE,
    )
    args = parser.parse_args()
    if args.input is None:
        if args.dataset_type == "folder":
            test = PointCloudFolderDataset(
                config.TEST_DIR, class_names=folder_classes(config.TRAIN_DIR)
            )
            args.input = str(test.samples[0][0])
        else:
            root = modelnet_root(args.dataset_type)
            args.input = str(root / "raw/chair/test/chair_0890.off")
    if args.checkpoint is None:
        name = config.CHECKPOINT_NAME
        if args.dataset_type != config.DATASET_TYPE:
            name = checkpoint_name(config.MODEL_NAME, args.dataset_type)
        args.checkpoint = str(checkpoint_for_read(config.CHECKPOINT_DIR, name))
    return args


def classifier_logits(output):
    """PointNetは変換行列も返すため、分類スコアだけを取り出す。"""
    return output[0] if isinstance(output, tuple) else output


def _run_epoch(model, dataloader, criterion, device, description, regularization, optimizer=None):
    """サンプル数で重み付けし、端数のバッチも同じ基準で集計する。"""
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    progress = tqdm(dataloader, desc=description)
    for points, labels in progress:
        points = points.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)

        output = model(points)
        logits = classifier_logits(output)
        loss = criterion(logits, labels)
        if regularization is not None:
            loss = loss + regularization(output)

        if training:
            loss.backward()
            optimizer.step()

        size = labels.size(0)
        correct = (logits.argmax(dim=1) == labels).sum().item()
        total_loss += loss.item() * size
        total_correct += correct
        total_samples += size
        progress.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct / size:.4f}")
    if not total_samples:
        raise ValueError("学習データが空です。" if training else "評価データが空です。")
    return total_loss / total_samples, total_correct / total_samples


def train_one_epoch(
    epoch, model, dataloader, criterion, optimizer, device, *, epochs, regularization=None
):
    return _run_epoch(
        model, dataloader, criterion, device, f"Epoch [{epoch:03d}/{epochs}]",
        regularization, optimizer,
    )


@torch.no_grad()
def evaluate_classifier(model, dataloader, criterion, device, regularization=None):
    return _run_epoch(model, dataloader, criterion, device, "Evaluate", regularization)
