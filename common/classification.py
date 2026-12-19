"""02〜05の分類器を同じ条件で評価・推論するための処理。"""

import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from common.classification_data import PointCloudFolderDataset, folder_classes
from common.modelnet import modelnet_root
from common.point_utils import normalize_points_numpy, sample_points_numpy


def checkpoint_name(model_name: str, dataset_type: str) -> str:
    suffix = dataset_type.removeprefix("modelnet")
    return f"{model_name}_best_{suffix}.pth"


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


def preprocess_points(points, num_points: int) -> torch.Tensor:
    """モデル入力を (1, N, 3) に揃える。"""
    sampled = sample_points_numpy(points, num_points)
    return torch.as_tensor(normalize_points_numpy(sampled), dtype=torch.float32).unsqueeze(0)


@torch.no_grad()
def evaluate_classifier(model, dataloader, criterion, device, regularization=None):
    """最後のバッチだけが小さくても、各サンプルを同じ重みで集計する。"""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    progress = tqdm(dataloader, desc="Evaluate")
    for points, labels in progress:
        points = points.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        output = model(points)
        logits = output[0] if isinstance(output, tuple) else output
        loss = criterion(logits, labels)
        if regularization is not None:
            loss = loss + regularization(output)

        size = labels.size(0)
        correct = (logits.argmax(dim=1) == labels).sum().item()
        total_loss += loss.item() * size
        total_correct += correct
        total_samples += size
        progress.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct / size:.4f}")
    if not total_samples:
        raise ValueError("評価データが空です。")
    return total_loss / total_samples, total_correct / total_samples
