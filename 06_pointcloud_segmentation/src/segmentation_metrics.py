"""学習・検証・単体推論が共有する部品マスクと評価指標。"""

from collections import defaultdict

import torch
from tqdm import tqdm


def calculate_loss(criterion, logits, labels):
    """損失は正解ラベルと全クラスのlogitsから計算する。"""
    return criterion(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))


def masked_logits(logits, categories, part_label_mask):
    """(B, N, P) の各点について、そのカテゴリに存在する部品だけを残す。"""
    valid = part_label_mask[categories.reshape(-1)].bool()
    if not valid.any(dim=1).all():
        raise ValueError("部品ラベルが定義されていないカテゴリがあります。")
    return logits.masked_fill(~valid[:, None, :], -torch.inf)


def predict_valid_parts(logits, categories, part_label_mask):
    return masked_logits(logits, categories, part_label_mask).argmax(dim=-1)


def predict_with_confidence(logits, category_index, part_label_mask):
    """1件の点群で有効な部品間の確率を求め、ラベル、確信度を返す。"""
    categories = torch.tensor([category_index], device=logits.device)
    scores = masked_logits(logits, categories, part_label_mask)[0]
    confidence, labels = scores.softmax(dim=-1).max(dim=-1)
    return labels, confidence


def print_label_summary(labels: torch.Tensor) -> None:
    """部品ラベルごとの点数と割合を表示する。"""
    unique, counts = torch.unique(labels, return_counts=True)
    for label, count in zip(unique.tolist(), counts.tolist()):
        print(f"Part {label:02d}: {count:5d} points ({count / labels.numel():.2%})")


def calculate_segmentation_accuracy(predictions, labels):
    return (predictions == labels).sum().item(), labels.numel()


def calculate_instance_iou(prediction, target, valid_part_indices):
    """正解にも予測にもない部品のIoUは1とする。"""
    if valid_part_indices.numel() == 0:
        raise ValueError("有効な部品がありません。")
    parts = valid_part_indices.reshape(-1, 1)
    predicted = prediction.reshape(1, -1) == parts
    expected = target.reshape(1, -1) == parts
    intersection = (predicted & expected).sum(dim=1).tolist()
    union = (predicted | expected).sum(dim=1).tolist()
    return sum(i / u if u else 1.0 for i, u in zip(intersection, union)) / len(union)


@torch.no_grad()
def evaluate(model, dataloader, criterion, device, part_label_mask, class_names=None):
    """検証とテストで共通の集計を使う。点、物体、カテゴリごとに分母が異なる。"""
    model.eval()
    mask = part_label_mask.to(device)
    total_loss = 0.0
    total_correct = total_points = total_samples = 0
    category_ious = defaultdict(list)
    for batch in tqdm(dataloader, desc="Evaluate"):
        points, categories, labels, features = (x.to(device, non_blocking=True) for x in batch)
        logits = model(points=points, categories=categories, features=features)
        predictions = predict_valid_parts(logits, categories, mask)
        correct, count = calculate_segmentation_accuracy(predictions, labels)
        total_loss += calculate_loss(criterion, logits, labels).item() * len(points)
        total_samples += len(points)
        total_correct += correct
        total_points += count
        for category, pred, target in zip(categories.tolist(), predictions, labels):
            valid = mask[category].nonzero(as_tuple=True)[0]
            iou = calculate_instance_iou(pred, target, valid)
            name = class_names[category] if class_names is not None else category
            category_ious[name].append(iou)

    if total_points == 0:
        raise ValueError("評価データが空です。")
    means = {name: sum(ious) / len(ious) for name, ious in category_ious.items()}
    return {
        "loss": total_loss / total_samples,
        "point_accuracy": total_correct / total_points,
        "instance_miou": sum(map(sum, category_ious.values())) / total_samples,
        "category_miou": sum(means.values()) / len(means),
        "category_ious": means,
    }
