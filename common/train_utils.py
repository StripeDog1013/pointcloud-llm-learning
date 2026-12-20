"""
train_utils.py

学習処理関連の共通ユーティリティ
"""

from pathlib import Path
from typing import TypeVar

import torch

from common.device import seed_everything as seed_everything  # 従来のimport先も維持する
from common.path_utils import ensure_parent_directory


def count_parameters(model: torch.nn.Module) -> int:
    """学習対象のパラメータ数を返す。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def calculate_accuracy(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> float:
    """
    分類精度を計算する。
    """
    predicted_label = prediction.argmax(dim=1)

    correct = (predicted_label == target).sum().item()
    total = target.size(0)

    return correct / total


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    loss: float,
    file_path: str | Path,
) -> None:
    """
    checkpointを保存する。
    """
    file_path = ensure_parent_directory(file_path)

    checkpoint = {
        "epoch": epoch,
        "loss": loss,
        "model_state_dict": model.state_dict(),
    }

    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()

    torch.save(checkpoint, file_path)


def extract_state_dict(checkpoint: dict) -> dict:
    """03の保存形式と、重みだけを保存したモデルの両方を扱う。"""
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must be a dictionary.")
    for key in ("model_state_dict", "state_dict", "model"):
        state = checkpoint.get(key)
        if isinstance(state, dict):
            return state
    if checkpoint and all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
        return checkpoint
    raise KeyError("Checkpointからstate_dictを取得できません。")


def remove_module_prefix(state_dict: dict) -> dict:
    """DataParallelが追加した接頭辞を取り除く。"""
    return {key.removeprefix("module."): value for key, value in state_dict.items()}


def load_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    file_path: str | Path,
    map_location: str | torch.device = "cpu",
) -> dict:
    """
    checkpointを読み込む。
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {file_path}")

    checkpoint = torch.load(
        file_path,
        map_location=map_location,
        weights_only=True,
    )

    model.load_state_dict(remove_module_prefix(extract_state_dict(checkpoint)))

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return checkpoint


_Model = TypeVar("_Model", bound=torch.nn.Module)


def load_trained_model(
    model: _Model,
    file_path: str | Path,
    device: str | torch.device,
    *,
    verbose: bool = True,
) -> _Model:
    """評価・推論用に重みを復元する。Optimizerの状態はGPUに転送しない。"""
    checkpoint = load_checkpoint(model, None, file_path)
    if verbose:
        print(f"Checkpoint : {file_path}")
        print(f"Epoch      : {checkpoint.get('epoch', 'N/A')}")
        print(f"Loss       : {checkpoint.get('loss', float('nan')):.4f}")
    return model.to(device).eval()
