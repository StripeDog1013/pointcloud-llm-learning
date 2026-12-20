"""
dataset_utils.py

点群セグメンテーションDataset用の共通処理
"""

from pathlib import Path

import numpy as np
import torch

import config  # src から common を読み込む
from common.point_io import SUPPORTED_POINT_CLOUD_EXTENSIONS, load_point_cloud
from common.point_utils import sample_indices_numpy


def _validate_sample(points, labels, features) -> None:
    """XYZ、部品ラベル、追加特徴が同じ点を指すことを確認する。"""
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {tuple(points.shape)}")
    if not len(points):
        raise ValueError("Point cloud has no points.")
    if len(labels) != len(points):
        raise ValueError("points and labels must contain the same number of entries.")
    if features is not None and len(features) != len(points):
        raise ValueError("points and features must contain the same number of entries.")


def sample_points_and_labels_tensor(
    points: torch.Tensor,
    labels: torch.Tensor,
    num_points: int,
    features: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """点群、ラベル、追加特徴を同じインデックスで抽出する。"""
    _validate_sample(points, labels, features)
    if len(points) >= num_points:
        indices = torch.randperm(len(points), device=points.device)[:num_points]
    else:
        indices = torch.randint(len(points), (num_points,), device=points.device)
    return points[indices], labels[indices], None if features is None else features[indices]


def sample_points_and_labels_numpy(
    points: np.ndarray,
    labels: np.ndarray,
    num_points: int,
    features: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """自前データでも各点に対応するラベルと特徴を保つ。"""
    points = np.asarray(points)
    labels = np.asarray(labels)
    _validate_sample(points, labels, features)
    indices = sample_indices_numpy(len(points), num_points)
    return points[indices], labels[indices], None if features is None else features[indices]


def load_local_segmentation_sample(
    file_path: str | Path,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
]:
    """
    自前の点群セグメンテーションデータを読み込む。

    対応形式
    ----------
    NPZ:
        points  : (N, 3)
        labels  : (N,)
        features: (N, F) 省略可

    TXT:
        x y z part_label
        または
        x y z feature... part_label

    PLY/PCD/LAS/LAZ:
        点群ファイル本体
        同じ場所に `{stem}_labels.npy` が必要
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}"
        )

    suffix = file_path.suffix.lower()

    if suffix == ".npz":
        return _load_npz_sample(file_path)

    if suffix in {".txt", ".csv"}:
        return _load_text_sample(file_path)

    if suffix in SUPPORTED_POINT_CLOUD_EXTENSIONS:
        return _load_point_cloud_with_sidecar_labels(
            file_path
        )

    raise ValueError(
        f"Unsupported segmentation data format: {suffix}"
    )


def _load_npz_sample(
    file_path: Path,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
]:
    with np.load(file_path) as data:
        if "points" not in data or "labels" not in data:
            raise KeyError(
                f"{file_path} must contain 'points' and 'labels'."
            )

        points = np.asarray(
            data["points"],
            dtype=np.float32,
        )
        # points : (N, 3)

        labels = np.asarray(
            data["labels"],
            dtype=np.int64,
        ).reshape(-1)
        # labels : (N,)

        features = None

        if "features" in data:
            features = np.asarray(
                data["features"],
                dtype=np.float32,
            )
            # features : (N, F)

    return points, labels, features


def _load_text_sample(
    file_path: Path,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
]:
    delimiter = "," if file_path.suffix.lower() == ".csv" else None

    values = np.loadtxt(
        file_path,
        delimiter=delimiter,
        dtype=np.float32,
    )
    # values : (N, 4+) または1行なら (4+,)

    if values.ndim == 1:
        values = values.reshape(1, -1)
        # (4+,) -> (1, 4+)

    if values.shape[1] < 4:
        raise ValueError(
            f"{file_path} requires at least x, y, z and label columns."
        )

    points = values[:, :3]
    # (N, 4+) -> (N, 3)

    labels = values[:, -1].astype(
        np.int64
    )
    # (N, 4+) -> (N,)

    features = None

    if values.shape[1] > 4:
        features = values[:, 3:-1]
        # (N, 4+) -> (N, F)

    return points, labels, features


def _load_point_cloud_with_sidecar_labels(
    file_path: Path,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
]:
    point_cloud = load_point_cloud(
        file_path
    )

    points = np.asarray(
        point_cloud.points,
        dtype=np.float32,
    )
    # points : (N, 3)

    labels_path = (
        file_path.parent
        / f"{file_path.stem}_labels.npy"
    )

    if not labels_path.exists():
        raise FileNotFoundError(
            "Point-level label file not found: "
            f"{labels_path}"
        )

    labels = np.load(
        labels_path
    ).astype(
        np.int64
    ).reshape(-1)
    # labels : (N,)

    features = None

    if point_cloud.has_normals():
        features = np.asarray(
            point_cloud.normals,
            dtype=np.float32,
        )
        # features : (N, 3)

    return points, labels, features