"""06の正解と予測を同じ配色と表示設定で比較する。"""

import numpy as np
import open3d as o3d

import config  # src から common を読み込む
from common.visualize_utils import points_to_point_cloud

PART_COLORS = np.asarray(
    [
        [0.90, 0.10, 0.10],
        [0.10, 0.70, 0.20],
        [0.10, 0.30, 0.90],
        [0.90, 0.70, 0.10],
        [0.70, 0.20, 0.80],
        [0.10, 0.80, 0.80],
        [0.90, 0.40, 0.10],
        [0.50, 0.50, 0.50],
        [0.60, 0.20, 0.20],
        [0.20, 0.60, 0.20],
        [0.20, 0.20, 0.60],
        [0.60, 0.60, 0.20],
        [0.60, 0.20, 0.60],
        [0.20, 0.60, 0.60],
        [0.95, 0.55, 0.65],
        [0.55, 0.75, 0.95],
        [0.75, 0.95, 0.55],
        [0.95, 0.75, 0.55],
        [0.75, 0.55, 0.95],
        [0.55, 0.95, 0.75],
    ],
    dtype=np.float64,
)
# PART_COLORS : (20, 3)


def labels_to_colors(labels: np.ndarray) -> np.ndarray:
    """同じ部品ラベルにはいつも同じ色を割り当てる。"""
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    return PART_COLORS[labels % len(PART_COLORS)]


def create_colored_point_cloud(
    points: np.ndarray, labels: np.ndarray,
) -> o3d.geometry.PointCloud:
    """各点を部品ラベルで色分けする。"""
    if points.ndim != 2 or points.shape[-1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")
    if labels.ndim != 1 or len(points) != len(labels):
        raise ValueError("Each point must have one label.")
    cloud = points_to_point_cloud(points)
    cloud.colors = o3d.utility.Vector3dVector(labels_to_colors(labels))
    return cloud


def visualize_point_cloud(
    point_cloud: o3d.geometry.PointCloud, window_name: str, point_size: float,
) -> None:
    """指定した点サイズで部品を表示する。"""
    visualizer = o3d.visualization.Visualizer()
    visualizer.create_window(window_name=window_name, width=960, height=720)
    try:
        visualizer.add_geometry(point_cloud)
        visualizer.get_render_option().point_size = point_size
        visualizer.run()
    finally:
        visualizer.destroy_window()
