"""
create_point_cloud.py

NumPy配列から点群を作成する
"""

import numpy as np
import open3d as o3d

from config import OUTPUT_DIR
from common.point_io import print_point_cloud_info, save_point_cloud
from common.utils import print_header
from common.visualize_utils import visualize


def main():
    print_header("Create Point Cloud")

    output_path = OUTPUT_DIR / "created_point_cloud.ply"

    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )

    colors = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.5, 0.5, 0.5],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )

    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(points)
    point_cloud.colors = o3d.utility.Vector3dVector(colors)

    print_point_cloud_info(point_cloud)

    save_point_cloud(point_cloud, output_path)
    print(f"Saved : {output_path}")

    visualize(
        point_cloud,
        window_name="Created Point Cloud",
    )


if __name__ == "__main__":
    main()
