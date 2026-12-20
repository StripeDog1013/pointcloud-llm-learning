"""
estimate_normals.py

点群の法線ベクトルを推定する
"""

import open3d as o3d

from config import MAX_NN, NORMAL_RADIUS, OUTPUT_DIR, SAMPLE_PATH
from common.point_io import load_point_cloud, print_point_cloud_info, save_point_cloud
from common.utils import print_header, print_subheader
from common.visualize_utils import visualize


def main():
    print_header("Estimate Normals")

    output_path = OUTPUT_DIR / "bun000_with_normals.ply"

    print_subheader("Load Point Cloud")
    point_cloud = load_point_cloud(SAMPLE_PATH)
    print_point_cloud_info(point_cloud)

    print_subheader("Estimate Normals")
    point_cloud.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=NORMAL_RADIUS,
            max_nn=MAX_NN,
        )
    )

    point_cloud.normalize_normals()

    print(f"Normal radius : {NORMAL_RADIUS}")
    print(f"Max NN        : {MAX_NN}")
    print_point_cloud_info(point_cloud)

    print_subheader("Save Point Cloud")
    save_point_cloud(point_cloud, output_path)
    print(f"Saved : {output_path}")

    visualize(
        point_cloud,
        window_name="Point Cloud with Normals",
    )


if __name__ == "__main__":
    main()
