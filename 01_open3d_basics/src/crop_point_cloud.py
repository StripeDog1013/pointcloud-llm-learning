"""
crop_point_cloud.py

点群を指定範囲で切り出す
"""

import open3d as o3d

from config import OUTPUT_DIR, SAMPLE_PATH
from common.point_io import load_point_cloud, print_point_cloud_info, save_point_cloud
from common.utils import print_header, print_subheader
from common.visualize_utils import visualize


def main():
    print_header("Crop Point Cloud")

    output_path = OUTPUT_DIR / "bun000_cropped.ply"

    print_subheader("Load Point Cloud")
    point_cloud = load_point_cloud(SAMPLE_PATH)
    print_point_cloud_info(point_cloud)

    print_subheader("Create Bounding Box")

    bbox = o3d.geometry.AxisAlignedBoundingBox(
        min_bound=(-0.05, 0.02, -0.05),
        max_bound=(0.08, 0.18, 0.05),
    )
    bbox.color = (1.0, 0.0, 0.0)

    cropped = point_cloud.crop(bbox)

    print("Crop range")
    print(f"min_bound : {bbox.min_bound}")
    print(f"max_bound : {bbox.max_bound}")
    print_point_cloud_info(cropped)

    print_subheader("Save Cropped Point Cloud")
    save_point_cloud(cropped, output_path)
    print(f"Saved : {output_path}")

    visualize(
        [point_cloud, bbox],
        window_name="Original Point Cloud with Crop Box",
    )

    visualize(
        [cropped],
        window_name="Cropped Point Cloud",
    )


if __name__ == "__main__":
    main()
