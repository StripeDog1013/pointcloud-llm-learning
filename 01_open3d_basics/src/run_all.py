"""
run_all.py

01_open3d_basicsのサンプルを順番に実行する
"""

import create_point_cloud
import load_point_cloud
import visualize_point_cloud
import voxel_downsample
import estimate_normals
import crop_point_cloud
import transform_point_cloud
import compute_bounding_box
import nearest_neighbor
import icp_registration

from common.run_utils import run_steps, timer
from common.utils import print_header


@timer
def main():
    print_header("Run All Open3D Basics")

    run_steps([
        ("create_point_cloud", create_point_cloud.main),
        ("load_point_cloud", load_point_cloud.main),
        ("visualize_point_cloud", visualize_point_cloud.main),
        ("voxel_downsample", voxel_downsample.main),
        ("estimate_normals", estimate_normals.main),
        ("crop_point_cloud", crop_point_cloud.main),
        ("transform_point_cloud", transform_point_cloud.main),
        ("compute_bounding_box", compute_bounding_box.main),
        ("nearest_neighbor", nearest_neighbor.main),
        ("icp_registration", icp_registration.main),
    ])

    print_header("All Open3D Basics Finished")


if __name__ == "__main__":
    main()
