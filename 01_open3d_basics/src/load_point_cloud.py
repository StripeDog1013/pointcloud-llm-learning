"""
load_point_cloud.py

点群ファイルの読み込み
"""

from config import SAMPLE_PATH
from common.point_io import load_point_cloud, print_point_cloud_info
from common.utils import print_header
from common.visualize_utils import visualize


def main():
    print_header("Load Point Cloud")

    print(f"Loading : {SAMPLE_PATH}")

    point_cloud = load_point_cloud(SAMPLE_PATH)

    print_point_cloud_info(point_cloud)

    visualize(
        point_cloud,
        window_name="Loaded Point Cloud",
    )


if __name__ == "__main__":
    main()
