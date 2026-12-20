"""
voxel_downsample.py

Voxel Down Samplingで点群を間引く
"""

from config import OUTPUT_DIR, SAMPLE_PATH, VOXEL_SIZE
from common.point_io import load_point_cloud, print_point_cloud_info, save_point_cloud
from common.utils import print_header, print_subheader
from common.visualize_utils import visualize


def main():
    print_header("Voxel Down Sampling")

    output_path = OUTPUT_DIR / "bun000_downsampled.ply"

    print_subheader("Load Point Cloud")
    point_cloud = load_point_cloud(SAMPLE_PATH)
    print_point_cloud_info(point_cloud)

    print_subheader("Down Sample")
    downsampled = point_cloud.voxel_down_sample(
        voxel_size=VOXEL_SIZE,
    )
    print(f"Voxel size : {VOXEL_SIZE}")
    print_point_cloud_info(downsampled)

    print_subheader("Save Point Cloud")
    save_point_cloud(downsampled, output_path)
    print(f"Saved : {output_path}")

    visualize(
        [point_cloud],
        window_name="Original Point Cloud",
    )

    visualize(
        [downsampled],
        window_name="Downsampled Point Cloud",
    )


if __name__ == "__main__":
    main()
