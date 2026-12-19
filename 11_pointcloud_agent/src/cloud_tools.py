"""点群エージェントに公開するツール。引数はCLIから受け取る。"""

import math

import open3d as o3d

from common.cloud_analysis import CloudAnalysis


DESCRIPTIONS = {
    "measure": "元の点数、重心、外接箱、最長軸を求める",
    "classify": "形状や物体のクラスを推定する",
    "search": "FAISSで類似点群を探す",
    "downsample": "ボクセルで間引いた場合の点数を求める",
}


def build_tools(cloud: CloudAnalysis, top_k: int, voxel_size: float) -> dict:
    if not math.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError("voxel-sizeには有限の正の値を指定してください。")

    def downsample() -> dict:
        points = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cloud.xyz))
        sampled = points.voxel_down_sample(voxel_size)
        return {"voxel_size": voxel_size, "before": len(points.points), "after": len(sampled.points)}

    return {
        "measure": lambda: cloud.geometry,
        "classify": lambda: cloud.prediction,
        "search": lambda: cloud.search(top_k),
        "downsample": downsample,
    }
