"""Open3Dによる点群の表示。表示するときだけOpen3Dを読み込む。"""


def points_to_point_cloud(points):
    """NumPy配列またはTensorをOpen3Dの点群に変換する。"""
    import open3d as o3d

    if hasattr(points, "detach"):
        points = points.detach().cpu().numpy()
    return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))


def visualize(geometry, window_name: str = "Open3D", **options) -> None:
    """1個または複数のGeometryを表示する。"""
    import open3d as o3d

    geometries = geometry if isinstance(geometry, list) else [geometry]
    o3d.visualization.draw_geometries(geometries, window_name=window_name, **options)


def visualize_search_results(query_points, neighbors, window_name: str) -> None:
    """07・08の検索結果を、赤のクエリと青の候補の順に横並びで表示する。"""
    query = points_to_point_cloud(query_points)
    query.paint_uniform_color([1.0, 0.3, 0.3])
    geometries = [query]
    for rank, points in enumerate(neighbors, start=1):
        cloud = points_to_point_cloud(points)
        cloud.paint_uniform_color([0.3, 0.7, 1.0])
        cloud.translate([3.0 * rank, 0.0, 0.0])
        geometries.append(cloud)
    visualize(geometries, window_name=window_name, width=1400, height=800)
