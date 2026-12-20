"""09〜11の共通処理。実測値、形状の推定、検索結果を分けて扱う。"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch

from common.cloud_data import (
    DEMO_NAMES, SPLIT_SIZES, class_names, demo_points, encode_pointnet,
    load_embeddings,
)
from common.embedding_paths import faiss_index_path


def measure(xyz: np.ndarray) -> dict:
    """入力座標系の軸平行境界箱（AABB）と点の重心。"""
    low, high = xyz.min(axis=0), xyz.max(axis=0)
    extent = high - low
    axes = [axis for axis, size in zip("XYZ", extent) if np.isclose(size, extent.max(), atol=0)]
    return {
        "count": len(xyz),
        "centroid": xyz.mean(axis=0).tolist(),
        "min": low.tolist(),
        "max": high.tolist(),
        "extent": extent.tolist(),
        "longest_axes": axes,
    }


def shape_descriptor(xyz: np.ndarray) -> np.ndarray:
    """縦横比と、球・直方体・円柱の各表面からのずれを特徴にする。"""
    low, high = xyz.min(axis=0), xyz.max(axis=0)
    half = (high - low) / 2
    scale = half.max()
    if scale == 0:
        raise ValueError("全点が同じ座標のため形状を推定できません。")
    centered = np.abs(xyz - (low + high) / 2) / scale
    half /= scale
    sphere = np.abs(np.linalg.norm(centered, axis=1) - 1)
    box = (half - centered).min(axis=1)
    radial = np.linalg.norm(centered[:, :2], axis=1)
    radius = half[:2].mean()
    cylinder = np.minimum(np.abs(radial - radius), np.abs(centered[:, 2] - half[2]))
    return np.array([*half, sphere.mean(), box.mean(), cylinder.mean()], dtype=np.float32)


@dataclass
class CloudAnalysis:
    xyz: np.ndarray
    dataset: str
    device: torch.device

    @cached_property
    def geometry(self) -> dict:
        return measure(self.xyz)

    @cached_property
    def encoded(self) -> tuple[np.ndarray, dict]:
        """ツールを複数回呼んでもPointNet++の推論は1回だけ行う。"""
        if self.dataset != "demo":
            return encode_pointnet(self.xyz, self.dataset, self.device)

        descriptor = shape_descriptor(self.xyz)
        errors = descriptor[3:]
        best = int(errors.argmin())
        # 平面・疎な点群・テンプレートから遠い形状は断定しない。
        matched = len(self.xyz) >= 6 and descriptor[:3].min() > 0 and errors[best] < 0.02
        return descriptor, {
            "method": "表面との平均誤差",
            "name": DEMO_NAMES[best] if matched else "不明",
            "error": float(errors[best]),
        }

    @property
    def prediction(self) -> dict:
        return self.encoded[1]

    @cached_property
    def search_index(self):
        """対話中は検証した索引を再利用する。"""
        import faiss

        names = class_names(self.dataset)
        if self.dataset == "demo":
            gallery = np.stack([shape_descriptor(demo_points(i, 0)) for i in range(len(names))])
            index = faiss.IndexFlatL2(gallery.shape[1])
            index.add(gallery)
            labels = np.arange(len(names))
            train = len(names)
        else:
            gallery, labels = load_embeddings(self.dataset)
            path = faiss_index_path("flat_l2")
            if not path.is_file():
                raise FileNotFoundError(f"07でflat_l2索引を作成してください。{path}")
            index = faiss.read_index(str(path))
            if (
                (index.ntotal, index.d) != gallery.shape
                or index.metric_type != faiss.METRIC_L2
                or not np.array_equal(index.reconstruct_n(0, index.ntotal), gallery)
            ):
                raise ValueError("07の索引とEmbeddingが一致しません。索引を再構築してください。")
            train, _ = SPLIT_SIZES[self.dataset]
        return index, labels, names, train

    def search(self, top_k: int) -> list[dict]:
        """FAISSで検索する。07の索引からはtrainの候補だけを返す。"""
        if top_k <= 0:
            raise ValueError("検索件数には正の整数を指定してください。")
        query = self.encoded[0][None, :]
        index, labels, names, train = self.search_index
        # testの全件が上位に入る場合でも、trainから最大top_k件を確保する。
        k = min(index.ntotal, top_k + index.ntotal - train)
        distances, rows = index.search(query, k)
        return [
            {"index": int(row), "name": names[labels[row]], "squared_l2": float(distance)}
            for distance, row in zip(distances[0], rows[0]) if 0 <= row < train
        ][:top_k]


def format_xyz(values: list[float]) -> str:
    return "、".join(f"{axis}={value:.4g}" for axis, value in zip("XYZ", values))


def describe_shape(prediction: dict) -> str:
    name = prediction["name"]
    if name == "不明":
        return "形状を特定できません。"
    return f"{prediction['method']}による推定候補は「{name}」です。"


def describe_neighbors(neighbors: list[dict]) -> str:
    items = [f"{n['name']}（{n['squared_l2']:.4g}）" for n in neighbors]
    return "二乗L2距離が小さい順に、" + "、".join(items) + "です。"


GEOMETRY_FIELDS = {"count", "extent", "centroid", "longest_axes"}


def question_fields(question: str) -> list[str]:
    """オフライン版で解釈できる質問を解析項目に対応付ける。"""
    keywords = {
        "count": ("点数", "何点", "点の数", "点はいくつ", "いくつの点", "ポイント数", "how many points"),
        "centroid": ("重心", "中心座標", "centroid"),
        "longest_axes": ("最長", "長い軸", "長い方向", "一番長", "最も長", "longest"),
        "extent": ("サイズ", "長さ", "寸法", "大きさ", "高さ", "幅", "奥行", "extent", "size"),
        "prediction": (
            "形状", "どんな形", "何の形", "何の点群", "何を表", "分類", "クラス",
            "何の物体", "どんな物体", "これは何ですか", "これは何？", "点群は何ですか",
            "点群は何？", "shape", "class", "what is this",
        ),
        "neighbors": ("類似", "似た", "似て", "近傍", "検索", "similar", "neighbor"),
    }
    text = question.lower()
    return [key for key, words in keywords.items() if any(w in text for w in words)]


def describe_geometry(geometry: dict, fields: list[str]) -> str:
    parts = []
    if "count" in fields:
        parts.append(f"点数は{geometry['count']}点です。")
    if "centroid" in fields:
        parts.append(f"重心は{format_xyz(geometry['centroid'])}です。")
    if "longest_axes" in fields:
        axes = "・".join(geometry["longest_axes"])
        parts.append(f"最長の軸は{axes}です。")
    if "extent" in fields:
        parts.append(f"外接箱の長さは{format_xyz(geometry['extent'])}です。")
    return "".join(parts)
