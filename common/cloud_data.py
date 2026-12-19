"""09〜12で使う点群と、02・03・07の学習成果の読み込み。"""

from importlib import import_module
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common.path_utils import get_project_root
from common.point_io import load_point_cloud
from common.point_utils import normalize_points_numpy, sample_points_numpy

ROOT = get_project_root()
SECTION07 = ROOT / "07_pointcloud_embedding_faiss"
DEMO_NAMES = ("球", "直方体", "円柱")
# 07のget_all_dataset()はtrain、testの順に結合する。
SPLIT_SIZES = {"modelnet10": (3991, 908), "modelnet40": (9843, 2468)}
DATASETS = ("demo", *SPLIT_SIZES)
NUM_POINTS = 1024

# 章名が数字で始まるため、通常のfrom文の代わりにimport_moduleを使う。
RAG = "08_pointcloud_rag.src"


def demo_points(label: int, seed: int, count: int = NUM_POINTS) -> np.ndarray:
    """球面・直方体の面・Z軸方向の円柱の表面をサンプリングする。"""
    if label not in range(len(DEMO_NAMES)) or count < 6:
        raise ValueError("デモのindexは0〜2、点数は6以上にしてください。")
    rng = np.random.default_rng(seed)
    if label == 0:
        points = rng.normal(size=(count, 3))
        points /= np.linalg.norm(points, axis=1, keepdims=True)
    elif label == 1:
        points = rng.uniform(-1, 1, (count, 3))
        faces = rng.integers(0, 3, count)
        points[np.arange(count), faces] = rng.choice([-1, 1], count)
    else:
        angle = rng.uniform(0, 2 * np.pi, count)
        z = rng.uniform(-1, 1, count)
        radius = np.ones(count)
        caps = rng.random(count) < 0.25
        radius[caps] = np.sqrt(rng.random(caps.sum()))
        z[caps] = rng.choice([-1, 1], caps.sum())
        points = np.column_stack((radius * np.cos(angle), radius * np.sin(angle), z))

    # 各軸の端点を含め、サンプリングによる外接箱の揺れを抑える。
    points[:6] = np.vstack((np.eye(3), -np.eye(3)))
    return points * [(1, 1, 1), (1.5, 1, 0.5), (0.65, 0.65, 1.5)][label]


def read_xyz(path: Path) -> np.ndarray:
    """実測値は正規化せず保持する。.npy はXYZの3列を想定。"""
    if path.suffix.lower() == ".npy":
        xyz = np.load(path, allow_pickle=False)
    else:
        xyz = np.asarray(load_point_cloud(path).points)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) == 0:
        raise ValueError("点群は空でない (N, 3) の配列にしてください。")
    if xyz.dtype.kind not in "iuf" or not np.isfinite(xyz).all():
        raise ValueError("座標には有限の実数を指定してください。")
    return xyz.astype(np.float64, copy=False)


def class_names(dataset: str) -> tuple[str, ...]:
    if dataset == "demo":
        return DEMO_NAMES
    module = import_module(f"{RAG}.dataset")
    return tuple(getattr(module, f"{dataset.upper()}_CLASS_NAMES"))


def test_points(dataset: str, index: int) -> np.ndarray:
    """02のデータからtestの点群だけを返す。正解ラベルは推論に渡さない。"""
    root = ROOT / "02_pointnet_classification/data" / f"ModelNet{dataset.removeprefix('modelnet')}"
    if not all((root / "processed" / f).is_file() for f in ("training.pt", "test.pt")) or not all(
        (root / "raw" / name).is_dir() for name in class_names(dataset)
    ):
        raise FileNotFoundError(f"02でデータを準備してください。{root}")
    samples = import_module(f"{RAG}.dataset").ModelNetDataset(
        root, dataset, "test", NUM_POINTS
    )
    if not 0 <= index < len(samples):
        raise ValueError(f"testのindexは0〜{len(samples) - 1}です。")
    xyz, _ = samples[index]
    return xyz.numpy().astype(np.float64)


@torch.no_grad()
def encode_pointnet(
    xyz: np.ndarray, dataset: str, device: torch.device
) -> tuple[np.ndarray, dict]:
    """03の重みと08のPointNet++で正規化特徴と分類候補を同時に求める。"""
    names = class_names(dataset)
    path = ROOT / "03_pointnet2_classification/checkpoints" / f"pointnet2_best_{len(names)}.pth"
    if not path.is_file():
        raise FileNotFoundError(f"03で{dataset}を学習してください。{path}")
    model = import_module(f"{RAG}.model").PointNet2Classifier(num_classes=len(names))
    weights = torch.load(path, map_location="cpu", weights_only=True)
    state = weights.get("model_state_dict", weights.get("state_dict", weights.get("model", weights)))
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    model.to(device).eval()

    if len(xyz) != NUM_POINTS:
        xyz = sample_points_numpy(xyz, NUM_POINTS)
    points = torch.tensor(normalize_points_numpy(xyz), dtype=torch.float32, device=device)
    features = model.forward_features(points.unsqueeze(0))
    scores = model.classify_features(features).softmax(dim=1)
    score, label = scores[0].max(dim=0)
    candidate = {"method": "PointNet++", "name": names[label.item()], "score": score.item()}
    return F.normalize(features, dim=1)[0].cpu().numpy(), candidate


def load_embeddings(dataset: str) -> tuple[np.ndarray, np.ndarray]:
    """07で保存した配列が同じModelNetのtrain + test順かを検証する。"""
    directory = SECTION07 / "embeddings"
    if not (directory / "embeddings.npy").is_file():
        raise FileNotFoundError(f"07でbuild_embeddings.pyを実行してください。{directory}")
    features, labels, indices = (
        np.load(directory / f"{name}.npy", allow_pickle=False)
        for name in ("embeddings", "labels", "indices")
    )
    train, test = SPLIT_SIZES[dataset]
    size = train + test
    names = class_names(dataset)
    if (
        features.shape != (size, 1024)
        or labels.shape != (size,)
        or labels.dtype.kind not in "iu"
        or not np.array_equal(indices, np.arange(size))
        or not np.array_equal(np.unique(labels), np.arange(len(names)))
        or not np.isfinite(features).all()
        or not np.allclose(np.linalg.norm(features, axis=1), 1.0, atol=1e-4)
    ):
        raise ValueError(
            f"07の配列が{dataset}と一致しません。設定とL2正規化を確認し、"
            "build_embeddings.pyを実行してください。"
        )
    return features.astype(np.float32, copy=False), labels
